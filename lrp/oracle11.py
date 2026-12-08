"""Exact finite rewrite diagnostics for fixed-threshold Boolean receivers."""

from dataclasses import dataclass

import numpy as np

from .inertia import _greedy_receiver


@dataclass(frozen=True)
class Receiver:
    """One frozen receiver, with pressures in ordinary evidence units."""

    inputs: np.ndarray
    mixer: np.ndarray
    counts: np.ndarray
    threshold: int
    evidence: np.ndarray
    pressure: np.ndarray

    @property
    def output(self):
        return self.counts >= self.threshold

    @property
    def payoff(self):
        return np.where(self.output, -self.evidence, self.evidence)

    @property
    def unsatisfied_budget(self):
        return float(np.maximum(self.payoff.astype(np.float64), 0).sum())

    def displacement(self, entries):
        """Return one exact signed row displacement per specified unary entry."""
        entries = np.asarray(entries, dtype=np.intp)
        visits = self.inputs[:, entries // 2].T == (entries % 2)[:, None]
        direction = 1 - 2 * self.mixer.ravel()[entries].astype(np.int8)
        return visits * direction[:, None]

    def count_directed_opposition(self):
        """Available one-count gains from the count-distance surrogate."""
        q = np.asarray(self.evidence, dtype=np.float32)
        counts = self.counts.astype(np.int32)
        direction = np.where(q > 0, 1, -1)
        distance = np.where(q > 0, self.threshold - counts, counts - self.threshold + 1)
        here = np.maximum(distance, 0)
        up = np.abs(q) * (here - np.maximum(distance - direction, 0)).astype(np.float32)
        down = np.abs(q) * (here - np.maximum(distance + direction, 0)).astype(np.float32)
        active = self.inputs.astype(np.float32)
        gains = np.vstack((up, down))
        one = gains @ active
        zero = gains.sum(axis=1)[:, None] - one
        return np.where(self.mixer == 1, np.stack((zero[1], one[1]), axis=1),
                        np.stack((zero[0], one[0]), axis=1)).ravel()


@dataclass(frozen=True)
class Oracle:
    entries: np.ndarray
    displacement: np.ndarray
    payoff: np.ndarray
    output: np.ndarray
    gain: np.ndarray
    movement: np.ndarray
    weighted_movement: np.ndarray
    edit_count: np.ndarray
    costs: np.ndarray
    eligible: np.ndarray
    greedy: int

    @property
    def utility(self):
        return self.gain - self.costs

    def best(self, method, *, allowed=None, gamma=32 / 512):
        """Choose greatest score, then least movement, least edits, and mask."""
        if method == "bit":
            values = self.utility
        elif method == "free":
            values = self.gain
        elif method == "functional":
            values = self.gain - gamma * self.movement
        else:
            raise ValueError(f"unknown objective {method!r}")
        ids = np.arange(len(values)) if allowed is None else np.flatnonzero(allowed)
        selected = ids[values[ids] == values[ids].max()]
        return int(selected[np.lexsort((selected, self.edit_count[selected], self.movement[selected]))[0]])

    def selected_entries(self, mask):
        return self.entries[(mask >> np.arange(len(self.entries))) & 1 != 0]

    def assess(self, mask):
        gain = float(self.gain[mask])
        output_distance = int(self.movement[mask])
        weighted = float(self.weighted_movement[mask])
        cost = float(self.costs[mask])
        return {
            "mask": int(mask), "entries": self.selected_entries(mask).tolist(), "gain": gain,
            "edit_count": int(self.edit_count[mask]), "output_distance": output_distance,
            "output_fraction": output_distance / len(self.output), "weighted_movement": weighted,
            "benefit": (weighted + gain) / 2, "harm": (weighted - gain) / 2,
            "gain_per_changed_output": gain / output_distance if output_distance else None,
            "gain_per_weighted_movement": gain / weighted if weighted else None,
            "inertia_cost": cost, "bit_utility": gain - cost,
            "functional_utility": gain - (32 / 512) * output_distance,
            "all_entries_eligible": bool(self.eligible[mask]),
        }

    def pareto(self, *, joint=False):
        """Return nondominated metric records, with one exemplar per tie."""
        if not joint:
            candidates = np.lexsort((np.arange(len(self.gain)), self.costs, self.edit_count,
                                     -self.gain, self.movement))
            best = -np.inf
            frontier = []
            for mask in candidates:
                if self.gain[mask] > best:
                    frontier.append(int(mask))
                    best = self.gain[mask]
            return frontier

        # Every earlier point has at least this gain. The suffix update stores
        # the cheapest earlier point with both distances at most each coordinate.
        order = np.lexsort((np.arange(len(self.gain)), self.costs, self.edit_count,
                            self.movement, -self.gain))
        cheapest = np.full((len(self.output) + 1, len(self.entries) + 1), np.inf)
        frontier = []
        for mask in order:
            distance, edits, cost = self.movement[mask], self.edit_count[mask], self.costs[mask]
            if cost < cheapest[distance, edits]:
                frontier.append(int(mask))
                suffix = cheapest[distance:, edits:]
                np.minimum(suffix, cost, out=suffix)
        return frontier


def enumerate_receiver(receiver, connections, *, inertia=32, chunk=2048, opposition=None):
    """Evaluate every executable in the selected four-to-eight-unary subspace.

    Each enumerated bit mask describes which original table entries are
    toggled. At most 16 signed unit displacements contribute to a count on
    each example, so FP32 matrix products evaluate those partial sums exactly.
    Utilities are accumulated in float64 on the represented FP32 behavioral
    specification. Eligibility uses the FP32 isolated opposition and pressure.
    """
    connections = np.sort(np.asarray(connections, dtype=np.intp))
    if not 1 <= len(connections) <= 8 or len(np.unique(connections)) != len(connections):
        raise ValueError("enumeration requires one to eight distinct unary connections")
    if np.any((connections < 0) | (connections >= len(receiver.mixer))):
        raise ValueError("connection lies outside the receiver")
    if chunk < 1:
        raise ValueError("chunk size must be positive")

    entries = (2 * connections[:, None] + np.arange(2)).ravel()
    bit_count = len(entries)
    count = 1 << bit_count
    payoff = receiver.payoff.astype(np.float64)
    displacement = receiver.displacement(entries)
    movement = np.empty(count, dtype=np.int32)
    edit_count = np.empty(count, dtype=np.int8)
    gain, weighted, costs = (np.empty(count, dtype=np.float64) for _ in range(3))
    cost = inertia - receiver.pressure.ravel()[entries].astype(np.float64)
    old = receiver.output
    if opposition is None:
        one_edit = receiver.counts[None, :] + displacement >= receiver.threshold
        isolated = (one_edit.astype(np.float32) - old) @ receiver.evidence.astype(np.float32)
    else:
        isolated = np.asarray(opposition, dtype=np.float32).ravel()[entries]
    originally_eligible = receiver.pressure.ravel()[entries].astype(np.float32) + isolated >= np.float32(inertia)
    banned = sum(1 << i for i in range(bit_count) if not originally_eligible[i])
    allowed = np.empty(count, dtype=bool)
    shift = displacement.astype(np.float32)
    place = np.arange(bit_count, dtype=np.int32)

    for start in range(0, count, chunk):
        span = slice(start, min(start + chunk, count))
        mask = np.arange(span.start, span.stop, dtype=np.int32)
        toggles = ((mask[:, None] >> place) & 1).astype(np.float32)
        new_outputs = toggles @ shift + receiver.counts[None, :] >= receiver.threshold
        changes = new_outputs != old
        float_changes = changes.astype(np.float64)
        gain[span] = float_changes @ payoff
        weighted[span] = float_changes @ np.abs(payoff)
        costs[span] = toggles.astype(np.float64) @ cost
        movement[span] = changes.sum(axis=1)
        edit_count[span] = toggles.sum(axis=1)
        allowed[span] = (mask & banned) == 0

    selected, _, _ = _greedy_receiver(
        receiver.inputs[:, connections], receiver.counts,
        np.arange(len(receiver.mixer) + 1) >= receiver.threshold,
        receiver.evidence.astype(np.float32), receiver.mixer[connections].ravel().astype(bool),
        isolated, receiver.pressure[connections].ravel().astype(np.float32), originally_eligible, inertia,
    )
    greedy = sum(1 << int(index) for index in selected)
    return Oracle(entries, displacement, payoff, old, gain, movement, weighted, edit_count, costs, allowed, greedy)


def describe(receiver, oracle):
    """Distinguish search and eligibility regret from foregone free gain."""
    exact_eligible = oracle.best("bit", allowed=oracle.eligible)
    exact_all = oracle.best("bit")
    free = oracle.best("free")
    functional = oracle.best("functional")
    greedy = oracle.greedy
    single = oracle.best("bit", allowed=oracle.eligible & (oracle.edit_count <= 1))
    budget = float(np.abs(receiver.evidence.astype(np.float64)).sum())
    utility = oracle.utility
    return {
        "connections": (oracle.entries[::2] // 2).tolist(),
        "neighborhood_size": len(oracle.gain),
        "eligible_neighborhood_size": int(oracle.eligible.sum()),
        "theoretical_available_improvement": receiver.unsatisfied_budget,
        "absolute_evidence_budget": budget,
        "nonzero_evidence_fraction": float(np.mean(receiver.evidence != 0)),
        "free_gain_fraction_of_evidence": float(oracle.gain[free] / budget) if budget else None,
        "search_regret": float(utility[exact_eligible] - utility[greedy]),
        "eligibility_regret": float(utility[exact_all] - utility[exact_eligible]),
        "total_regret": float(utility[exact_all] - utility[greedy]),
        "free_gain_minus_penalized_winner_gain": float(oracle.gain[free] - oracle.gain[exact_all]),
        "rejected_by_eligibility": bool(utility[exact_all] > 0 and utility[exact_eligible] <= 0),
        "rejected_by_cost": bool(oracle.gain[free] > 0 and utility[exact_all] <= 0),
        "alternatives": {key: oracle.assess(mask) for key, mask in (
            ("greedy", greedy), ("eligible_optimum", exact_eligible), ("all_optimum", exact_all),
            ("free_optimum", free), ("functional_optimum", functional), ("eligible_single", single),
        )},
        "functional_frontier": [oracle.assess(mask) for mask in oracle.pareto()],
        "joint_frontier": [oracle.assess(mask) for mask in oracle.pareto(joint=True)],
    }
