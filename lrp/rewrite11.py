"""Structured mixer and operating-point synthesis against frozen Boolean wishes."""

from dataclasses import dataclass
from functools import partial
from time import process_time

import numpy as np

from .behavior import assess_outputs
from .inertia import DenseAudit, DenseFit, _cap_and_reset, _family, _opposition, _working_arrays, greedy_proposal
from .kernels import adjacent, mixer_evidence


# Use the nominal batch size even when preparing the final short minibatch.
FUNCTIONAL_GAMMA = np.float32(32 / 512)
_WORKSPACE_BYTES = 2 * 1024**2


@dataclass(frozen=True)
class Assessment:
    gain: float
    benefit: float
    harm: float
    movement: int
    weighted_movement: float
    parameter_distance: int
    bit_cost: float
    utility: float


@dataclass(frozen=True)
class Rewrite:
    """One complete local proposal, with its frozen example counts and outputs."""
    indices: np.ndarray
    threshold: int
    counts: np.ndarray
    outputs: np.ndarray
    assessment: Assessment


@dataclass
class ProposalWork:
    candidates: int = 0
    evaluated: int = 0
    thresholds_evaluated: int = 0
    working_bytes: int = 0
    generation_cpu: float = 0.0
    evaluation_cpu: float = 0.0
    threshold_cpu: float = 0.0


@dataclass(frozen=True)
class PendingRewrite:
    base: bytes
    threshold: int
    indices: tuple[int, ...]
    support: float
    age: int
    zero_gain_streak: int


class PendingRewriteTransition:
    """Experimental one-bank transition with one anchored replacement per receiver."""

    def __init__(self, checkpoint=None):
        self.pending = {}
        if checkpoint is not None:
            if checkpoint["version"] != 1:
                raise ValueError("unsupported pending-rewrite checkpoint format")
            for row in checkpoint["receivers"]:
                receiver = row["receiver"]
                if receiver in self.pending or receiver < 0:
                    raise ValueError("invalid pending receiver index")
                indices = tuple(row["indices"])
                if not indices or len(set(indices)) != len(indices) or min(indices) < 0:
                    raise ValueError("invalid pending unary entries")
                age, streak, support = row["age"], row["zero_gain_streak"], row["support"]
                if not 0 <= streak < age or not np.isfinite(support) or support <= 0:
                    raise ValueError("invalid pending support")
                self.pending[receiver] = PendingRewrite(bytes.fromhex(row["base"]), row["threshold"],
                                                        indices, support, age, streak)

    def __call__(self, *args, **kwargs):
        return _fit_rewrites(*args, **kwargs, generator="count", criterion="free", memory=self)

    def checkpoint_state(self):
        return {"version": 1, "receivers": [
            {"receiver": receiver, "base": proposal.base.hex(), "threshold": proposal.threshold,
             "indices": list(proposal.indices), "support": proposal.support, "age": proposal.age,
             "zero_gain_streak": proposal.zero_gain_streak}
            for receiver, proposal in sorted(self.pending.items())
        ]}


def assess(outputs, proposed, fitting, *, criterion="free", bit_cost=0, parameter_distance=0):
    """Score exact output changes using a shared frozen behavioral objective."""
    behavior = assess_outputs(outputs, proposed, fitting)
    gain = behavior.gain
    moved = int(behavior.out_distance)
    if criterion == "bit":
        utility = gain - np.float32(bit_cost)
    elif criterion == "functional":
        utility = gain - FUNCTIONAL_GAMMA * np.float32(moved)
    elif criterion == "free":
        utility = gain
    else:
        raise ValueError("unknown rewrite adaptation criterion")
    return Assessment(float(gain), float(behavior.benefit), float(behavior.harm), moved,
                      float(behavior.weighted_distance),
                      int(parameter_distance), float(bit_cost), float(utility))


def _proposal(indices, counts, tau, outputs, fitting, criterion, bit_cost):
    proposed = counts >= tau
    return Rewrite(indices, int(tau), counts, proposed, assess(
        outputs, proposed, fitting, criterion=criterion, bit_cost=bit_cost, parameter_distance=len(indices),
    ))


def _choose(best, proposed):
    first, second = best.assessment, proposed.assessment
    if second.utility > first.utility or (
        second.utility > 0 and second.utility == first.utility and second.movement < first.movement
    ):
        return proposed
    return best


def decode_thresholds(activation):
    """Decode ordered discrete thresholds from their exact executable tables."""
    tables = np.asarray(activation, dtype=np.bool_)
    if tables.ndim != 2 or not tables.shape[1]:
        raise ValueError("expected a receiver-by-address threshold table")
    if np.any(tables[:, :-1] & ~tables[:, 1:]):
        raise ValueError("rewrite synthesis requires suffix-of-ones threshold tables")
    return np.count_nonzero(~tables, axis=1)


def threshold_scores(counts, outputs, fitting, fan_in, criterion="free"):
    """Score each natural threshold, including both constant endpoints."""
    if criterion not in ("free", "functional"):
        raise ValueError("integer threshold synthesis uses behavioral or functional utility")
    q = np.asarray(fitting, dtype=np.float32)
    old = np.asarray(outputs, dtype=np.bool_)
    weights = q if criterion == "free" else q - FUNCTIONAL_GAMMA * (1 - 2 * old.astype(np.int8))
    histogram = np.zeros(fan_in + 2, dtype=np.float32)
    np.add.at(histogram, counts, weights)
    return np.cumsum(histogram[::-1], dtype=np.float32)[::-1]


def best_threshold(counts, outputs, fitting, fan_in, prior_tau, criterion="free"):
    """Choose an exact grouped threshold maximum with stable operating-point ties."""
    scores = threshold_scores(counts, outputs, fitting, fan_in, criterion)
    candidates = np.flatnonzero(scores == scores.max())
    chosen = np.argmin(np.abs(candidates - prior_tau))
    return int(candidates[chosen])


def count_opposition(inputs, counts, mixer, fitting, thresholds):
    """Rank every unary entry by its isolated weighted count-distance gain."""
    wants_one, wants_zero = fitting > 0, fitting < 0
    # The local slope can be informative arbitrarily far from the Boolean boundary.
    up = (wants_one & (counts < thresholds)) | (wants_zero & (counts >= thresholds - 1))
    down = (wants_one & (counts <= thresholds)) | (wants_zero & (counts >= thresholds))
    evidence = mixer_evidence(inputs, mixer[:, :, 0], mixer[:, :, 1], up, down, fitting)
    return _opposition(mixer, evidence)


def _entry_displacements(inputs, bits, indices):
    displacement = (inputs[:, indices // 2].T == (indices % 2)[:, None]).astype(np.int32)
    displacement *= (1 - 2 * bits[indices].astype(np.int32))[:, None]
    return displacement


def _count_prefix(inputs, counts, tau, bits, direction, fitting, pressure, inertia, criterion, work,
                  max_working_bytes):
    started = process_time()
    outputs = counts >= tau
    empty = np.empty(0, dtype=np.intp)
    best = _proposal(empty, counts, tau, outputs, fitting, criterion, 0)
    entries = np.flatnonzero(direction > 0)
    work.candidates += len(entries)
    if not len(entries):
        work.generation_cpu += process_time() - started
        return best
    order = np.argsort(-direction[entries], kind="stable")
    entries = entries[order]
    cost = np.cumsum(np.float32(inertia) - pressure[entries], dtype=np.float32)
    size = len(entries)
    if criterion == "bit":
        # A per-row upper bound on gain, reduced in the same precision as the
        # actual prefix gains. Remaining edit costs are all nonnegative.
        available = np.maximum(fitting * (1 - 2 * outputs.astype(np.int8)), 0).sum(dtype=np.float32)
        size = int(np.searchsorted(cost, available, side="right"))
    work.evaluated += size
    bytes_per_prefix = max(1, 14 * len(counts) + 32)
    chunk = max(1, max_working_bytes // bytes_per_prefix)
    work.working_bytes = max(work.working_bytes, entries.nbytes + cost.nbytes
                             + min(chunk, size) * bytes_per_prefix)
    carry = counts.astype(np.int32, copy=True)
    previous = outputs.astype(np.int8)
    work.generation_cpu += process_time() - started
    for start in range(0, size, chunk):
        stop = min(start + chunk, size)
        indices = entries[start:stop]
        # Every candidate affects one row of one unary table. Frozen source bits
        # make displacements additive even when the chosen edits interact.
        started = process_time()
        changed = _entry_displacements(inputs, bits, indices)
        np.cumsum(changed, axis=0, dtype=np.int32, out=changed)
        changed += carry
        carry = changed[-1].copy()
        work.generation_cpu += process_time() - started
        started = process_time()
        delta = (changed >= tau).astype(np.int8) - previous
        gains = (delta * fitting).sum(axis=1, dtype=np.float32)
        moves = np.count_nonzero(delta, axis=1)
        if criterion == "functional":
            utility = gains - FUNCTIONAL_GAMMA * moves.astype(np.float32)
        elif criterion == "bit":
            utility = gains - cost[start:stop]
        else:
            utility = gains
        candidates = np.flatnonzero(utility == utility.max())
        winner = candidates[np.argmin(moves[candidates])]
        if utility[winner] > 0:
            index = start + int(winner)
            proposal = _proposal(entries[:index + 1].copy(), changed[winner].copy(),
                                 tau, outputs, fitting, criterion, cost[index])
            best = _choose(best, proposal)
        work.evaluation_cpu += process_time() - started
    return best


def propose_receiver(inputs, counts, tau, bits, fitting, pressure, *, generator="count",
                     criterion="bit", direction=None, greedy_indices=None, greedy_counts=None,
                     inertia=32, max_working_bytes=_WORKSPACE_BYTES, work=None):
    """Build, evaluate, and select a rewrite while leaving the active receiver untouched.

    For a joint rewrite, we refit the ordered threshold on up to three count
    traces: current mixer, ordinary greedy mixer, and the best fixed-threshold
    count-directed mixer. This is a conditional neighborhood, with an exact
    threshold fit for each supplied count trace.
    """
    if generator not in ("count", "threshold", "count-threshold", "greedy-threshold"):
        raise ValueError("unknown rewrite generator")
    if criterion not in ("bit", "free", "functional") or (criterion == "bit" and generator != "count"):
        raise ValueError("threshold replacement requires free or functional utility")
    if max_working_bytes <= 0:
        raise ValueError("rewrite workspace must be positive")
    if work is None:
        work = ProposalWork()
    inputs = np.asarray(inputs)
    counts = np.asarray(counts)
    fitting = np.asarray(fitting, dtype=np.float32)
    bits = np.asarray(bits, dtype=np.bool_).reshape(-1)
    pressure = np.asarray(pressure, dtype=np.float32).reshape(-1)
    outputs = counts >= tau
    empty = np.empty(0, dtype=np.intp)
    base = _proposal(empty, counts, tau, outputs, fitting, criterion, 0)
    local = [base]
    if generator != "threshold" and greedy_indices is not None and len(greedy_indices):
        cost = (np.float32(inertia) - pressure[greedy_indices]).sum(dtype=np.float32)
        local.append(_proposal(greedy_indices, greedy_counts, tau, outputs, fitting, criterion, cost))
    if generator in ("count", "count-threshold"):
        if direction is None:
            started = process_time()
            direction = count_opposition(
                inputs, counts[:, None], bits.reshape(1, -1, 2), fitting[:, None], np.asarray([tau]),
            ).ravel()
            work.generation_cpu += process_time() - started
        searched = _count_prefix(inputs, counts, tau, bits, direction, fitting, pressure, inertia,
                                 criterion, work, max_working_bytes)
        if len(searched.indices):
            local.append(searched)
    best = base
    for proposal in local:
        best = _choose(best, proposal)
        if generator != "count":
            started = process_time()
            fan_in = inputs.shape[1]
            target = best_threshold(proposal.counts, outputs, fitting, fan_in, tau, criterion)
            fitted = _proposal(proposal.indices, proposal.counts, target, outputs, fitting,
                               criterion, proposal.assessment.bit_cost)
            work.threshold_cpu += process_time() - started
            work.thresholds_evaluated += fan_in + 2
            best = _choose(best, fitted)
    return best


def _fit_rewrites(inputs, counts, mixer, activation, fitting, mixer_evidence_0, activation_evidence,
                  mixer_pressure, activation_pressure, *, threshold, unit_scale=1, allocation="greedy",
                  conditional=False, pressure_policy="original", audit=False, generator, criterion, memory=None):
    started = process_time()
    if unit_scale != 1 or allocation != "greedy" or pressure_policy != "original":
        raise ValueError("rewrites use the ordinary FP32 learning stack")
    if activation_evidence is not None or activation_pressure is not None or conditional:
        raise ValueError("explicit threshold synthesis uses an ordered executable parameter")
    inputs, counts, fitting = map(np.asarray, (inputs, counts, fitting))
    mixer, activation = np.asarray(mixer, dtype=np.bool_), np.asarray(activation, dtype=np.bool_)
    trained = mixer_pressure is not None
    if trained != (mixer_evidence_0 is not None):
        raise ValueError("editable mixers need both pressure and fitting evidence")
    if not trained and generator != "threshold":
        raise ValueError("mixer rewrites require mixer pressure and fitting evidence")
    generate = np.any(fitting != 0, axis=0)
    old_tau = decode_thresholds(activation)
    pending = {} if memory is None else memory.pending.copy()
    anchor_losses = 0
    mixer_words = None
    if memory is not None:
        mixer_words = np.packbits(mixer.reshape(len(mixer), -1), axis=1, bitorder="little")
        for receiver, proposal in tuple(pending.items()):
            if receiver >= len(mixer) or max(proposal.indices) >= 2 * inputs.shape[1]:
                raise ValueError("pending rewrite does not fit this bank")
            if proposal.base != mixer_words[receiver].tobytes() or proposal.threshold != old_tau[receiver]:
                del pending[receiver]
                anchor_losses += 1
            else:
                generate[receiver] = False
    use_greedy = trained and generator != "threshold"
    initial_pressure_cpu = 0.0
    greedy = None
    if trained:
        mixer_evidence_0, mixer_pressure = _working_arrays(mixer, mixer_evidence_0, mixer_pressure, threshold)
        pre = _opposition(mixer, mixer_evidence_0)
        provisional = np.maximum(np.float32(0), mixer_pressure + pre)
        mix_eligible = provisional >= threshold
        initial_pressure_cpu = process_time() - started
        if use_greedy and generate.any():
            greedy = greedy_proposal(
                inputs, counts, mixer, activation, fitting, pre, mixer_pressure,
                mix_eligible & generate[:, None, None], threshold,
            )
    generation_started = process_time()
    new_tau = old_tau.copy()
    targets = mixer.copy()
    changed_counts = counts.copy()
    fresh_rows = np.flatnonzero(generate)
    direction = {}
    if generator in ("count", "count-threshold") and fresh_rows.size:
        # Keep the same reduction layout for immediate and pending proposals.
        ranked = count_opposition(inputs, counts, mixer, fitting, old_tau).reshape(len(mixer), -1)
        direction = {receiver: ranked[receiver] for receiver in map(int, fresh_rows)}
    work = ProposalWork(generation_cpu=process_time() - generation_started)
    greedy_counts = greedy.counts if greedy is not None else counts
    total_gain = total_benefit = total_harm = total_utility = total_cost = total_weighted_movement = 0.0
    total_movement = threshold_movement = positive_receivers = 0
    created = revisited = abandoned = zero_gain = harmful = committed_age = 0
    support_cpu = 0.0
    zeros = np.zeros(mixer.shape[1] * 2, dtype=np.float32)
    for receiver in sorted(set(pending).union(map(int, fresh_rows))):
        prior = pending.get(receiver)
        if prior is None:
            greedy_indices = np.flatnonzero(greedy.edits[receiver]) if greedy is not None else None
            selected = propose_receiver(
                inputs, counts[:, receiver], old_tau[receiver], mixer[receiver], fitting[:, receiver],
                mixer_pressure[receiver] if trained else zeros, generator=generator, criterion=criterion,
                direction=direction.get(receiver), greedy_indices=greedy_indices,
                greedy_counts=greedy_counts[:, receiver], inertia=threshold, work=work,
            )
        else:
            started_support = process_time()
            indices = np.asarray(prior.indices, dtype=np.intp)
            previous = counts[:, receiver]
            replacement = previous + _entry_displacements(inputs, mixer[receiver].ravel(), indices).sum(axis=0)
            remaining = np.float32(threshold) - mixer_pressure[receiver].ravel()[indices]
            selected = _proposal(indices, replacement, prior.threshold, previous >= prior.threshold,
                                 fitting[:, receiver], criterion, remaining.sum(dtype=np.float32))
            revisited += 1
            zero_gain += selected.assessment.gain == 0
            harmful += selected.assessment.gain < 0
            support_cpu += process_time() - started_support
        if memory is not None and (prior is not None or selected.assessment.utility > 0):
            started_support = process_time()
            gain = np.float32(selected.assessment.gain)
            age = 1 if prior is None else prior.age + 1
            support = gain if prior is None else max(np.float32(0), np.float32(prior.support) + gain)
            created += prior is None
            if support <= 0:
                del pending[receiver]
                abandoned += 1
                support_cpu += process_time() - started_support
                continue
            if support < threshold or gain <= 0:
                streak = prior.zero_gain_streak + 1 if prior is not None and gain == 0 else 0
                pending[receiver] = PendingRewrite(mixer_words[receiver].tobytes(), selected.threshold,
                                                   tuple(map(int, selected.indices)), float(support), age, streak)
                support_cpu += process_time() - started_support
                continue
            pending.pop(receiver, None)
            committed_age += age
            support_cpu += process_time() - started_support
        if selected.assessment.utility <= 0:
            continue
        targets[receiver, selected.indices // 2, selected.indices % 2] ^= True
        new_tau[receiver] = selected.threshold
        changed_counts[:, receiver] = selected.counts
        measured = selected.assessment
        total_gain += measured.gain
        total_benefit += measured.benefit
        total_harm += measured.harm
        total_utility += measured.utility
        total_cost += measured.bit_cost
        total_weighted_movement += measured.weighted_movement
        total_movement += measured.movement
        threshold_movement += abs(int(new_tau[receiver]) - int(old_tau[receiver]))
        positive_receivers += 1
    tables = np.arange(activation.shape[1])[None, :] >= new_tau[:, None]
    mix_edits = residual_audit = None
    ineligible = 0
    memory_started = process_time()
    if trained:
        mix_edits = targets ^ mixer
        ineligible = int(np.count_nonzero(mix_edits & ~mix_eligible))
        pressure, clipped = _cap_and_reset(provisional, mix_edits, threshold, threshold - 1 / 16)
        mixer_metrics = _family(mixer_evidence_0, pressure, mix_eligible, mix_edits, clipped, threshold)
        mixer_metrics["deferred"] = int(np.count_nonzero(mix_eligible & ~mix_edits))
    else:
        pressure = mix_eligible = None
        mixer_metrics = _family(None, None, None, None, None, threshold)
    memory_cpu = process_time() - memory_started
    residual_started = process_time()
    if audit and trained:
        changed = mix_edits.any(axis=(1, 2)) | (new_tau != old_tau)
        residual = pre.copy()
        if changed.any():
            _, d0, d1 = adjacent(changed_counts[:, changed], tables[changed])
            updated = targets[changed]
            fitted = mixer_evidence(inputs, updated[:, :, 0], updated[:, :, 1], d0, d1, fitting[:, changed])
            residual[changed] = _opposition(updated, fitted)
        residual_audit = DenseAudit(mixer_pressure, pre, residual, pressure, changed, mix_edits, mix_eligible)
    residual_cpu = process_time() - residual_started if audit and trained else 0.0
    greedy_cpu = greedy.cpu_seconds if greedy is not None else 0.0
    metrics = dict(
        mixer=mixer_metrics, activation=_family(None, None, None, None, None, threshold),
        optimizer_cpu_seconds=process_time() - started,
        inertia_cpu_seconds=initial_pressure_cpu + memory_cpu,
        selection_cpu_seconds=greedy_cpu + work.generation_cpu + work.evaluation_cpu + work.threshold_cpu + support_cpu,
        reconsideration_cpu_seconds=greedy_cpu,
        marginal_evaluations=greedy.marginals if greedy is not None else 0,
        sequential_edits_max=greedy.sequential_max if greedy is not None else 0,
        conditional_cpu_seconds=0.0, conditional_receivers=0, audit_cpu_seconds=residual_cpu,
        rewrite_candidate_entries=work.candidates, rewrite_prefixes_evaluated=work.evaluated,
        rewrite_thresholds_evaluated=work.thresholds_evaluated,
        rewrite_working_bytes=work.working_bytes, rewrite_accepted_receivers=positive_receivers,
        rewrite_ineligible_edits=ineligible,
        rewrite_threshold_edits=int(np.count_nonzero(new_tau != old_tau)),
        rewrite_threshold_movement=threshold_movement, rewrite_output_movement=total_movement,
        rewrite_weighted_output_movement=total_weighted_movement,
        rewrite_behavioral_gain=total_gain, rewrite_benefit=total_benefit, rewrite_harm=total_harm,
        rewrite_bit_cost=total_cost, rewrite_utility=total_utility,
        proposal_generation_cpu_seconds=work.generation_cpu,
        proposal_evaluation_cpu_seconds=work.evaluation_cpu,
        threshold_synthesis_cpu_seconds=work.threshold_cpu,
    )
    if memory is not None:
        metrics.update(pending_created=created, pending_revisited=revisited, pending_abandoned=abandoned,
                       pending_zero_gain=zero_gain, pending_harmful=harmful, pending_anchor_losses=anchor_losses,
                       pending_committed_age=committed_age, pending_count=len(pending),
                       pending_max_age=max((item.age for item in pending.values()), default=0),
                       pending_max_zero_gain_streak=max((item.zero_gain_streak for item in pending.values()), default=0),
                       pending_support_cpu_seconds=support_cpu)
        memory.pending = pending
    return DenseFit(targets, tables, pressure, None, mixer_evidence_0, None, mix_edits, None,
                    mix_eligible, None, metrics, residual_audit)


def rewrite_transition(generator="count", criterion="bit"):
    """Use a specific proposal neighborhood and acceptance rule in ArrayTrainer."""
    return partial(_fit_rewrites, generator=generator, criterion=criterion)
