"""Experimental commitment controls for the point-basis statistical learner."""

from dataclasses import dataclass, replace
from math import fsum, prod
from time import process_time

import numpy as np

from .adaptation import GlobalAdaptation
from .learner import ArrayTrainer, ArrayUpdate


_MODES = ("acceptance", "alternating", "synchronous_half", "substeps", "frozen")
_HIDDEN = frozenset(("mixer", "receiving"))
_ALL = _HIDDEN | {"head"}


def _count_ratios(before, after, labels):
    """Ratio of the new to old smoothed true-class probability as integers."""
    rows = np.arange(len(labels))
    before_true = before[rows, labels].astype(np.int64) + 1
    after_true = after[rows, labels].astype(np.int64) + 1
    before_total = before.sum(axis=1, dtype=np.int64) + before.shape[1]
    after_total = after.sum(axis=1, dtype=np.int64) + after.shape[1]
    return before_total * after_true, after_total * before_true


def _log_count_ratios(numerator, denominator):
    delta = numerator - denominator
    # Evaluate the larger-to-smaller ratio so log1p's argument stays away
    # from -1 and swapping executables negates the result exactly.
    return np.sign(delta) * np.log1p(np.abs(delta) / np.minimum(numerator, denominator))


def count_gain(before, after, labels):
    """Mean count-CE improvement without subtracting nearly equal losses."""
    numerator, denominator = _count_ratios(before, after, labels)
    return float(_log_count_ratios(numerator, denominator).mean())


def count_decision(before, after, labels):
    """Return the mean gain and an exact comparison near rounding ties."""
    numerator, denominator = _count_ratios(before, after, labels)
    if np.array_equal(numerator, denominator):
        return 0.0, 0
    rows = _log_count_ratios(numerator, denominator)
    gain = fsum(rows)
    # fsum controls cancellation of already rounded terms. Near their
    # aggregate roundoff, compare the product of the original rational odds.
    margin = 16 * np.finfo(np.float64).eps * fsum(np.abs(rows))
    if abs(gain) <= margin:
        a, b = prod(map(int, numerator)), prod(map(int, denominator))
        return float(np.log1p((a - b) / b)) / len(rows), (a > b) - (a < b)
    return gain / len(rows), 1 if gain > 0 else -1


@dataclass(frozen=True)
class SubstepTransition:
    before: tuple
    after: tuple
    entries: dict
    fit_gain: float | None = None


class _CheckpointedAdaptation(GlobalAdaptation):
    def to_payload(self, *, arrays=False):
        payload = super().to_payload(arrays=arrays)
        payload["stability"] = {"mode": self.mode, "first_family": self.first_family, "updates": self.updates}
        return payload


class StabilityTrainer(ArrayTrainer):
    """Evaluate or stagger frozen proposals without changing the evidence law."""

    def __init__(self, model, *, mode, first_family="mixer", completed_updates=None, optimizer_state=None, **options):
        if mode not in _MODES or first_family not in _HIDDEN:
            raise ValueError("unknown stability policy or substep order")
        options = {"policy": "statistical", "objective": "count", "eta": 1.0, **options}
        if (options["policy"], options["objective"], options["eta"], options.get("commitment", "fixed")) != (
            "statistical", "count", 1.0, "fixed"
        ):
            raise ValueError("stability policies require deterministic statistical count learning")
        super().__init__(model, optimizer_state=optimizer_state, **options)
        saved = None if optimizer_state is None else optimizer_state.get("stability")
        if saved is not None:
            if saved["mode"] != mode or saved["first_family"] != first_family:
                raise ValueError("checkpoint stability policy differs from the requested policy")
            if completed_updates is not None and completed_updates != saved["updates"]:
                raise ValueError("checkpoint batch clock differs from the requested clock")
            completed_updates = saved["updates"]
        if completed_updates is None:
            completed_updates = 0
        if type(completed_updates) is not int or completed_updates < 0:
            raise ValueError("completed updates must be a nonnegative integer")
        adapter = _CheckpointedAdaptation.from_payload(self.adaptation.to_payload(arrays=True))
        adapter.mode, adapter.first_family, adapter.updates = mode, first_family, completed_updates
        self.adaptation = adapter

    @staticmethod
    def _kind(name):
        return name.rsplit(".", 1)[-1]

    def _prepare(self, batch, executable, kinds=None):
        banks, head = executable
        frozen, fitting, direct, timing = self._learning_trace(batch, banks=banks, head_bits=head)
        families, evidence = self._global_evidence(frozen, fitting, direct, timing,
                                                   banks=banks, head_bits=head, kinds=kinds)
        started = process_time()
        candidates = {}
        for name, (bits, observations) in families.items():
            previous = self.adaptation.states.get(name)
            if previous is not None and previous.signed.shape != bits.shape:
                raise ValueError("adjustable family shape differs from the checkpoint state")
            candidates[name], _ = self.adaptation._propose(bits, observations, previous, 1, reset=False)
        timing["optimizer"] = process_time() - started
        update = ArrayUpdate(frozen, fitting, evidence, (), candidates.get("head"), timing, candidates)
        return update, families

    def _settle(self, update, families, allowed, *, reject=False):
        """Reset committed histories only and retain the rest of the new evidence."""
        started = process_time()
        entries = {}
        for name, fit in update.entries.items():
            permitted = self._kind(name) in allowed
            proposed = fit.metrics["eligible"] if permitted else 0
            accepted = fit.eligible if permitted and not reject else np.zeros_like(fit.eligible)
            committed = proposed if not reject else 0
            old = ((fit.moments.signed[accepted], fit.moments.squared[accepted]) if committed else None)
            retained = fit.moments.reset(accepted, in_place=name in self.adaptation.states)
            metrics = {**fit.metrics, "proposed": proposed, "committed": committed,
                       "deferred": fit.metrics["eligible"] - proposed, "rejected": proposed - committed}
            entries[name] = replace(
                fit, bits=fit.bits if committed else families[name][0], accepted=accepted,
                moments=retained, metrics=metrics, _committed_moments=old,
            )
        update.timing["optimizer"] += process_time() - started
        return replace(update, entries=entries, head_result=entries.get("head"))

    def _snapshot_proposal(self, executable, update):
        return self._proposed_executable(*executable, update.entries)

    def _allowed(self):
        mode = self.adaptation.mode
        if mode == "frozen":
            return frozenset()
        if mode in ("alternating", "synchronous_half"):
            first_turn = self.adaptation.updates % 2 == 0
            if mode == "synchronous_half":
                return _ALL if first_turn else frozenset(("head",))
            first = self.adaptation.first_family
            return frozenset((first, "head")) if first_turn else _ALL - {first}
        return _ALL

    def _single(self, batch, before):
        update, families = self._prepare(batch, before)
        summary = {}
        if self.adaptation.mode == "acceptance":
            started = process_time()
            proposed = any(fit.metrics["eligible"] for fit in update.entries.values())
            after = before
            gain, sign = 0.0, 0
            if proposed:
                after = self._snapshot_proposal(before, update)
                scores = self.forward(batch[0], banks=after[0], head_bits=after[1]).head.scores
                gain, sign = count_decision(update.forward.head.scores, scores, batch[1])
            update.timing["proposal_evaluation"] = process_time() - started
            update = self._settle(update, families, _ALL, reject=sign <= 0)
            summary = {"fit_gain": gain, "accepted_proposal": sign > 0, "objective_tie": proposed and sign == 0}
            return update, after if sign > 0 else before, summary
        update = self._settle(update, families, self._allowed())
        return update, self._snapshot_proposal(before, update), summary

    def _substeps(self, batch, before):
        active = frozenset(("mixer",)) if self.adaptation.first_family == "mixer" else _ALL - {"mixer"}
        first, families = self._prepare(batch, before, active)
        first = self._settle(first, families, active)
        between = self._snapshot_proposal(before, first)
        remaining = _ALL - active
        second, families = self._prepare(batch, between, remaining)
        second = self._settle(second, families, remaining)
        after = self._snapshot_proposal(between, second)
        gain = count_gain(first.forward.head.scores, second.forward.head.scores, batch[1])
        transitions = (SubstepTransition(before, between, first.entries, gain),
                       SubstepTransition(between, after, second.entries))
        evidence = tuple(tuple(a if a is not None else b for a, b in zip(left, right, strict=True))
                         for left, right in zip(first.evidence[:-1], second.evidence[:-1], strict=True))
        head_evidence = first.evidence[-1] if "head" in active else second.evidence[-1]
        timing = {key: first.timing[key] + second.timing[key] for key in first.timing}
        entries = first.entries | second.entries
        update = ArrayUpdate(first.forward, first.fitting, (*evidence, head_evidence), (), entries["head"],
                             timing, entries, transitions)
        return update, after, {"fit_gain_first": gain}

    def step(self, batch, *, eta=None):
        if eta not in (None, 1):
            raise ValueError("stability controls use deterministic commitment")
        before = self.banks, self.head_bits
        run = self._substeps if self.adaptation.mode == "substeps" else self._single
        update, (banks, head), summary = run(batch, before)
        states = {name: fit.moments for name, fit in update.entries.items()}
        if self.adaptation.states and self.adaptation.states.keys() != states.keys():
            raise ValueError("adjustable family keys differ from the checkpoint state")
        totals = {key: sum(fit.metrics[key] for fit in update.entries.values())
                  for key in ("eligible", "proposed", "committed", "rejected", "deferred")}
        # Publish only after all provisional forwards and resets succeed.
        self.banks, self.head_bits, self.adaptation.states = banks, head, states
        self.adaptation.updates += 1
        return replace(update, collective={"mode": self.adaptation.mode, **totals, **summary})
