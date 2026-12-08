"""Collective mixer edit allocation on one frozen global trace."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from time import process_time

from .bitvectors import _require_int, batch_mask
from .credit import _check_trace
from .dense import DenseReceiver, DenseTrace, activation_evidence, dense_trace, occupied_addresses
from .graded_credit import PackedWeight, weight_difference
from .optimization import OptimizerState, _advance, propose_update
from .program import AggregationCache, replace_parameters


ADAPTATION_MODES = ("independent", "top-one", "greedy")


@dataclass
class FamilyAdaptation:
    """Measured evidence coverage and pressure transitions in one parameter family."""

    entries: int = 0
    nonzero_evidence: int = 0
    eligible: int = 0
    committed: int = 0
    deferred: int = 0
    clipped: int = 0
    pressure_sum: int = 0
    positive_pressure_entries: int = 0

    def add(self, other: FamilyAdaptation) -> None:
        self.entries += other.entries
        self.nonzero_evidence += other.nonzero_evidence
        self.eligible += other.eligible
        self.committed += other.committed
        self.deferred += other.deferred
        self.clipped += other.clipped
        self.pressure_sum += other.pressure_sum
        self.positive_pressure_entries += other.positive_pressure_entries


@dataclass
class AdaptationMetrics:
    """Optional measured work and applied votes, separate from optimizer state."""

    mixer: FamilyAdaptation = field(default_factory=FamilyAdaptation)
    activation: FamilyAdaptation = field(default_factory=FamilyAdaptation)
    head: FamilyAdaptation = field(default_factory=FamilyAdaptation)
    receivers: dict[int, tuple[FamilyAdaptation, FamilyAdaptation]] = field(default_factory=dict)
    optimizer_cpu_seconds: float = 0.0
    inertia_cpu_seconds: float = 0.0
    allocation_cpu_seconds: float = 0.0
    selection_cpu_seconds: float = 0.0
    reconsideration_cpu_seconds: float = 0.0
    conditional_cpu_seconds: float = 0.0
    marginal_evaluations: int = 0
    conditional_receivers: int = 0
    evidence: tuple[tuple[int, ...], ...] = ()

    def summary(self, *, receivers: bool = False) -> dict:
        result = {
            "mixer": asdict(self.mixer),
            "activation": asdict(self.activation),
            "head": asdict(self.head),
            "marginal_evaluations": self.marginal_evaluations,
            "conditional_receivers": self.conditional_receivers,
            "optimizer_cpu_seconds": self.optimizer_cpu_seconds,
            "inertia_cpu_seconds": self.inertia_cpu_seconds,
            "allocation_cpu_seconds": self.allocation_cpu_seconds,
            "selection_cpu_seconds": self.selection_cpu_seconds,
            "reconsideration_cpu_seconds": self.reconsideration_cpu_seconds,
            "conditional_cpu_seconds": self.conditional_cpu_seconds,
        }
        if receivers:
            result["receivers"] = {
                signal: {"mixer": asdict(mixer), "activation": asdict(activation)}
                for signal, (mixer, activation) in self.receivers.items()
            }
        return result


@dataclass(frozen=True, slots=True)
class _Candidate:
    entry: int
    opposing: int
    pressure: int


def mixer_pending(cell: DenseReceiver, votes: Sequence[int], pressures: Sequence[int], threshold: int):
    """Process every mixer vote once, before restricting executable edits."""
    pending = []
    eligible = []
    for entry, (vote, pressure) in enumerate(zip(votes, pressures, strict=True)):
        _require_int(vote, "evidence value")
        _require_int(pressure, "pressure value")
        if not 0 <= pressure < threshold:
            raise ValueError("mixer pressure must be below the committed threshold")
        old_bit = cell.mixer_codes[entry // 2] & (1 << (entry % 2))
        opposing = -vote if old_bit else vote
        updated = max(0, pressure + opposing)
        pending.append(updated)
        if updated >= threshold:
            eligible.append(_Candidate(entry, opposing, pressure))
    return pending, eligible


def _candidate_rank(candidate: _Candidate) -> tuple[int, int, int]:
    return candidate.opposing, candidate.pressure, -candidate.entry


def _bit_effect(cell: DenseReceiver, entry: int, trace: Sequence[int], full: int) -> tuple[int, bool]:
    source = trace[cell.sources[entry // 2]]
    rows = source if entry % 2 else full ^ source
    return rows, not bool(cell.mixer & (1 << entry))


def _shift_count(planes: tuple[int, ...], rows: int, rising: bool) -> tuple[int, ...]:
    """Increment or decrement packed count lanes on the supplied mask."""
    shifted = list(planes)
    for place, old in enumerate(planes):
        if not rows:
            break
        shifted[place] ^= rows
        rows &= old if rising else ~old
    if rows:
        if not rising:
            raise ValueError("mixer proposal decremented a zero count")
        shifted.append(rows)
    return tuple(shifted)


def _from_planes(planes: tuple[int, ...], activation: int, fan_in: int, full: int) -> DenseTrace:
    occupied = occupied_addresses(planes, full)
    output = sum(rows for count, rows in occupied if activation & (1 << count))
    return DenseTrace(planes, occupied, output, activation, fan_in)


def _local_trace(cell, trace, full, cache):
    if cache is not None:
        frozen = cache.get(cell)
        if frozen is not None:
            return frozen
    return dense_trace(cell, trace, full)


def _greedy(
    cell, trace, frozen, full, weight, candidates, threshold, profile,
) -> tuple[tuple[int, ...], DenseTrace]:
    """Reconsider eligible bits against a local proposed count state."""
    remaining = {c.entry: (c, *_bit_effect(cell, c.entry, trace, full)) for c in candidates}
    selected = []
    current = frozen
    while remaining:
        started = process_time() if profile is not None else 0.0
        transitions = tuple(n | p for n, p in current.adjacent)
        best = None
        best_improvement = 0
        for entry, (candidate, rows, rising) in remaining.items():
            changed = rows & transitions[not rising]
            gain = weight_difference(current.output, current.output ^ changed, weight, full) if changed else 0
            improvement = gain - (threshold - candidate.pressure)
            if improvement > best_improvement or (improvement == best_improvement and best is not None and entry < best):
                best, best_improvement = entry, improvement
        if profile is not None:
            profile.marginal_evaluations += len(remaining)
        if best is None:
            if profile is not None:
                profile.reconsideration_cpu_seconds += process_time() - started
            break
        _, affected, rising = remaining.pop(best)
        selected.append(best)
        counts = _shift_count(current.planes, affected, rising)
        current = _from_planes(counts, cell.activation, len(cell.sources), full)
        if profile is not None:
            profile.reconsideration_cpu_seconds += process_time() - started
    return tuple(selected), current


def _ordinary(word, evidence, pressures, threshold, metrics, profile):
    started = process_time() if profile is not None else 0.0
    updated, next_pressure = _advance(word, evidence, pressures, threshold)
    if profile is not None:
        profile.inertia_cpu_seconds += process_time() - started
    if metrics is not None:
        edits = (word ^ updated).bit_count()
        metrics.add(_family(evidence, next_pressure, edits, edits))
    return updated, next_pressure


def _family(evidence, pressures, eligible, committed, clipped=0):
    return FamilyAdaptation(
        entries=len(evidence),
        nonzero_evidence=sum(value != 0 for value in evidence),
        eligible=eligible,
        committed=committed,
        deferred=eligible - committed,
        clipped=clipped,
        pressure_sum=sum(pressures),
        positive_pressure_entries=sum(value != 0 for value in pressures),
    )


def _fit_receiver(cell, trace, full, votes, old_pressures, threshold, weight, mode, conditional, cache, profile):
    mixer_metrics = FamilyAdaptation() if profile is not None else None
    activation_metrics = FamilyAdaptation() if profile is not None else None
    mixer_bits = cell.mixer_bits if cell.train_mixer else 0
    mixer_votes = votes[:mixer_bits]
    activation_votes = votes[mixer_bits:]
    new_mixer = cell.mixer
    new_activation = cell.activation
    mixer_pressure = ()
    activation_pressure = ()
    proposed_trace = None
    if cell.train_mixer:
        mixer_old_pressure = old_pressures[:mixer_bits]
        started = process_time() if profile is not None else 0.0
        reconsidered = profile.reconsideration_cpu_seconds if profile is not None else 0.0
        if mode == "independent":
            new_mixer, mixer_pressure = _ordinary(
                cell.mixer, mixer_votes, mixer_old_pressure, threshold, mixer_metrics, profile,
            )
        else:
            pending, eligible = mixer_pending(cell, mixer_votes, mixer_old_pressure, threshold)
            allocation_started = process_time() if profile is not None else 0.0
            if profile is not None:
                profile.inertia_cpu_seconds += allocation_started - started
            chosen = ()
            if eligible:
                if mode == "top-one":
                    chosen = (max(eligible, key=_candidate_rank).entry,)
                else:
                    frozen = _local_trace(cell, trace, full, cache)
                    chosen, proposed_trace = _greedy(cell, trace, frozen, full, weight, eligible, threshold, profile)
            selected = set(chosen)
            for candidate in eligible:
                entry = candidate.entry
                if entry in selected:
                    new_mixer ^= 1 << entry
                    pending[entry] = 0
                else:
                    pending[entry] = threshold - 1
            mixer_pressure = tuple(pending)
            if profile is not None:
                local_reevaluation = profile.reconsideration_cpu_seconds - reconsidered
                profile.allocation_cpu_seconds += process_time() - allocation_started - local_reevaluation
            if mixer_metrics is not None:
                deferred = len(eligible) - len(chosen)
                mixer_metrics = _family(mixer_votes, mixer_pressure, len(eligible), len(chosen), deferred)
        if profile is not None:
            local_reevaluation = profile.reconsideration_cpu_seconds - reconsidered
            profile.selection_cpu_seconds += process_time() - started - local_reevaluation
    if cell.train_activation:
        if conditional and new_mixer != cell.mixer:
            started = process_time() if profile is not None else 0.0
            if proposed_trace is None:
                if mode == "top-one":
                    frozen = _local_trace(cell, trace, full, cache)
                    entry = (new_mixer ^ cell.mixer).bit_length() - 1
                    rows, rising = _bit_effect(cell, entry, trace, full)
                    proposed_trace = _from_planes(
                        _shift_count(frozen.planes, rows, rising), cell.activation, len(cell.sources), full,
                    )
                else:
                    modified = cell.with_table(new_mixer | (cell.activation << mixer_bits))
                    proposed_trace = dense_trace(modified, trace, full)
            activation_votes = activation_evidence(proposed_trace, cell.activation_bits, weight=weight)
            if profile is not None:
                profile.conditional_cpu_seconds += process_time() - started
                profile.conditional_receivers += 1
        new_activation, activation_pressure = _ordinary(
            cell.activation, activation_votes, old_pressures[mixer_bits:], threshold, activation_metrics, profile,
        )
    updated = (new_mixer if mixer_bits else 0) | (new_activation << mixer_bits if cell.train_activation else 0)
    return updated, mixer_pressure + activation_pressure, mixer_votes + activation_votes, mixer_metrics, activation_metrics


def propose_dense_update(
    state: OptimizerState, trace: Sequence[int], evidence: Sequence[Sequence[int]], batch_size: int,
    threshold: int, *, weights: Sequence[PackedWeight], mode: str = "top-one",
    conditional: bool = False, profile: AdaptationMetrics | None = None,
    aggregation_cache: AggregationCache | None = None,
) -> OptimizerState:
    """Allocate edits from frozen wishes and commit all receivers simultaneously.

    Non-dense tables retain ordinary inertia. Top-one ranks opposing evidence,
    old pressure, and then ascending bit index. Greedy accepts only strictly
    positive penalized local improvements among originally eligible bits.
    Unselected eligible mixer pressure is capped at threshold minus one.
    Conditional activation votes use counts after the locally proposed mixer
    changes but the original input trace, wishes, and activation pressure.
    """
    if mode not in ADAPTATION_MODES:
        raise ValueError("unsupported dense adaptation mode")
    _require_int(threshold, "threshold")
    if threshold < 1:
        raise ValueError("threshold must be positive")
    program = state.program
    if program.has_trainable_routes:
        raise ValueError("dense adaptation supports fixed operands")
    if (mode != "independent" or conditional) and any(
        isinstance(cell, DenseReceiver) and cell.centered_offset is not None for cell in program.cells
    ):
        raise ValueError("centered dense control uses independent mixer updates")
    trainable = program.trainable_signals
    if mode == "independent" and not conditional and profile is None:
        return propose_update(state, trainable, evidence, threshold)
    full = batch_mask(batch_size)
    _check_trace(program, trace, full)
    if len(weights) != len(trace):
        raise ValueError("weights must cover the frozen signal trace")
    if len(evidence) != len(trainable) or len(state.pressures) != len(trainable):
        raise ValueError("evidence and pressures must match trainable signals")
    started = process_time() if profile is not None else 0.0
    if profile is not None:
        profile.mixer = FamilyAdaptation()
        profile.activation = FamilyAdaptation()
        profile.head = FamilyAdaptation()
        profile.receivers = {}
        profile.inertia_cpu_seconds = profile.allocation_cpu_seconds = profile.selection_cpu_seconds = 0.0
        profile.reconsideration_cpu_seconds = profile.conditional_cpu_seconds = 0.0
        profile.marginal_evaluations = profile.conditional_receivers = 0
    tables, pressures = {}, []
    applied_votes = []
    for signal, votes, old_pressure in zip(trainable, evidence, state.pressures, strict=True):
        cell = program.cells[signal - program.n_inputs]
        if len(votes) != cell.adjustable_bits or len(old_pressure) != cell.adjustable_bits:
            raise ValueError(f"evidence and pressures must match adjustable entries for signal {signal}")
        row = tuple(votes)
        if isinstance(cell, DenseReceiver):
            table, pressure, applied, mixer, activation = _fit_receiver(
                cell, trace, full, row, old_pressure, threshold, weights[signal], mode, conditional,
                aggregation_cache, profile,
            )
            if profile is not None:
                profile.mixer.add(mixer)
                profile.activation.add(activation)
                profile.receivers[signal] = (mixer, activation)
        else:
            table, pressure = _ordinary(
                cell.table, row, old_pressure, threshold, profile.head if profile is not None else None, profile,
            )
            applied = row
        if table != cell.table:
            tables[signal] = table
        pressures.append(pressure)
        if profile is not None:
            applied_votes.append(applied)
    after = OptimizerState(replace_parameters(program, tables), tuple(pressures))
    if profile is not None:
        profile.evidence = tuple(applied_votes)
        profile.optimizer_cpu_seconds = process_time() - started
    return state if not tables and after.pressures == state.pressures else after
