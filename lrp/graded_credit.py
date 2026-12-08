"""Packed signed backward propagation and agreement-weighted LUT evidence."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import zip_longest
from time import process_time

from .bitvectors import batch_mask
from .dense import DenseReceiver, dense_evidence
from .credit import ObservationMask, _check_trace, _local_sensitivities, _supervision
from .lut import _pattern_masks_variable
from .program import AggregationCache, Program, _cell_offset, _dense_state

AGREEMENT_SCALE = 16
GRADED_MODES = ("signed-sign", "signed-raw", "signed-normalized", "local-normalized")


@dataclass(frozen=True, slots=True)
class PackedWeight:
    """Least-significant-first packed planes, separated by sign for fitting."""

    negative: tuple[int, ...] = ()
    positive: tuple[int, ...] = ()


_EMPTY = PackedWeight()


@dataclass(frozen=True)
class GradedCredit:
    """Projected fitting signs, packed fitting weights and their integer unit scale."""

    preferences: tuple[tuple[int, int], ...]
    weights: tuple[PackedWeight, ...]
    unit_scale: int


@dataclass
class GradedCreditMetrics:
    """Optional timings and exact plane metrics for a frozen backward pass.

    Captured path counts have the same plane layout as a PackedWeight, but
    the negative and positive path counts can both be nonzero on one row.
    Frontier storage counts live pending accumulators, excluding input,
    returned weights and Python object overhead.
    """

    capture_paths: bool = False
    aggregation_cpu_seconds: float = 0.0
    sensitivity_cpu_seconds: float = 0.0
    normalization_cpu_seconds: float = 0.0
    peak_count_planes: int = 0
    peak_frontier_planes: int = 0
    peak_path_mass: int = 0
    peak_abs_credit: int = 0
    peak_output_weight_planes: int = 0
    conflicting_positions: int = 0
    cancelling_positions: int = 0
    rounded_to_zero: int = 0
    consumer_requests: int = 0
    path_counts: list[PackedWeight] = field(default_factory=list)

    def reset(self, size: int) -> None:
        self.__init__(capture_paths=self.capture_paths)
        if self.capture_paths:
            self.path_counts = [_EMPTY] * size


def unit_weight(zero: int, one: int) -> PackedWeight:
    """Represent a pair of disjoint unit fitting masks."""
    if not (zero or one):
        return _EMPTY
    return PackedWeight((zero,) if zero else (), (one,) if one else ())


def _union(planes: Sequence[int]) -> int:
    mask = 0
    for plane in planes:
        mask |= plane
    return mask


def _trim(planes: list[int]) -> tuple[int, ...]:
    while planes and not planes[-1]:
        planes.pop()
    return tuple(planes)


def _add_masked(
    acc: list[int], a: Sequence[int], a_mask: int, b: Sequence[int] = (), b_mask: int = 0,
) -> None:
    """Add two plane vectors whose masks select mutually exclusive rows."""
    if not a_mask:
        a = ()
    if not b_mask:
        b = ()
    if not (a or b):
        return
    carry = 0
    for place, (a_bit, b_bit) in enumerate(zip_longest(a, b, fillvalue=0)):
        term = (a_bit & a_mask) | (b_bit & b_mask)
        if place == len(acc):
            acc.append(term ^ carry)
            carry &= term
        else:
            previous = acc[place]
            different = previous ^ term
            acc[place] = different ^ carry
            carry = (previous & term) | (different & carry)
    place = max(len(a), len(b))
    while carry and place < len(acc):
        carry, acc[place] = carry & acc[place], carry ^ acc[place]
        place += 1
    if carry:
        acc.append(carry)
    while acc and not acc[-1]:
        acc.pop()


def _at_least(left: Sequence[int], right: Sequence[int], eligible: int) -> int:
    reached = eligible
    for a, b in zip_longest(left, right, fillvalue=0):
        different = a ^ b
        reached = (reached & ~different) | (a & different)
    return reached & eligible


def _signs(negative: Sequence[int], positive: Sequence[int]) -> tuple[int, int]:
    zero = one = 0
    for n_bit, p_bit in zip_longest(negative, positive, fillvalue=0):
        different = n_bit ^ p_bit
        zero = (zero & ~different) | (n_bit & different)
        one = (one & ~different) | (p_bit & different)
    return zero, one


def _subtract_masked(
    left: Sequence[int], right: Sequence[int], rows: int,
) -> tuple[int, ...]:
    """Subtract on selected rows, on which left must be at least right."""
    borrow = 0
    result = []
    for a, b in zip_longest(left, right, fillvalue=0):
        b &= rows
        different = a ^ b
        result.append(different ^ borrow)
        borrow = (b & ~a) | (borrow & ~different)
    return _trim(result)


def _absolute(
    negative: Sequence[int], positive: Sequence[int], zero: int, one: int,
) -> tuple[int, ...]:
    if not (zero or one):
        return ()
    if not negative:
        return tuple(positive)
    if not positive:
        return tuple(negative)
    if not zero:
        return _subtract_masked([plane & one for plane in positive], negative, one)
    if not one:
        return _subtract_masked([plane & zero for plane in negative], positive, zero)
    left, right = [], []
    for n_bit, p_bit in zip_longest(negative, positive, fillvalue=0):
        left.append((n_bit & zero) | (p_bit & one))
        right.append((p_bit & zero) | (n_bit & one))
    return _subtract_masked(left, right, zero | one)


def _mass(negative: Sequence[int], positive: Sequence[int], rows: int) -> tuple[int, ...]:
    result = [plane & rows for plane in negative]
    _add_masked(result, positive, rows)
    return _trim(result)


def _normalized_magnitude(
    magnitude: Sequence[int], mass: Sequence[int], rows: int,
) -> tuple[int, ...]:
    """Round 16*|credit|/mass, with half ties away from zero, on nonempty rows."""
    # A five-bit restoring division computes floor((32*|c|+m)/(2*m)).
    remainder = [0] * 5 + [plane & rows for plane in magnitude]
    _add_masked(remainder, mass, rows)
    quotient = [0] * 5
    for place in range(4, -1, -1):
        divisor = (0,) * (place + 1) + tuple(mass)
        reached = _at_least(remainder, divisor, rows)
        quotient[place] = reached
        if reached:
            remainder = _subtract_masked(remainder, divisor, reached)
    return _trim(quotient)


def _fitting_weight(
    negative: Sequence[int], positive: Sequence[int], zero: int, one: int, mode: str,
) -> PackedWeight:
    if mode == "signed-sign":
        return unit_weight(zero, one)
    if not (zero or one):
        return _EMPTY
    if mode == "signed-raw":
        if not negative:
            return PackedWeight((), tuple(positive))
        if not positive:
            return PackedWeight(tuple(negative), ())
        magnitude = _absolute(negative, positive, zero, one)
    else:
        rows = (zero | one) & _union(negative) & _union(positive)
        unopposed = (zero | one) ^ rows
        if not rows:
            return PackedWeight((0, 0, 0, 0, zero) if zero else (), (0, 0, 0, 0, one) if one else ())
        magnitude = _absolute(negative, positive, zero & rows, one & rows)
        mass = _mass(negative, positive, rows)
        # Conflicted rows can round all the way to 16. Reserve that same top
        # plane for rows with unanimous requests.
        normalized = list(_normalized_magnitude(magnitude, mass, rows))
        normalized += [0] * (5 - len(normalized))
        normalized[4] |= unopposed
        magnitude = normalized
    return PackedWeight(_trim([plane & zero for plane in magnitude]),
                        _trim([plane & one for plane in magnitude]))


def _highest(planes: Sequence[int], full_mask: int) -> int:
    """Select the largest represented unsigned number without unpacking examples."""
    candidates = full_mask
    maximum = 0
    for plane in reversed(planes):
        preferred = candidates & plane
        maximum = (maximum << 1) | bool(preferred)
        if preferred:
            candidates = preferred
    return maximum


def _at(planes: Sequence[int], row: int) -> int:
    return sum(1 << place for place, plane in enumerate(planes) if plane & (1 << row))


def weight_at(weight: PackedWeight, row: int) -> int:
    """Read one example's signed weight for scalar reference checks and diagnostics."""
    return _at(weight.positive, row) - _at(weight.negative, row)


def mass_at(paths: PackedWeight, row: int) -> int:
    """Read one example's combined positive and negative path mass for diagnostics."""
    return _at(paths.positive, row) + _at(paths.negative, row)


def graded_credit(
    program: Program, trace: Sequence[int], targets: Sequence[int], batch_size: int,
    observation_mask: ObservationMask = None, *,
    aggregation_cache: AggregationCache | None = None,
    mode: str = "signed-sign", metrics: GradedCreditMetrics | None = None,
    conflicts: list[int] | None = None,
    propagate_inputs: bool = True,
) -> GradedCredit:
    """Propagate full signed path counts or a locally normalized majority."""

    if mode not in GRADED_MODES:
        raise ValueError(f"unknown graded credit mode {mode!r}")
    full, targets, observed = _supervision(program, targets, batch_size, observation_mask)
    _check_trace(program, trace, full)
    cache = {} if aggregation_cache is None else aggregation_cache
    first_source = 0 if propagate_inputs else program.n_inputs
    counts: list[tuple[list[int], list[int]] | None] = [None] * len(trace)
    weights = [_EMPTY] * len(trace)
    preferences = [(0, 0)] * len(trace)
    local = mode == "local-normalized"
    encoded = mode in ("local-normalized", "signed-normalized")
    scale = AGREEMENT_SCALE if encoded else 1
    live_planes = 0
    if conflicts is not None:
        conflicts[:] = [0] * len(trace)
    if metrics is not None:
        metrics.reset(len(trace))

    def accumulate(
        signal: int, negative: Sequence[int], positive: Sequence[int], swap: int, keep: int,
    ) -> None:
        nonlocal live_planes
        if not (swap or keep):
            return
        if counts[signal] is None:
            counts[signal] = ([], [])
        n_acc, p_acc = counts[signal]
        old_size = len(n_acc) + len(p_acc)
        _add_masked(n_acc, negative, keep, positive, swap)
        _add_masked(p_acc, positive, keep, negative, swap)
        if metrics is not None:
            new_size = len(n_acc) + len(p_acc)
            live_planes += new_size - old_size
            metrics.peak_count_planes = max(metrics.peak_count_planes, new_size)
            metrics.peak_frontier_planes = max(metrics.peak_frontier_planes, live_planes)

    for signal, target, mask in zip(program.outputs, targets, observed, strict=True):
        one = target & mask
        zero = mask ^ one
        accumulate(signal, (zero,) if zero else (), (one,) if one else (), 0, mask)

    for signal in range(len(trace) - 1, -1, -1):
        pending = counts[signal]
        if pending is None:
            continue
        counts[signal] = None
        negative, positive = pending
        if not (negative or positive):
            continue
        stamp = process_time() if metrics is not None else 0.0
        signs = _signs(negative, positive)
        if metrics is not None:
            metrics.aggregation_cpu_seconds += process_time() - stamp
            stamp = process_time()
        weight = _fitting_weight(negative, positive, *signs, mode)
        fitting_signs = (_union(weight.negative), _union(weight.positive)) if encoded else signs
        weights[signal] = weight
        preferences[signal] = fitting_signs
        if conflicts is not None or metrics is not None:
            conflict = _union(negative) & _union(positive)
            if conflicts is not None:
                conflicts[signal] = conflict
        if metrics is not None:
            metrics.normalization_cpu_seconds += process_time() - stamp
            live_planes -= len(negative) + len(positive)
            mass = _mass(negative, positive, full)
            magnitude = _absolute(negative, positive, *signs)
            metrics.peak_abs_credit = max(metrics.peak_abs_credit, _highest(magnitude, full))
            metrics.peak_path_mass = max(metrics.peak_path_mass, _highest(mass, full))
            metrics.conflicting_positions += conflict.bit_count()
            metrics.cancelling_positions += (conflict & ~(signs[0] | signs[1])).bit_count()
            metrics.rounded_to_zero += ((signs[0] | signs[1]) & ~(fitting_signs[0] | fitting_signs[1])).bit_count()
            if metrics.capture_paths:
                metrics.path_counts[signal] = PackedWeight(tuple(negative), tuple(positive))
        if signal < program.n_inputs or (local and not (signs[0] or signs[1])):
            continue
        if local:
            # Local agreement is used only for fitting. An unquantized ternary
            # direction, not the local ratio, travels to upstream consumers.
            zero, one = signs
            negative = (zero,) if zero else ()
            positive = (one,) if one else ()
        cell = program.cells[signal - program.n_inputs]
        if metrics is None:
            for source, swap, keep in _local_sensitivities(cell, trace, trace[signal], full, cache, first_source):
                if source >= first_source:
                    accumulate(source, negative, positive, swap, keep)
        else:
            stamp = process_time()
            sensitivities = tuple(_local_sensitivities(cell, trace, trace[signal], full, cache, first_source))
            metrics.sensitivity_cpu_seconds += process_time() - stamp
            stamp = process_time()
            for source, swap, keep in sensitivities:
                if source < first_source:
                    continue
                metrics.consumer_requests += bool(swap or keep)
                accumulate(source, negative, positive, swap, keep)
            metrics.aggregation_cpu_seconds += process_time() - stamp
    if metrics is not None:
        metrics.peak_output_weight_planes = sum(len(w.negative) + len(w.positive) for w in weights)
    return GradedCredit(tuple(preferences), tuple(weights), scale)


def _weighted_popcount(rows: int, planes: Sequence[int]) -> int:
    return sum((rows & plane).bit_count() << place for place, plane in enumerate(planes) if plane)


def weighted_pattern_profile(
    patterns: Sequence[int], weight: PackedWeight,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return the per-pattern disagreement costs for output one, then zero."""
    if not (weight.negative or weight.positive):
        empty = (0,) * len(patterns)
        return empty, empty
    return (tuple(_weighted_popcount(mask, weight.negative) for mask in patterns),
            tuple(_weighted_popcount(mask, weight.positive) for mask in patterns))


def weight_difference(current: int, alternate: int, weight: PackedWeight, full_mask: int) -> int:
    """Subtract alternate disagreement cost from current disagreement cost."""
    rising = alternate & (current ^ full_mask)
    falling = current & (alternate ^ full_mask)
    return (_weighted_popcount(rising, weight.positive) - _weighted_popcount(rising, weight.negative)
            + _weighted_popcount(falling, weight.negative) - _weighted_popcount(falling, weight.positive))


def weighted_entry_evidence(
    program: Program, trace: Sequence[int], weights: Sequence[PackedWeight],
    trainable: Sequence[int], batch_size: int, *, aggregation_cache: AggregationCache | None = None,
) -> tuple[tuple[int, ...], ...]:
    """Compute signed weighted pattern evidence without iterating over examples."""
    full = batch_mask(batch_size)
    _check_trace(program, trace, full)
    if len(weights) != len(trace):
        raise ValueError("weights must cover every signal")
    offsets = [_cell_offset(program, signal) for signal in trainable]
    if len(set(offsets)) != len(offsets):
        raise ValueError("trainable indices must be distinct")
    cache = {} if aggregation_cache is None else aggregation_cache
    evidence = []
    for signal, offset in zip(trainable, offsets, strict=True):
        cell = program.cells[offset]
        weight = weights[signal]
        if not (weight.negative or weight.positive):
            evidence.append((0,) * cell.parameter_bits)
            continue
        if isinstance(cell, DenseReceiver):
            frozen = _dense_state(cell, trace, full, cache)
            evidence.append(dense_evidence(cell, trace, frozen, full, weight=weight))
            continue
        sources = tuple(trace[source] for source in cell.sources)
        negative, positive = weighted_pattern_profile(_pattern_masks_variable(sources, full), weight)
        evidence.append(tuple(p - n for p, n in zip(positive, negative, strict=True)))
    return tuple(evidence)
