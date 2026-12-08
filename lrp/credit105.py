"""Packed graded supervision with full-path or bounded consumer normalization."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from time import process_time

from .bitvectors import _validate_signal, batch_mask
from .credit import _check_trace, _local_sensitivities
from .graded_credit import (
    AGREEMENT_SCALE, GradedCredit, PackedWeight, _absolute, _add_masked, _at_least,
    _highest, _signs, _subtract_masked, _trim, _union,
)
from .program import AggregationCache, Program

MODES = ("full", "bounded")
_EMPTY = PackedWeight()
_MAGNITUDE_PLANES = AGREEMENT_SCALE.bit_length()


@dataclass(frozen=True)
class CreditPlanes:
    """Diagnostic copy of a signal's unsigned numerator terms and denominator."""

    numerator: PackedWeight
    mass: tuple[int, ...]
    supported_rows: int


@dataclass
class PropagationMetrics:
    """Optional packed-width, dilution, and CPU accounting.

    A magnitude may occupy five planes per sign in the returned representation.
    Numerator and mass statistics describe the pre-division accumulators. The
    frontier excludes finalized weights and diagnostic copies.
    """

    capture_planes: bool = False
    sensitivity_cpu_seconds: float = 0.0
    accumulation_cpu_seconds: float = 0.0
    normalization_cpu_seconds: float = 0.0
    peak_numerator_planes: int = 0
    peak_mass_planes: int = 0
    peak_transmitted_magnitude_planes: int = 0
    peak_numerator_magnitude: int = 0
    peak_mass: int = 0
    peak_frontier_planes: int = 0
    returned_weight_planes: int = 0
    sensitive_consumer_positions: int = 0
    informative_consumer_positions: int = 0
    cancelled_consumer_positions: int = 0
    unsupported_consumer_positions: int = 0
    supported_zero_consumer_positions: int = 0
    conflicting_merge_positions: int = 0
    cancelling_merge_positions: int = 0
    rounded_to_zero_positions: int = 0
    planes: dict[int, CreditPlanes] = field(default_factory=dict)

    def reset(self) -> None:
        self.__init__(capture_planes=self.capture_planes)


def _validate_direct(weight: PackedWeight, observed: int) -> None:
    # Validate the sign representation and the per-row fixed-point bound at the
    # boundary. The additions below can then operate on exact unbounded planes.
    signs = []
    for planes in (weight.negative, weight.positive):
        lower = upper = 0
        for place, plane in enumerate(planes):
            _validate_signal(plane, observed, "direct weight plane")
            if plane & ~observed:
                raise ValueError("direct weight lies outside its supervision mask")
            if place < _MAGNITUDE_PLANES - 1:
                lower |= plane
            else:
                upper |= plane
                if plane and place >= _MAGNITUDE_PLANES:
                    raise ValueError("direct weight exceeds the fixed-point range")
        if lower & upper:
            raise ValueError("direct weight exceeds the fixed-point range")
        signs.append(lower | upper)
    if signs[0] & signs[1]:
        raise ValueError("direct weight signs must be disjoint")


def _add_unit(planes: list[int], rows: int) -> None:
    """Add a one-bit value with masked carries into an unsigned accumulator."""
    place = 0
    while rows and place < len(planes):
        rows, planes[place] = rows & planes[place], rows ^ planes[place]
        place += 1
    if rows:
        planes.append(rows)


def _round_divide(magnitude: Sequence[int], mass: Sequence[int], rows: int) -> tuple[int, ...]:
    """Round a bounded-magnitude quotient to nearest, ties away from zero."""
    if not magnitude:
        return ()
    if len(mass) == 1:
        return tuple(magnitude)  # Every selected row has unit mass.
    # floor((2 * |A| + K) / (2 * K)), with at most five quotient planes.
    remainder = [0, *magnitude]
    _add_masked(remainder, mass, rows)
    quotient = [0] * _MAGNITUDE_PLANES
    for place in range(len(quotient) - 1, -1, -1):
        divisor = (0,) * (place + 1) + tuple(mass)
        reached = _at_least(remainder, divisor, rows)
        if reached:
            quotient[place] = reached
            remainder = _subtract_masked(remainder, divisor, reached)
    return _trim(quotient)


def _fit(negative: Sequence[int], positive: Sequence[int], mass: Sequence[int]):
    zero, one = _signs(negative, positive)
    if not (zero or one):
        return _EMPTY, (0, 0), 0, ()
    magnitude = _absolute(negative, positive, zero, one)
    fitted = _round_divide(magnitude, mass, zero | one)
    active = _union(fitted)
    if not active:
        return _EMPTY, (0, 0), zero | one, magnitude
    if not zero:
        return PackedWeight((), fitted), (0, active), zero | one, magnitude
    if not one:
        return PackedWeight(fitted, ()), (active, 0), zero | one, magnitude
    return (
        PackedWeight(_trim([plane & zero for plane in fitted]), _trim([plane & one for plane in fitted])),
        (zero & active, one & active), zero | one, magnitude,
    )


def propagate_graded(
    program: Program,
    trace: Sequence[int],
    direct_weights: Sequence[PackedWeight],
    direct_mass_masks: Sequence[int],
    batch_size: int,
    *,
    mode: str = "full",
    aggregation_cache: AggregationCache | None = None,
    propagate_inputs: bool = True,
    metrics: PropagationMetrics | None = None,
) -> GradedCredit:
    """Propagate encoded direct weights and independently specified unit mass.

    Full propagation retains exact signed encoded numerators and path masses.
    Bounded propagation transmits each fitted weight and gives every sensitive
    immediate edge one unit in the denominator, even if it transmits zero.
    """

    if mode not in MODES:
        raise ValueError(f"unknown graded propagation mode {mode!r}")
    full_mask = batch_mask(batch_size)
    _check_trace(program, trace, full_mask)
    if len(direct_weights) != len(program.outputs) or len(direct_mass_masks) != len(program.outputs):
        raise ValueError("direct weights and supervision masks must match program outputs")
    cache = {} if aggregation_cache is None else aggregation_cache
    first_source = 0 if propagate_inputs else program.n_inputs
    bounded = mode == "bounded"
    pending: list[tuple[list[int], list[int], list[int]] | None] = [None] * len(trace)
    weights = [_EMPTY] * len(trace)
    preferences = [(0, 0)] * len(trace)
    live_planes = 0
    supported_rows: list[int] = []
    if metrics is not None:
        metrics.reset()
        supported_rows = [0] * len(trace)

    def receive(source, negative, positive, mass, swap, keep, sensitive):
        nonlocal live_planes
        previous = pending[source]
        if previous is None:
            previous = ([], [], [])
            pending[source] = previous
        n_acc, p_acc, m_acc = previous
        old_planes = len(n_acc) + len(p_acc) + len(m_acc) if metrics is not None else 0
        if negative or positive:
            _add_masked(n_acc, negative, keep, positive, swap)
            _add_masked(p_acc, positive, keep, negative, swap)
        if len(mass) == 1:
            _add_unit(m_acc, mass[0] & sensitive)
        else:
            _add_masked(m_acc, mass, sensitive)
        if metrics is not None:
            live_planes += len(n_acc) + len(p_acc) + len(m_acc) - old_planes
            metrics.peak_frontier_planes = max(metrics.peak_frontier_planes, live_planes)

    for output, weight, observed in zip(program.outputs, direct_weights, direct_mass_masks, strict=True):
        _validate_signal(observed, full_mask, "direct supervision mask")
        _validate_direct(weight, observed)
        if observed:
            receive(output, weight.negative, weight.positive, (observed,), 0, observed, observed)
            if metrics is not None:
                supported_rows[output] |= observed

    for signal in range(len(trace) - 1, -1, -1):
        counts = pending[signal]
        if counts is None:
            if not bounded:
                continue
            negative = positive = mass = ()
            raw_nonzero = 0
        else:
            pending[signal] = None
            negative, positive, mass = counts
            stamp = process_time() if metrics is not None else 0.0
            weight, signs, raw_nonzero, magnitude = _fit(negative, positive, mass)
            weights[signal], preferences[signal] = weight, signs
            if metrics is not None:
                metrics.normalization_cpu_seconds += process_time() - stamp
                live_planes -= len(negative) + len(positive) + len(mass)
                metrics.peak_numerator_planes = max(metrics.peak_numerator_planes, len(negative), len(positive))
                metrics.peak_mass_planes = max(metrics.peak_mass_planes, len(mass))
                metrics.peak_numerator_magnitude = max(metrics.peak_numerator_magnitude, _highest(magnitude, full_mask))
                metrics.peak_mass = max(metrics.peak_mass, _highest(mass, full_mask))
                opposing = _union(negative) & _union(positive)
                metrics.conflicting_merge_positions += opposing.bit_count()
                metrics.cancelling_merge_positions += (opposing & ~raw_nonzero).bit_count()
                metrics.rounded_to_zero_positions += (raw_nonzero & ~(signs[0] | signs[1])).bit_count()
                if metrics.capture_planes:
                    metrics.planes[signal] = CreditPlanes(
                        PackedWeight(tuple(negative), tuple(positive)), tuple(mass), supported_rows[signal],
                    )
        if signal < program.n_inputs:
            continue
        if bounded:
            negative, positive = weights[signal].negative, weights[signal].positive
            mass = (full_mask,)
        if metrics is not None:
            metrics.peak_transmitted_magnitude_planes = max(
                metrics.peak_transmitted_magnitude_planes, len(negative), len(positive),
            )
            stamp = process_time()
        cell = program.cells[signal - program.n_inputs]
        sensitivities = _local_sensitivities(cell, trace, trace[signal], full_mask, cache, first_source)
        if metrics is not None:
            sensitivities = tuple(sensitivities)
            metrics.sensitivity_cpu_seconds += process_time() - stamp
            stamp = process_time()
            support = supported_rows[signal]
            transmitted = (preferences[signal][0] | preferences[signal][1]) if bounded else raw_nonzero
            cancelled = (_union(counts[0]) & _union(counts[1]) & ~raw_nonzero) if counts else 0
        for source, swap, keep in sensitivities:
            sensitive = swap | keep
            if source < first_source or not sensitive:
                continue
            receive(source, negative, positive, mass, swap, keep, sensitive)
            if metrics is not None:
                active = sensitive & transmitted
                cancelling = sensitive & cancelled
                supported = sensitive & support
                supported_rows[source] |= supported
                metrics.sensitive_consumer_positions += sensitive.bit_count()
                metrics.informative_consumer_positions += active.bit_count()
                metrics.cancelled_consumer_positions += cancelling.bit_count()
                metrics.unsupported_consumer_positions += (sensitive & ~support).bit_count()
                metrics.supported_zero_consumer_positions += (supported & ~(active | cancelling)).bit_count()
        if metrics is not None:
            metrics.accumulation_cpu_seconds += process_time() - stamp
    if metrics is not None:
        metrics.returned_weight_planes = sum(len(w.negative) + len(w.positive) for w in weights)
    return GradedCredit(tuple(preferences), tuple(weights), AGREEMENT_SCALE)
