"""Packed consensus credit for feedforward Boolean programs."""

from collections.abc import Iterator, Sequence
from time import process_time

from .aggregation import count_bit_pivots, pivotal_mask, threshold_boundary
from .bitvectors import _validate_signal, batch_mask
from .loss import _observed_bits
from .lut import _eval_lut, _eval_lut_variable
from .program import AggregationCache, Cell, CountBit, Program, Threshold, Xor, _population_planes


ObservationMask = int | Sequence[int] | None


def _supervision(
    program: Program,
    targets: Sequence[int],
    batch_size: int,
    observation_mask: ObservationMask,
) -> tuple[int, tuple[int, ...], tuple[int, ...]]:
    full_mask = batch_mask(batch_size)
    desired = tuple(targets)
    if len(desired) != len(program.outputs):
        raise ValueError("targets must contain one packed signal per output")
    for target in desired:
        _validate_signal(target, full_mask, "target")
    if observation_mask is None or isinstance(observation_mask, int):
        observed = (_observed_bits(observation_mask, full_mask),) * len(desired)
    else:
        masks = tuple(observation_mask)
        if len(masks) != len(desired):
            raise ValueError("observation masks must contain one mask per output")
        for mask in masks:
            _validate_signal(mask, full_mask, "observation mask")
        observed = masks
    return full_mask, desired, observed


def _check_trace(program: Program, trace: Sequence[int], full_mask: int) -> None:
    if len(trace) != program.n_inputs + len(program.cells):
        raise ValueError("trace must contain all external and cell signals")
    for value in trace:
        _validate_signal(value, full_mask, "trace signal")


def _sensitivities(
    table: int,
    sources: tuple[int, ...],
    trace: Sequence[int],
    output: int,
    full_mask: int,
) -> Iterator[tuple[int, int, int]]:
    """Yield each distinct source and its negative and positive masks."""
    if not table or table.bit_count() == 1 << len(sources):
        return
    for source in dict.fromkeys(sources):
        # Compare with the opposite input value on each example. Every slot
        # that names the same signal changes together.
        opposite = tuple(
            trace[slot] ^ full_mask if slot == source else trace[slot] for slot in sources
        )
        if len(sources) == 3:
            other_output = _eval_lut(table, *opposite, full_mask)
        else:
            other_output = _eval_lut_variable(table, opposite, full_mask)
        changed = output ^ other_output
        negative = changed & (trace[source] ^ output)
        yield source, negative, changed ^ negative


def _positions(mask: int) -> Iterator[int]:
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def _consensus(zero: int, one: int) -> tuple[int, int]:
    both = zero & one
    return zero ^ both, one ^ both


def _count_bit_sensitivities(
    cell: CountBit, trace: Sequence[int], output: int, full_mask: int, cache: AggregationCache,
) -> Iterator[tuple[int, int, int]]:
    planes = _population_planes(cell.sources, trace, cache)
    boundary = count_bit_pivots(planes, cell.bit, cell.encoding, full_mask)
    for source in cell.sources:
        vote = trace[source]
        changed = pivotal_mask(vote, boundary)
        negative = changed & (vote ^ output)
        yield source, negative, changed ^ negative


def _xor_sensitivities(
    cell: Xor, trace: Sequence[int], output: int, full_mask: int,
) -> Iterator[tuple[int, int, int]]:
    for source in cell.sources:
        # The parity of the other inputs determines whether the influence is positive.
        negative = output ^ trace[source]
        yield source, negative, full_mask ^ negative


def consensus_credit(
    program: Program,
    trace: Sequence[int],
    targets: Sequence[int],
    batch_size: int,
    observation_mask: ObservationMask = None,
    *,
    aggregation_cache: AggregationCache | None = None,
    conflicts: list[int] | None = None,
    fixed_cpu: list[float] | None = None,
) -> tuple[tuple[int, int], ...]:
    """Return disjoint requests and optionally record canceled wishes at each signal."""
    full_mask, desired, observed = _supervision(program, targets, batch_size, observation_mask)
    _check_trace(program, trace, full_mask)
    cache = {} if aggregation_cache is None else aggregation_cache
    requests = [(0, 0)] * len(trace)
    canceled = [0] * len(trace) if conflicts is not None else None
    for signal, target, mask in zip(program.outputs, desired, observed, strict=True):
        zero, one = requests[signal]
        wants_one = target & mask
        requests[signal] = zero | (mask ^ wants_one), one | wants_one

    for index in range(len(program.cells) - 1, -1, -1):
        signal_index = index + program.n_inputs
        zero, one = requests[signal_index]
        if canceled is not None:
            canceled[signal_index] = zero & one
        zero, one = _consensus(zero, one)
        requests[signal_index] = zero, one
        if not (zero or one):
            continue
        cell = program.cells[index]
        timed = fixed_cpu is not None and not isinstance(cell, Cell)
        started = process_time() if timed else 0.0
        if isinstance(cell, Threshold):
            planes = _population_planes(cell.sources, trace, cache)
            boundary = threshold_boundary(planes, cell.threshold, full_mask)
            sensitivities = (
                (signal, 0, pivotal_mask(trace[signal], boundary)) for signal in cell.sources
            )
        elif isinstance(cell, CountBit):
            sensitivities = _count_bit_sensitivities(cell, trace, trace[signal_index], full_mask, cache)
        elif isinstance(cell, Xor):
            sensitivities = _xor_sensitivities(cell, trace, trace[signal_index], full_mask)
        else:
            sensitivities = _sensitivities(
                cell.table, cell.sources, trace, trace[signal_index], full_mask
            )
        for signal, negative, positive in sensitivities:
            incoming_zero = (positive & zero) | (negative & one)
            incoming_one = (positive & one) | (negative & zero)
            old_zero, old_one = requests[signal]
            requests[signal] = old_zero | incoming_zero, old_one | incoming_one
        if timed:
            fixed_cpu[0] += process_time() - started
    for index in range(program.n_inputs):
        zero, one = requests[index]
        if canceled is not None:
            canceled[index] = zero & one
        requests[index] = _consensus(zero, one)
    if conflicts is not None:
        conflicts[:] = canceled
    return tuple(requests)
