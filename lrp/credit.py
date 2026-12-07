"""Packed consensus credit for feedforward Boolean programs."""

from collections.abc import Iterator, Sequence

from .bitvectors import _validate_signal, batch_mask
from .loss import _observed_bits
from .lut import _eval_lut
from .program import Program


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
    sources: tuple[int, int, int],
    trace: Sequence[int],
    full_mask: int,
) -> Iterator[tuple[int, int, int]]:
    """Yield each distinct source and its negative and positive masks."""
    for source in dict.fromkeys(sources):
        a, b, c = (trace[slot] if slot != source else 0 for slot in sources)
        zero = _eval_lut(table, a, b, c, full_mask)
        a, b, c = (trace[slot] if slot != source else full_mask for slot in sources)
        one = _eval_lut(table, a, b, c, full_mask)
        changed = zero ^ one
        yield source, changed & zero, changed & one


def _positions(mask: int) -> Iterator[int]:
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def _consensus(zero: int, one: int) -> tuple[int, int]:
    both = zero & one
    return zero ^ both, one ^ both


def consensus_credit(
    program: Program,
    trace: Sequence[int],
    targets: Sequence[int],
    batch_size: int,
    observation_mask: ObservationMask = None,
) -> tuple[tuple[int, int], ...]:
    """Return disjoint zero and one request masks for every trace signal."""
    full_mask, desired, observed = _supervision(program, targets, batch_size, observation_mask)
    _check_trace(program, trace, full_mask)
    requests = [(0, 0)] * len(trace)
    for signal, target, mask in zip(program.outputs, desired, observed, strict=True):
        zero, one = requests[signal]
        wants_one = target & mask
        requests[signal] = zero | (mask ^ wants_one), one | wants_one

    for index in range(len(program.cells) - 1, -1, -1):
        signal_index = index + program.n_inputs
        zero, one = _consensus(*requests[signal_index])
        requests[signal_index] = zero, one
        if not (zero or one):
            continue
        cell = program.cells[index]
        sensitivities = _sensitivities(cell.table, cell.sources, trace, full_mask)
        for signal, negative, positive in sensitivities:
            incoming_zero = (positive & zero) | (negative & one)
            incoming_one = (positive & one) | (negative & zero)
            old_zero, old_one = requests[signal]
            requests[signal] = old_zero | incoming_zero, old_one | incoming_one
    for index in range(program.n_inputs):
        requests[index] = _consensus(*requests[index])
    return tuple(requests)
