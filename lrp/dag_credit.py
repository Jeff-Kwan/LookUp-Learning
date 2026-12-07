"""Integer and packed Boolean reverse credit for feedforward LUT programs."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from .bitvectors import _require_int, _validate_signal, batch_mask
from .loss import _observed_bits
from .lut import _eval_lut, _pattern_masks, _validate_table
from .program import Program


ObservationMask = int | Sequence[int] | None


@dataclass
class CreditWork:
    """Count LUT evaluations, mask algebra, and signed evidence updates.

    Packed Boolean operations count algebra on masks outside LUT evaluation,
    excluding bit enumeration and validation. Integer credit operations count
    executed signed contributions and fitting additions.
    """

    packed_lut_evaluations: int = 0
    packed_boolean_operations: int = 0
    integer_credit_operations: int = 0
    cancelled_requests: int = 0
    popcounts: int = 0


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
    work: CreditWork | None,
) -> Iterator[tuple[int, int, int]]:
    """Yield each distinct source and its negative and positive masks."""
    for source in dict.fromkeys(sources):
        a, b, c = (trace[slot] if slot != source else 0 for slot in sources)
        zero = _eval_lut(table, a, b, c, full_mask)
        a, b, c = (trace[slot] if slot != source else full_mask for slot in sources)
        one = _eval_lut(table, a, b, c, full_mask)
        changed = zero ^ one
        if work is not None:
            work.packed_lut_evaluations += 2
            work.packed_boolean_operations += 3
        yield source, changed & zero, changed & one


def _positions(mask: int) -> Iterator[int]:
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def signed_credit(
    program: Program,
    trace: Sequence[int],
    targets: Sequence[int],
    batch_size: int,
    observation_mask: ObservationMask = None,
    *,
    work: CreditWork | None = None,
) -> tuple[tuple[int, ...], ...]:
    """Accumulate integer signed credit for every trace signal and example.

    Each supervised output occurrence contributes independently. At a
    reconvergence this uses frozen local sensitivities for each path.
    """
    full_mask, desired, observed = _supervision(program, targets, batch_size, observation_mask)
    _check_trace(program, trace, full_mask)
    credit = [[0] * batch_size for _ in trace]
    supervised = 0
    additions = 0
    for signal, target, mask in zip(program.outputs, desired, observed, strict=True):
        ones = target & mask
        zeros = mask ^ ones
        supervised |= mask
        rows = credit[signal]
        for row in _positions(ones):
            rows[row] += 1
            additions += 1
        for row in _positions(zeros):
            rows[row] -= 1
            additions += 1
    if work is not None:
        work.packed_boolean_operations += 3 * len(desired)

    for index in range(len(program.cells) - 1, -1, -1):
        downstream = credit[index + program.n_inputs]
        if not any(downstream):
            continue
        cell = program.cells[index]
        sensitivities = _sensitivities(cell.table, cell.sources, trace, full_mask, work)
        for signal, negative, positive in sensitivities:
            upstream = credit[signal]
            for row in _positions(positive & supervised):
                if downstream[row]:
                    upstream[row] += downstream[row]
                    additions += 1
            for row in _positions(negative & supervised):
                if downstream[row]:
                    upstream[row] -= downstream[row]
                    additions += 1
            if work is not None:
                work.packed_boolean_operations += 2
    if work is not None:
        work.integer_credit_operations += additions
    return tuple(tuple(rows) for rows in credit)


def _consensus(zero: int, one: int, work: CreditWork | None) -> tuple[int, int]:
    both = zero & one
    if work is not None:
        work.packed_boolean_operations += 3
        if both:
            work.cancelled_requests += both.bit_count()
            work.popcounts += 1
    return zero ^ both, one ^ both


def consensus_credit(
    program: Program,
    trace: Sequence[int],
    targets: Sequence[int],
    batch_size: int,
    observation_mask: ObservationMask = None,
    *,
    work: CreditWork | None = None,
) -> tuple[tuple[int, int], ...]:
    """Return disjoint zero and one request masks for every trace signal."""
    full_mask, desired, observed = _supervision(program, targets, batch_size, observation_mask)
    _check_trace(program, trace, full_mask)
    requests = [(0, 0)] * len(trace)
    for signal, target, mask in zip(program.outputs, desired, observed, strict=True):
        zero, one = requests[signal]
        wants_one = target & mask
        requests[signal] = zero | (mask ^ wants_one), one | wants_one
    if work is not None:
        work.packed_boolean_operations += 4 * len(desired)

    for index in range(len(program.cells) - 1, -1, -1):
        signal_index = index + program.n_inputs
        zero, one = _consensus(*requests[signal_index], work)
        requests[signal_index] = zero, one
        if not (zero or one):
            continue
        cell = program.cells[index]
        sensitivities = _sensitivities(cell.table, cell.sources, trace, full_mask, work)
        for signal, negative, positive in sensitivities:
            incoming_zero = (positive & zero) | (negative & one)
            incoming_one = (positive & one) | (negative & zero)
            old_zero, old_one = requests[signal]
            requests[signal] = old_zero | incoming_zero, old_one | incoming_one
            if work is not None:
                work.packed_boolean_operations += 8
    for index in range(program.n_inputs):
        requests[index] = _consensus(*requests[index], work)
    return tuple(requests)


def fit_signed_lut(
    a: int,
    b: int,
    c: int,
    credit: Sequence[int],
    existing_table: int,
    batch_size: int,
    *,
    work: CreditWork | None = None,
) -> tuple[int, tuple[int, ...]]:
    """Return the surrogate-optimal LUT and the eight signed evidence totals."""
    full_mask = batch_mask(batch_size)
    _validate_table(existing_table)
    for signal in (a, b, c):
        _validate_signal(signal, full_mask, "LUT input")
    if len(credit) != batch_size:
        raise ValueError("credit must contain one signed integer per example")
    for value in credit:
        _require_int(value, "credit value")

    fitted = existing_table
    evidence = []
    for pattern, rows in enumerate(_pattern_masks(a, b, c, full_mask)):
        total = sum(credit[row] for row in _positions(rows))
        evidence.append(total)
        if total > 0:
            fitted |= 1 << pattern
        elif total < 0:
            fitted &= 0xFF ^ (1 << pattern)
    if work is not None:
        work.integer_credit_operations += batch_size
        work.packed_boolean_operations += 19
    return fitted, tuple(evidence)
