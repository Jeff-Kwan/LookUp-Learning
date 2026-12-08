"""Packed consensus, majority and 2:1 supermajority credit."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from itertools import zip_longest
from time import process_time

from .aggregation import count_bit_pivots, count_planes, pivotal_mask, threshold_boundary
from .bitvectors import _validate_signal, batch_mask
from .dense import DenseReceiver, dense_sensitivities
from .loss import _observed_bits
from .lut import _eval_lut, _eval_lut_variable
from .program import AggregationCache, Cell, CountBit, Node, Program, Threshold, Xor, _dense_state, _population_planes


ObservationMask = int | Sequence[int] | None
Request = tuple[int, int]


@dataclass
class CreditMetrics:
    """Optional measurements for one frozen backward pass.

    Incoming and tie counts include repeated messages from distinct consumers.
    A tie has at least one request on each side. Recovered counts measure
    conflicting rows retained by the selected merge. Aggregation CPU measures local
    reductions, excluding outgoing request collection and diagnostic counting.
    """

    incoming_zero: list[int] = field(default_factory=list)
    incoming_one: list[int] = field(default_factory=list)
    ties: list[int] = field(default_factory=list)
    recovered: list[int] = field(default_factory=list)
    abstained_conflicts: list[int] = field(default_factory=list)
    consumer_requests: int = 0
    direct_requests: int = 0
    multiplicity_signals: int = 0
    peak_count_planes: int = 0
    aggregation_cpu_seconds: float = 0.0

    def reset(self, n_signals: int) -> None:
        self.incoming_zero = [0] * n_signals
        self.incoming_one = [0] * n_signals
        self.ties = [0] * n_signals
        self.recovered = [0] * n_signals
        self.abstained_conflicts = [0] * n_signals
        self.consumer_requests = self.direct_requests = self.multiplicity_signals = 0
        self.peak_count_planes = 0
        self.aggregation_cpu_seconds = 0.0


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


def _count_winners(pending: Sequence[Request], conflict: int) -> tuple[int, int, int]:
    """Compare unsigned packed counts, with the higher differing plane winning."""
    zero_planes = count_planes(zero & conflict for zero, _ in pending)
    one_planes = count_planes(one & conflict for _, one in pending)
    zero_wins = one_wins = 0
    for zero, one in zip_longest(zero_planes, one_planes, fillvalue=0):
        different = zero ^ one
        zero_wins = (zero_wins & ~different) | (zero & different)
        one_wins = (one_wins & ~different) | (one & different)
    return zero_wins, one_wins, len(zero_planes) + len(one_planes)


def _at_least(left: Sequence[int], right: Sequence[int], eligible: int) -> int:
    """Compare packed unsigned counts, awarding exact equality to the left side."""
    reached = eligible
    for a, b in zip_longest(left, right, fillvalue=0):
        different = a ^ b
        reached = (reached & ~different) | (a & different)
    return reached


def majority_masks(messages: Sequence[Request]) -> Request:
    """Return disjoint majority preferences for packed (want-zero, want-one) messages."""
    zero_union = one_union = 0
    for zero, one in messages:
        zero_union |= zero
        one_union |= one
    conflict = zero_union & one_union
    if not conflict:
        return zero_union, one_union
    zero_wins, one_wins, _ = _count_winners(messages, conflict)
    return (zero_union ^ conflict) | zero_wins, (one_union ^ conflict) | one_wins


def _remember(
    pending: list[list[Request] | None], signal: int, previous: Request, incoming: Request,
) -> None:
    if pending[signal] is not None:
        pending[signal].append(incoming)
    elif previous[0] or previous[1]:
        # The old union is still the exact first message at this point.
        pending[signal] = [previous, incoming]


def _resolve(
    signal: int, zero: int, one: int, pending: list[list[Request] | None],
    merge: str, metrics: CreditMetrics | None,
) -> Request:
    stamp = process_time() if metrics is not None else 0.0
    conflict = zero & one
    messages = pending[signal]
    zero_wins = one_wins = planes = 0
    if conflict:
        buffered = messages or ((zero, one),)
        if merge == "majority":
            zero_wins, one_wins, planes = _count_winners(buffered, conflict)
        elif merge == "supermajority":
            zero_planes = count_planes(mask & conflict for mask, _ in buffered)
            one_planes = count_planes(mask & conflict for _, mask in buffered)
            # Shift the opposing count by one plane to compare against twice its value.
            zero_wins = _at_least(zero_planes, (0, *one_planes), conflict)
            one_wins = _at_least(one_planes, (0, *zero_planes), conflict)
            planes = len(zero_planes) + len(one_planes)
    wishes = (zero ^ conflict) | zero_wins, (one ^ conflict) | one_wins
    pending[signal] = None  # Every later outgoing message is for an earlier signal.
    if metrics is not None:
        metrics.aggregation_cpu_seconds += process_time() - stamp
        buffered = messages or ((zero, one),)
        metrics.incoming_zero[signal] = sum(mask.bit_count() for mask, _ in buffered)
        metrics.incoming_one[signal] = sum(mask.bit_count() for _, mask in buffered)
        if conflict:
            retained = (zero_wins | one_wins).bit_count()
            metrics.recovered[signal] = retained
            metrics.abstained_conflicts[signal] = conflict.bit_count() - retained
            if planes:
                metrics.multiplicity_signals += 1
                metrics.peak_count_planes = max(metrics.peak_count_planes, planes)
            if merge == "supermajority":
                # A close unequal count is an abstention, rather than a tie.
                different = 0
                for a, b in zip_longest(zero_planes, one_planes, fillvalue=0):
                    different |= a ^ b
            elif merge == "consensus":
                signed_zero, signed_one, _ = _count_winners(buffered, conflict)
                different = signed_zero | signed_one
            else:
                different = zero_wins | one_wins
            metrics.ties[signal] = (conflict & ~different).bit_count()
    return wishes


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


def _local_sensitivities(
    cell: Node, trace: Sequence[int], output: int,
    full_mask: int, cache: AggregationCache, first_source: int = 0,
) -> Iterator[tuple[int, int, int]]:
    """Yield the signed local effect of each distinct source on one cell."""
    if first_source and not any(source >= first_source for source in cell.sources):
        return iter(())
    if isinstance(cell, Threshold):
        planes = _population_planes(cell.sources, trace, cache)
        boundary = threshold_boundary(planes, cell.threshold, full_mask)
        return ((signal, 0, pivotal_mask(trace[signal], boundary)) for signal in cell.sources)
    if isinstance(cell, CountBit):
        return _count_bit_sensitivities(cell, trace, output, full_mask, cache)
    if isinstance(cell, Xor):
        return _xor_sensitivities(cell, trace, output, full_mask)
    if isinstance(cell, DenseReceiver):
        return dense_sensitivities(cell, trace, _dense_state(cell, trace, full_mask, cache), full_mask)
    return _sensitivities(cell.table, cell.sources, trace, output, full_mask)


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
    merge: str = "consensus",
    metrics: CreditMetrics | None = None,
    propagate_inputs: bool = True,
) -> tuple[tuple[int, int], ...]:
    """Propagate one ternary preference per signal-example after each local merge.

    The optional conflict masks show all rows with opposing requests before
    the merge, including positions retained by majority or supermajority.
    Supermajority requires a nonzero count at least twice its opposite.
    Set propagate_inputs to false when external-input wishes are unused.
    """
    if merge not in ("consensus", "majority", "supermajority"):
        raise ValueError("credit merge must be consensus, majority, or supermajority")
    full_mask, desired, observed = _supervision(program, targets, batch_size, observation_mask)
    _check_trace(program, trace, full_mask)
    cache = {} if aggregation_cache is None else aggregation_cache
    first_source = 0 if propagate_inputs else program.n_inputs
    requests = [(0, 0)] * len(trace)
    pending = [None] * len(trace) if merge != "consensus" or metrics is not None else None
    canceled = [0] * len(trace) if conflicts is not None else None
    if metrics is not None:
        metrics.reset(len(trace))
    for signal, target, mask in zip(program.outputs, desired, observed, strict=True):
        zero, one = requests[signal]
        wants_one = target & mask
        wants_zero = mask ^ wants_one
        if pending is not None and mask:
            _remember(pending, signal, (zero, one), (wants_zero, wants_one))
            if metrics is not None:
                metrics.direct_requests += 1
        requests[signal] = zero | wants_zero, one | wants_one

    for index in range(len(program.cells) - 1, -1, -1):
        signal_index = index + program.n_inputs
        zero, one = requests[signal_index]
        if canceled is not None:
            canceled[signal_index] = zero & one
        if pending is None:
            zero, one = _consensus(zero, one)
        else:
            zero, one = _resolve(signal_index, zero, one, pending, merge, metrics)
        requests[signal_index] = zero, one
        if not (zero or one):
            continue
        cell = program.cells[index]
        timed = fixed_cpu is not None and not isinstance(cell, Cell)
        started = process_time() if timed else 0.0
        sensitivities = _local_sensitivities(cell, trace, trace[signal_index], full_mask, cache, first_source)
        for signal, negative, positive in sensitivities:
            if signal < first_source:
                continue
            incoming_zero = (positive & zero) | (negative & one)
            incoming_one = (positive & one) | (negative & zero)
            old_zero, old_one = requests[signal]
            if pending is not None and (incoming_zero or incoming_one):
                _remember(pending, signal, (old_zero, old_one), (incoming_zero, incoming_one))
                if metrics is not None:
                    metrics.consumer_requests += 1
            requests[signal] = old_zero | incoming_zero, old_one | incoming_one
        if timed:
            fixed_cpu[0] += process_time() - started
    for index in range(program.n_inputs):
        zero, one = requests[index]
        if canceled is not None:
            canceled[index] = zero & one
        if pending is None:
            requests[index] = _consensus(zero, one)
        else:
            requests[index] = _resolve(index, zero, one, pending, merge, metrics)
    if conflicts is not None:
        conflicts[:] = canceled
    return tuple(requests)
