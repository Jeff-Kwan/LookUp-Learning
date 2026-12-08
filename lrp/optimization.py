"""Frozen-program evidence collection and integer pressure updates."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from time import process_time
from typing import TYPE_CHECKING

from .bitvectors import _require_int, _validate_signal, batch_mask
from .credit import _check_trace
from .dense import DenseReceiver, dense_evidence
from .lut import _eval_lut_variable, _pattern_masks_variable
from .program import AggregationCache, Program, _cell_offset, _dense_state, replace_parameters

if TYPE_CHECKING:
    from .graded_credit import PackedWeight


@dataclass(frozen=True)
class OptimizerState:
    """Executable program and per-LUT pressures in table-then-routing order."""

    program: Program
    pressures: tuple[tuple[int, ...], ...]

    def fingerprint(self) -> tuple[tuple[int, ...], tuple[tuple[int, ...], ...]]:
        """Give executable bits and pressures within the configured candidate banks."""
        cells = (self.program.cells[index - self.program.n_inputs] for index in self.program.trainable_signals)
        words = tuple(cell.table | (cell.selectors << cell.parameter_bits) for cell in cells)
        return words, self.pressures


@dataclass
class RoutingMetrics:
    """Per-port changed example counts and optional routing work measurements.

    Rows follow the supplied trainable LUT order. An output count is None
    when the alternate evaluation was skipped for lack of wishes.
    """

    evaluation_cpu_seconds: float = 0.0
    evidence_cpu_seconds: float = 0.0
    evaluated_alternatives: int = 0
    operand_differences: tuple[tuple[int, ...], ...] = ()
    output_differences: tuple[tuple[int | None, ...], ...] = ()


def _offsets(program: Program, trainable: Sequence[int]) -> tuple[int, ...]:
    offsets = tuple(_cell_offset(program, signal) for signal in trainable)
    if len(set(offsets)) != len(offsets):
        raise ValueError("trainable indices must be distinct")
    return offsets


def initialize_state(program: Program, trainable: Sequence[int]) -> OptimizerState:
    """Attach zero pressures in the supplied order of trainable LUT signals."""
    offsets = _offsets(program, trainable)
    return OptimizerState(program, tuple((0,) * program.cells[index].adjustable_bits for index in offsets))


def entry_evidence(
    program: Program,
    trace: Sequence[int],
    preferences: Sequence[tuple[int, int]],
    trainable: Sequence[int],
    batch_size: int,
    *,
    aggregation_cache: AggregationCache | None = None,
) -> tuple[tuple[int, ...], ...]:
    """Compute signed wants-one minus wants-zero counts from one frozen trace."""
    mask = batch_mask(batch_size)
    _check_trace(program, trace, mask)
    if len(preferences) != len(trace):
        raise ValueError("preferences must contain a mask pair for every signal")
    offsets = _offsets(program, trainable)
    cache = {} if aggregation_cache is None else aggregation_cache
    result = []
    for signal, offset in zip(trainable, offsets, strict=True):
        zero, one = preferences[signal]
        _validate_signal(zero, mask, "zero preference")
        _validate_signal(one, mask, "one preference")
        if zero & one:
            raise ValueError("preference masks must be disjoint")
        cell = program.cells[offset]
        if not (zero or one):
            result.append((0,) * cell.parameter_bits)
            continue
        if isinstance(cell, DenseReceiver):
            frozen = _dense_state(cell, trace, mask, cache)
            result.append(dense_evidence(cell, trace, frozen, mask, preferences=(zero, one)))
            continue
        inputs = tuple(trace[index] for index in cell.sources)
        result.append(tuple(
            (pattern & one).bit_count() - (pattern & zero).bit_count()
            for pattern in _pattern_masks_variable(inputs, mask)
        ))
    return tuple(result)


def routing_evidence(
    program: Program,
    trace: Sequence[int],
    preferences: Sequence[tuple[int, int]] | None,
    trainable: Sequence[int],
    batch_size: int,
    *,
    profile: RoutingMetrics | None = None,
    weights: Sequence[PackedWeight] | None = None,
) -> tuple[tuple[int, ...], ...]:
    """Compare each selector's candidate outputs on a single frozen trace."""
    mask = batch_mask(batch_size)
    _check_trace(program, trace, mask)
    if weights is None:
        if preferences is None or len(preferences) != len(trace):
            raise ValueError("preferences must contain a mask pair for every signal")
    else:
        from .graded_credit import weight_difference

        if len(weights) != len(trace):
            raise ValueError("packed weights must match the forward trace")
    offsets = _offsets(program, trainable)
    result = []
    operand_differences = []
    output_differences = []
    evaluation_time = evidence_time = 0.0
    evaluated = 0

    for signal, offset in zip(trainable, offsets, strict=True):
        cell = program.cells[offset]
        if not cell.routing_ports:
            result.append(())
            if profile is not None:
                operand_differences.append(())
                output_differences.append(())
            continue

        started = process_time() if profile is not None else 0.0
        current = trace[signal]
        if weights is None:
            zero, one = preferences[signal]
            _validate_signal(zero, mask, "zero preference")
            _validate_signal(one, mask, "one preference")
            if zero & one:
                raise ValueError("preference masks must be disjoint")
            informed = zero or one
            current_cost = (current & zero).bit_count() + ((current ^ mask) & one).bit_count()
        else:
            weight = weights[signal]
            informed = weight.negative or weight.positive
        inputs = tuple(trace[index] for index in cell.sources)
        votes = []
        operand_counts = []
        output_counts = []
        if profile is not None:
            evidence_time += process_time() - started

        for port in cell.routing_ports:
            selected = (cell.selectors >> port) & 1
            pair = cell.candidate_pairs[port]
            alternative = trace[pair[1 - selected]]
            same_operand = alternative == inputs[port]
            if profile is not None:
                operand_counts.append((alternative ^ inputs[port]).bit_count())
            if same_operand or not informed:
                votes.append(0)
                if profile is not None:
                    output_counts.append(0 if same_operand else None)
                continue
            if profile is not None:
                started = process_time()
            other_inputs = inputs[:port] + (alternative,) + inputs[port + 1:]
            other_output = _eval_lut_variable(cell.table, other_inputs, mask)
            if profile is not None:
                end = process_time()
                evaluation_time += end - started
                started = end
                evaluated += 1
            if weights is None:
                other_cost = (other_output & zero).bit_count() + ((other_output ^ mask) & one).bit_count()
                improvement = current_cost - other_cost
            else:
                improvement = weight_difference(current, other_output, weight, mask)
            votes.append(-improvement if selected else improvement)
            if profile is not None:
                output_counts.append((current ^ other_output).bit_count())
                evidence_time += process_time() - started

        result.append(tuple(votes))
        if profile is not None:
            operand_differences.append(tuple(operand_counts))
            output_differences.append(tuple(output_counts))

    if profile is not None:
        profile.evaluation_cpu_seconds = evaluation_time
        profile.evidence_cpu_seconds = evidence_time
        profile.evaluated_alternatives = evaluated
        profile.operand_differences = tuple(operand_differences)
        profile.output_differences = tuple(output_differences)
    return tuple(result)


def _advance(
    word: int, evidence: Sequence[int], pressures: Sequence[int], threshold: int,
) -> tuple[int, tuple[int, ...]]:
    """Apply the same clamped inertia independently to packed executable parameters."""
    flip = 0
    next_pressures = []
    for entry, (value, pressure) in enumerate(zip(evidence, pressures, strict=True)):
        _require_int(value, "evidence value")
        _require_int(pressure, "pressure value")
        if pressure < 0:
            raise ValueError("pressure values must be nonnegative")
        bit = 1 << entry
        opposition = -value if word & bit else value
        updated = max(0, pressure + opposition)
        if updated >= threshold:
            flip |= bit
            updated = 0
        next_pressures.append(updated)
    return word ^ flip, tuple(next_pressures)


def propose_update(
    state: OptimizerState,
    trainable: Sequence[int],
    evidence: Sequence[Sequence[int]],
    threshold: int,
    *,
    routing_votes: Sequence[Sequence[int]] | None = None,
) -> OptimizerState:
    """Propose all executable table and route flips from the complete frozen state."""
    _require_int(threshold, "threshold")
    if threshold < 1:
        raise ValueError("threshold must be positive")
    program = state.program
    offsets = _offsets(program, trainable)
    if len(evidence) != len(offsets) or len(state.pressures) != len(offsets):
        raise ValueError("evidence and pressures must match the trainable LUTs")
    if routing_votes is None:
        routing_votes = ((),) * len(offsets)
    if len(routing_votes) != len(offsets):
        raise ValueError("routing evidence must match the trainable LUTs")

    replacement_tables = {}
    replacement_masks = {}
    pressures = []
    for index, offset, votes, route_votes, old_pressures in zip(
        trainable, offsets, evidence, routing_votes, state.pressures, strict=True
    ):
        cell = program.cells[offset]
        count = cell.parameter_bits
        ports = cell.routing_ports
        if len(votes) != count:
            raise ValueError(f"each {count}-entry LUT needs {count} evidence values")
        if len(route_votes) != len(ports):
            raise ValueError(f"LUT {index} needs {len(ports)} routing evidence values")
        if len(old_pressures) != count + len(ports):
            raise ValueError(f"LUT {index} pressures must match its table and trainable routing entries")

        # Put selected routing bits above the table, in the same order as their
        # pressures. The inertia loop then treats the two parameter kinds alike.
        word = cell.table
        combined = votes
        if ports:
            word |= sum(
                ((cell.selectors >> port) & 1) << (count + position)
                for position, port in enumerate(ports)
            )
            combined = (*votes, *route_votes)
        updated_word, next_pressures = _advance(word, combined, old_pressures, threshold)
        flip = word ^ updated_word

        if flip:
            table_flip = flip & ((1 << count) - 1)
            route_flip = flip >> count
            if table_flip:
                replacement_tables[index] = cell.table ^ table_flip
            if route_flip:
                changed_ports = sum(1 << port for pos, port in enumerate(ports) if route_flip & (1 << pos))
                replacement_masks[index] = cell.selectors ^ changed_ports
        pressures.append(next_pressures)

    next_pressures = tuple(pressures)
    if not replacement_tables and not replacement_masks and next_pressures == state.pressures:
        return state
    candidate = replace_parameters(program, replacement_tables, replacement_masks)
    return OptimizerState(candidate, next_pressures)
