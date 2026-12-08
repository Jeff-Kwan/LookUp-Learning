"""Analytical table fitting and joint static-operand updates on a frozen batch."""

from collections.abc import Sequence
from dataclasses import dataclass
from time import process_time

from .bitvectors import _require_int, _validate_signal, batch_mask
from .credit import _check_trace
from .graded_credit import PackedWeight, unit_weight as _unit_weight, weighted_pattern_profile
from .lut import _pattern_masks_variable
from .optimization import OptimizerState, RoutingMetrics, _advance, _offsets, routing_evidence
from .program import Cell, Program, replace_parameters


@dataclass(frozen=True)
class RouteProfile:
    """Local disagreement and fitted table under one frozen operand selection."""

    selectors: int
    evidence: tuple[int, ...]
    table: int
    pressures: tuple[int, ...]
    existing_cost: int
    unconstrained_cost: int
    unconstrained_table: int
    disagreement: int
    edit_cost: int
    objective: int


@dataclass
class CoherentMetrics:
    """Optional measurements and evidence in the normal trainable order."""

    pattern_cpu_seconds: float = 0.0
    profile_cpu_seconds: float = 0.0
    optimizer_cpu_seconds: float = 0.0
    candidate_profiles: int = 0
    evaluated_alternatives: int = 0
    local_disagreement_reduction: int = 0
    table_votes: tuple[tuple[int, ...], ...] = ()
    routing_votes: tuple[tuple[int, ...], ...] = ()
    operand_differences: tuple[tuple[int, ...], ...] = ()
    output_differences: tuple[tuple[int | None, ...], ...] = ()


def unit_weight(wishes: tuple[int, int]) -> PackedWeight:
    """Represent packed wants-zero and wants-one as unit evidence."""
    return _unit_weight(*wishes)


def weighted_routing_evidence(
    program: Program, trace: Sequence[int], weights: Sequence[PackedWeight],
    trainable: Sequence[int], batch_size: int, *, profile: RoutingMetrics | None = None,
) -> tuple[tuple[int, ...], ...]:
    """Measure the old-table cost difference between each pair of selected operands."""
    return routing_evidence(program, trace, None, trainable, batch_size, profile=profile, weights=weights)


def _profile(
    table: int, selectors: int, operands: tuple[int, ...], weights: PackedWeight,
    pressures: Sequence[int], full: int, threshold: int, metrics: CoherentMetrics | None,
) -> tuple[RouteProfile, tuple[int, ...]]:
    if not (weights.negative or weights.positive):
        zeros = (0,) * len(pressures)
        return RouteProfile(selectors, zeros, table, tuple(pressures), 0, 0, table, 0, 0, 0), ()
    if metrics is not None:
        started = process_time()
    patterns = _pattern_masks_variable(operands, full)
    if metrics is not None:
        ending = process_time()
        metrics.pattern_cpu_seconds += ending - started
        metrics.candidate_profiles += 1
        started = ending
    negative, positive = weighted_pattern_profile(patterns, weights)
    evidence = tuple(one - zero for zero, one in zip(negative, positive, strict=True))
    if metrics is not None:
        ending = process_time()
        metrics.profile_cpu_seconds += ending - started
        started = ending
    fitted, next_pressures = _advance(table, evidence, pressures, threshold)
    if metrics is not None:
        ending = process_time()
        metrics.optimizer_cpu_seconds += ending - started
        started = ending

    # Cost with an all-zero table is all positive weight. Setting bit p
    # reduces that cost by its signed pattern evidence.
    baseline = sum(positive)
    existing_cost = disagreement = baseline
    unconstrained_table = table
    flipped = table ^ fitted
    edit_cost = 0
    for entry, (value, pressure) in enumerate(zip(evidence, pressures, strict=True)):
        bit = 1 << entry
        if table & bit:
            existing_cost -= value
        if fitted & bit:
            disagreement -= value
        if flipped & bit:
            edit_cost += threshold - pressure
        if value > 0:
            unconstrained_table |= bit
        elif value < 0:
            unconstrained_table &= ~bit
    unconstrained_cost = baseline - sum(max(0, value) for value in evidence)
    if metrics is not None:
        metrics.profile_cpu_seconds += process_time() - started
    return RouteProfile(
        selectors, evidence, fitted, next_pressures, existing_cost, unconstrained_cost,
        unconstrained_table, disagreement, edit_cost, disagreement + edit_cost,
    ), patterns


def _profiles(
    cell: Cell, trace: Sequence[int], weights: PackedWeight, pressures: Sequence[int],
    full: int, threshold: int, port: int | None, invalidate_pressure: bool,
    metrics: CoherentMetrics | None = None,
) -> tuple[tuple[RouteProfile, tuple[int, ...]], ...]:
    operands = tuple(trace[source] for source in cell.sources)
    if port is None:
        return (_profile(cell.table, cell.selectors, operands, weights, pressures, full, threshold, metrics),)
    bit = 1 << port
    other = cell.selectors ^ bit
    source = cell.candidate_pairs[port][int(bool(other & bit))]
    alternative = operands[:port] + (trace[source],) + operands[port + 1:]
    current = _profile(cell.table, cell.selectors, operands, weights, pressures, full, threshold, metrics)
    other_pressures = (0,) * len(pressures) if invalidate_pressure else pressures
    changed = _profile(cell.table, other, alternative, weights, other_pressures, full, threshold, metrics)
    return (changed, current) if cell.selectors & bit else (current, changed)


def _check_pressures(pressures: Sequence[int], threshold: int) -> None:
    for pressure in pressures:
        _require_int(pressure, "pressure value")
        if not 0 <= pressure < threshold:
            raise ValueError("frozen coherent pressures must be below the threshold and nonnegative")


def instruction_profiles(
    cell: Cell, trace: Sequence[int], weights: PackedWeight, old_pressures: Sequence[int],
    batch_size: int, threshold: int, *, invalidate_pressure: bool = False, port: int | None = None,
) -> tuple[RouteProfile, ...]:
    """Profile two choices of one port (including frozen candidates), holding other ports fixed."""
    _require_int(threshold, "threshold")
    if threshold < 1:
        raise ValueError("threshold must be positive")
    if len(old_pressures) != cell.parameter_bits:
        raise ValueError("table pressures must match the LUT entries")
    _check_pressures(old_pressures, threshold)
    if port is None:
        ports = tuple(index for index, pair in enumerate(cell.candidate_pairs) if pair is not None)
        if len(ports) > 1:
            raise ValueError("select the port to profile when there are several candidate operands")
        port = ports[0] if ports else None
    else:
        _require_int(port, "profile port")
        if not 0 <= port < len(cell.candidate_pairs) or cell.candidate_pairs[port] is None:
            raise ValueError("profile port must have a candidate pair")
    return tuple(
        candidate for candidate, _ in _profiles(
            cell, trace, weights, old_pressures, batch_mask(batch_size),
            threshold, port, invalidate_pressure,
        )
    )


def propose_coherent_update(
    state: OptimizerState, trace: Sequence[int], preferences: Sequence[tuple[int, int]],
    trainable: Sequence[int], batch_size: int, threshold: int, *,
    weights: Sequence[PackedWeight] | None = None, invalidate_pressure: bool = False,
    profile: CoherentMetrics | None = None,
) -> OptimizerState:
    """Choose each new table and at most one selector using the same frozen upstream trace."""
    _require_int(threshold, "threshold")
    if threshold < 1:
        raise ValueError("threshold must be positive")
    program = state.program
    if program.has_dense_receivers:
        raise ValueError("coherent selector optimization does not support dense receivers")
    full = batch_mask(batch_size)
    _check_trace(program, trace, full)
    offsets = _offsets(program, trainable)
    if len(state.pressures) != len(offsets):
        raise ValueError("pressures must match the trainable LUTs")
    if (weights is None and len(preferences) != len(trace)) or (weights is not None and len(weights) != len(trace)):
        raise ValueError("learning evidence must match the frozen trace")

    tables, selectors = {}, {}
    next_pressures = []
    table_votes, routing_votes, operand_differences, output_differences = [], [], [], []
    if profile is not None:
        profile.pattern_cpu_seconds = profile.profile_cpu_seconds = profile.optimizer_cpu_seconds = 0.0
        profile.candidate_profiles = profile.evaluated_alternatives = profile.local_disagreement_reduction = 0
    for signal, offset, old in zip(trainable, offsets, state.pressures, strict=True):
        cell = program.cells[offset]
        ports = cell.routing_ports
        count = cell.parameter_bits
        if len(ports) > 1:
            raise ValueError("coherent optimization supports one trainable selector per instruction")
        if len(old) != count + len(ports):
            raise ValueError("pressures must match the trainable table and selector entries")
        _check_pressures(old, threshold)
        if weights is None:
            zero, one = preferences[signal]
            _validate_signal(zero, full, "zero preference")
            _validate_signal(one, full, "one preference")
            if zero & one:
                raise ValueError("preference masks must be disjoint")
            weight = unit_weight((zero, one))
        else:
            weight = weights[signal]
        port = ports[0] if ports else None
        candidates = _profiles(cell, trace, weight, old[:count], full, threshold, port, invalidate_pressure, profile)
        route_votes, route_pressures, operand_change, output_change = (), (), (), ()
        if port is None:
            current = chosen = candidates[0][0]
        else:
            bit = 1 << port
            selected = int(bool(cell.selectors & bit))
            current = candidates[selected][0]
            _, patterns = candidates[1 - selected]
            route_votes = (candidates[0][0].objective - candidates[1][0].objective,)
            if profile is not None:
                started = process_time()
            next_selection, route_pressures = _advance(selected, route_votes, old[count:], threshold)
            if profile is not None:
                profile.optimizer_cpu_seconds += process_time() - started
            chosen = candidates[next_selection][0]
            if profile is not None:
                pair = cell.candidate_pairs[port]
                operand_change = ((trace[pair[0]] ^ trace[pair[1]]).bit_count(),)
                if patterns:
                    profile.evaluated_alternatives += 1
                    frozen_alternative = sum(mask for entry, mask in enumerate(patterns) if cell.table & (1 << entry))
                    output_change = ((trace[signal] ^ frozen_alternative).bit_count(),)
                else:
                    output_change = (None if operand_change[0] else 0,)
        if chosen.table != cell.table:
            tables[signal] = chosen.table
        if chosen.selectors != cell.selectors:
            selectors[signal] = chosen.selectors
        next_pressures.append(chosen.pressures + route_pressures)
        if profile is not None:
            profile.local_disagreement_reduction += current.existing_cost - chosen.disagreement
            table_votes.append(chosen.evidence)
            routing_votes.append(route_votes)
            operand_differences.append(operand_change)
            output_differences.append(output_change)
    if profile is not None:
        profile.table_votes = tuple(table_votes)
        profile.routing_votes = tuple(routing_votes)
        profile.operand_differences = tuple(operand_differences)
        profile.output_differences = tuple(output_differences)

    next_pressures = tuple(next_pressures)
    if not tables and not selectors and next_pressures == state.pressures:
        return state
    return OptimizerState(replace_parameters(program, tables, selectors), next_pressures)
