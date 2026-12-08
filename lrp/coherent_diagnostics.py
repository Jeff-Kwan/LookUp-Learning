"""Read-only conditional fitting and exact classification replays on frozen batches."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from random import Random

from .architecture import Model
from .bitvectors import batch_mask
from .coherent import RouteProfile, instruction_profiles, unit_weight
from .interventions import example_losses
from .lut import _eval_lut_variable
from .optimization import OptimizerState
from .program import Cell, forward, replace_parameters


@dataclass(frozen=True)
class _Choice:
    """The alternatives and old selector pressure for one frozen instruction."""

    signal: int
    cell: Cell
    current: RouteProfile
    alternate: RouteProfile | None
    selector_cost: int


def _profile(
    signal, cell, pressures, trace, preferences, weights, batch_size, threshold, port,
    invalidate_pressure,
):
    weight = unit_weight(preferences[signal]) if weights is None else weights[signal]
    profiled_cell = Cell(cell.table, cell.sources) if port is None and cell.candidate_pairs else cell
    routes = instruction_profiles(
        profiled_cell, trace, weight, pressures[:cell.parameter_bits], batch_size, threshold,
        port=port, invalidate_pressure=invalidate_pressure,
    )
    if profiled_cell is not cell:
        routes = (replace(routes[0], selectors=cell.selectors),)
    current = next(route for route in routes if route.selectors == cell.selectors)
    alternate = next((route for route in routes if route.selectors != cell.selectors), None)
    selector_cost = threshold
    if port in cell.routing_ports:
        selector_cost -= pressures[cell.parameter_bits + cell.routing_ports.index(port)]
    return _Choice(signal, cell, current, alternate, selector_cost)


def _instruction_rows(state):
    program = state.program
    return tuple(
        (signal, program.cells[signal - program.n_inputs], pressures)
        for signal, pressures in zip(program.trainable_signals, state.pressures, strict=True)
    )


def _route_effect(route):
    return {
        "selectors": route.selectors,
        "existing": route.existing_cost,
        "unconstrained": route.unconstrained_cost,
        "inertia_constrained": route.disagreement,
        "edit_cost": route.edit_cost,
        "table_objective": route.objective,
    }


def conditional_opportunities(
    state: OptimizerState, trace: Sequence[int], preferences: Sequence[tuple[int, int]],
    batch_size: int, threshold: int, *, weights=None, invalidate_pressure: bool = False,
    max_instructions: int | None = None, seed: int = 0,
) -> dict:
    """Profile port zero, including frozen controls and archived multi-port instructions.

    Other ports keep their selected operands. Selector commits are hypothetical
    for frozen controls. Costs and evidence use the caller's evidence units.
    """
    if max_instructions is not None and max_instructions < 0:
        raise ValueError("max_instructions must be nonnegative")
    mask = batch_mask(batch_size)
    eligible = [
        row for row in _instruction_rows(state)
        if row[1].candidate_pairs and row[1].candidate_pairs[0] is not None
    ]
    rows = eligible
    if max_instructions is not None and len(rows) > max_instructions:
        sample = sorted(Random(seed).sample(range(len(rows)), max_instructions))
        rows = [rows[index] for index in sample]
    counts = Counter(dict.fromkeys((
        "identical_operands", "unchanged_current_output", "present_operand_ignored_by_table",
        "zero_existing_route_evidence", "preferred_route_changes_after_fit",
        "alternate_preferred_existing", "alternate_preferred_unconstrained",
        "alternate_preferred_table_objective", "attractive_only_after_unconstrained_fit",
        "attractive_only_after_inertia_constrained_fit", "unconstrained_gain_lost_to_table_cost",
        "unconstrained_gain_lost_to_joint_cost", "would_commit", "committed_unconstrained_improvement",
        "committed_inertia_constrained_improvement",
    ), 0))
    gains = Counter(dict.fromkeys(("existing", "unconstrained", "inertia_constrained",
                                 "table_objective", "joint_objective"), 0))
    records = []
    for signal, cell, pressures in rows:
        choice = _profile(
            signal, cell, pressures, trace, preferences, weights, batch_size, threshold, 0,
            invalidate_pressure,
        )
        current, alternate = choice.current, choice.alternate
        previous_sources = cell.sources
        new_sources = cell.sources_for(alternate.selectors)
        old_operand, new_operand = trace[previous_sources[0]], trace[new_sources[0]]
        new_output = _eval_lut_variable(
            cell.table, tuple(trace[source] for source in new_sources), mask,
        )
        existing_gain = current.existing_cost - alternate.existing_cost
        ideal_gain = current.unconstrained_cost - alternate.unconstrained_cost
        fitted_gain = current.disagreement - alternate.disagreement
        profile_gain = current.objective - alternate.objective
        joint_gain = profile_gain - choice.selector_cost
        commit = joint_gain >= 0
        # A function can be insensitive to its first operand on every truth
        # table row, even where the two candidate values differ on this batch.
        ignores_operand = all(
            ((cell.table >> index) & 0b11) in (0b00, 0b11)
            for index in range(0, cell.parameter_bits, 2)
        )
        counts["identical_operands"] += old_operand == new_operand
        counts["unchanged_current_output"] += trace[signal] == new_output
        counts["present_operand_ignored_by_table"] += ignores_operand
        counts["zero_existing_route_evidence"] += existing_gain == 0
        counts["preferred_route_changes_after_fit"] += (existing_gain > 0) != (ideal_gain > 0)
        counts["alternate_preferred_existing"] += existing_gain > 0
        counts["alternate_preferred_unconstrained"] += ideal_gain > 0
        counts["alternate_preferred_table_objective"] += profile_gain > 0
        counts["attractive_only_after_unconstrained_fit"] += existing_gain <= 0 < ideal_gain
        counts["attractive_only_after_inertia_constrained_fit"] += existing_gain <= 0 < profile_gain
        counts["unconstrained_gain_lost_to_table_cost"] += ideal_gain > 0 >= profile_gain
        counts["unconstrained_gain_lost_to_joint_cost"] += ideal_gain > 0 and not commit
        counts["would_commit"] += commit
        counts["committed_unconstrained_improvement"] += commit and ideal_gain > 0
        counts["committed_inertia_constrained_improvement"] += commit and profile_gain > 0
        gains["existing"] += existing_gain
        gains["unconstrained"] += ideal_gain
        gains["inertia_constrained"] += fitted_gain
        gains["table_objective"] += profile_gain
        gains["joint_objective"] += joint_gain
        records.append({
            "signal": signal,
            "current": _route_effect(current),
            "alternate": _route_effect(alternate),
            "selector_cost": choice.selector_cost,
            "existing_route_evidence": existing_gain,
            "fitted_route_evidence": profile_gain,
            "would_commit": commit,
        })

    ideal_count = counts["alternate_preferred_unconstrained"]
    constrained_count = counts["alternate_preferred_table_objective"]
    return {
        "eligible": len(eligible),
        "sampled": len(rows),
        "invalidate_pressure": invalidate_pressure,
        "counts": dict(counts),
        "total_alternate_gains": dict(gains),
        "unconstrained_improvement_commit_fraction":
            counts["committed_unconstrained_improvement"] / ideal_count if ideal_count else None,
        "inertia_constrained_improvement_commit_fraction":
            counts["committed_inertia_constrained_improvement"] / constrained_count if constrained_count else None,
        "profiles": records,
    }


def _frozen_cost(table: int, cell: Cell, route: RouteProfile) -> int:
    """Evaluate any table on a profiled route by summing its occupied-entry gains."""
    flipped = table ^ cell.table
    return route.existing_cost - sum(
        (1 - 2 * ((cell.table >> entry) & 1)) * evidence
        for entry, evidence in enumerate(route.evidence) if flipped & (1 << entry)
    )


def _proposals(choice: _Choice) -> dict[str, tuple[int, RouteProfile]]:
    cell, current, alternate = choice.cell, choice.current, choice.alternate
    independent = coherent = current
    if alternate is not None:
        if current.existing_cost - alternate.existing_cost >= choice.selector_cost:
            independent = alternate
        if current.objective - alternate.objective >= choice.selector_cost:
            coherent = alternate
    return {
        "table_only": (current.table, current),
        "route_only": (cell.table, independent),
        "independent": (current.table, independent),
        "coherent": (coherent.table, coherent),
    }


def compare_coherent_proposals(
    model: Model, state: OptimizerState, inputs: Sequence[int], labels: Sequence[int],
    trace: Sequence[int], preferences: Sequence[tuple[int, int]], threshold: int, *,
    weights=None, objective: str = "multiclass", margin: int | None = None,
    max_isolated: int = 8, seed: int = 0, invalidate_pressure: bool = False,
) -> dict:
    """Replay all four proposals and sampled instruction sets from the same trace.

    Local deltas refer to frozen weighted disagreement. Classification deltas
    replay the entire program and keep the sign convention that losses increase
    for destructive interactions. A sample includes actual executable changes.
    """
    if max_isolated < 0:
        raise ValueError("max_isolated must be nonnegative")
    program = state.program
    choices = {}
    for signal, cell, pressures in _instruction_rows(state):
        if len(cell.routing_ports) > 1:
            raise ValueError("proposal comparison requires at most one trainable port per instruction")
        port = cell.routing_ports[0] if cell.routing_ports else None
        choices[signal] = _profile(
            signal, cell, pressures, trace, preferences, weights, len(labels), threshold, port,
            invalidate_pressure,
        )

    methods = ("table_only", "route_only", "independent", "coherent")
    changes = {method: {} for method in methods}
    local = dict.fromkeys(methods, 0)
    local_interactions = {"independent": [], "coherent": []}
    for signal, choice in choices.items():
        cell = choice.cell
        original = (cell.table, cell.selectors)
        delta = {}
        for method, (table, route) in _proposals(choice).items():
            delta[method] = _frozen_cost(table, cell, route) - choice.current.existing_cost
            local[method] += delta[method]
            if (table, route.selectors) != original:
                changes[method][signal] = (table, route.selectors)
            if method in local_interactions and table != cell.table and route.selectors != cell.selectors:
                table_only = _frozen_cost(table, cell, choice.current) - choice.current.existing_cost
                route_only = route.existing_cost - choice.current.existing_cost
                local_interactions[method].append((signal, delta[method] - table_only - route_only))

    base = sum(example_losses(model, trace, labels, objective=objective, margin=margin))

    def global_delta(edits):
        if not edits:
            return 0
        candidate = replace_parameters(
            program,
            tables={signal: table for signal, (table, _) in edits.items()},
            selectors={signal: selector for signal, (_, selector) in edits.items()},
        )
        next_trace = forward(candidate, inputs, len(labels))
        return sum(example_losses(model, next_trace, labels, objective=objective, margin=margin)) - base

    rng = Random(seed)
    combined = sorted({signal for rows in local_interactions.values() for signal, _ in rows})
    remaining = sorted((changes["independent"].keys() | changes["coherent"].keys()) - set(combined))
    sample = rng.sample(combined, min(max_isolated, len(combined)))
    sample.extend(rng.sample(remaining, min(max_isolated - len(sample), len(remaining))))
    isolated = []
    for signal in sample:
        choice = choices[signal]
        cell = choice.cell
        record = {"signal": signal}
        for method in methods:
            edit = changes[method].get(signal)
            record[method] = global_delta({signal: edit}) if edit is not None else 0
        if signal in changes["coherent"]:
            table, selector = changes["coherent"][signal]
            table_only = global_delta({signal: (table, cell.selectors)})
            route_only = global_delta({signal: (cell.table, selector)})
        else:
            table_only = route_only = 0
        record["coherent_table_only"] = table_only
        record["coherent_route_only"] = route_only
        record["independent_interaction"] = record["independent"] - record["table_only"] - record["route_only"]
        record["coherent_interaction"] = record["coherent"] - table_only - route_only
        isolated.append(record)

    between = {}
    for method in ("independent", "coherent"):
        edits = {signal: changes[method][signal] for signal in sample if signal in changes[method]}
        simultaneous = global_delta(edits)
        additive = sum(record[method] for record in isolated)
        between[method] = {
            "signals": list(edits),
            "simultaneous_delta": simultaneous,
            "sum_isolated_deltas": additive,
            "interaction": simultaneous - additive,
        }

    return {
        "baseline_classification_loss": base,
        "frozen_local_disagreement_delta": local,
        "full_classification_loss_delta": {method: global_delta(changes[method]) for method in methods},
        "instructions_changed": {method: len(changes[method]) for method in methods},
        "within_instruction_local": {
            method: {
                "joint_edits": len(rows),
                "interaction": sum(value for _, value in rows),
                "positive": sum(value > 0 for _, value in rows),
                "negative": sum(value < 0 for _, value in rows),
                "sampled_rows": {signal: value for signal, value in rows if signal in sample},
            }
            for method, rows in local_interactions.items()
        },
        "within_instruction_global": isolated,
        "between_instructions_global": between,
    }
