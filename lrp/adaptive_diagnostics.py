"""Read-only probes for state accessibility, operand changes, and update interference."""

from collections import Counter
from dataclasses import replace
from random import Random

from .bitvectors import batch_mask
from .credit import CreditMetrics, consensus_credit
from .interventions import compare_intervention_credit, example_losses
from .objectives import classification_credit, classification_scores
from .optimization import routing_evidence
from .program import forward, replace_parameters


class RoutingHistory:
    """Track separate trajectories for the body and output selector bits."""

    def __init__(self, model):
        program = model.program
        self.start = program.n_inputs
        outputs = set(program.outputs)
        self.tracked = tuple(
            (row, signal, "head" if signal in outputs else "body", cell)
            for row, signal in enumerate(program.trainable_signals)
            if (cell := program.cells[signal - self.start]).routing_bits
        )
        self.seen = {}
        self.previous = {}
        self.repeated = {}

    def observe(self, old, update):
        groups = {"body": Counter(), "head": Counter()}
        profile = update.routing_profile
        for row, signal, name, initial in self.tracked:
            offset = signal - self.start
            before, after = old.program.cells[offset], update.state.program.cells[offset]
            changed = before.selectors ^ after.selectors
            seen = self.seen.get(signal, 0)
            previous = self.previous.get(signal, 0)
            self.repeated[signal] = self.repeated.get(signal, 0) | (changed & seen)
            self.seen[signal] = seen | changed
            self.previous[signal] = changed
            new_pressure = update.state.pressures[row]
            routes = update.routing_votes[row]
            counts = groups[name]
            counts["bits"] += initial.routing_bits
            counts["flips"] += changed.bit_count()
            counts["consecutive_reversals"] += (changed & previous).bit_count()
            counts["reversals"] += (changed & seen).bit_count()
            counts["nonzero_evidence"] += sum(delta != 0 for delta in routes)
            counts["absolute_evidence"] += sum(map(abs, routes))
            counts["pressure_sum"] += sum(new_pressure[before.parameter_bits:])
            counts["positive_pressure_entries"] += sum(value > 0 for value in new_pressure[before.parameter_bits:])
            for port, operand_difference, output_difference in zip(
                before.routing_ports, profile.operand_differences[row], profile.output_differences[row], strict=True,
            ):
                counts["identical_candidates"] += operand_difference == 0
                counts["evaluated_candidate_outputs"] += output_difference is not None and operand_difference != 0
                counts["different_candidate_outputs"] += bool(output_difference)
                counts["flips_with_local_effect"] += bool(changed & (1 << port)) and bool(output_difference)
            if changed:
                old_dependencies, new_dependencies = set(before.sources), set(after.sources)
                counts["changed_dependency_cells"] += old_dependencies != new_dependencies
                counts["dependency_edges_added"] += len(new_dependencies - old_dependencies)
                counts["dependency_edges_removed"] += len(old_dependencies - new_dependencies)
                old_pressure = old.pressures[row]
                counts["changed_luts"] += 1
                counts["positive_table_pressures_before_route_change"] += sum(
                    value > 0 for value in old_pressure[:before.parameter_bits]
                )
                counts["retained_positive_table_pressures_after_route_change"] += sum(
                    old_value > 0 and new_value > 0 for old_value, new_value in zip(
                        old_pressure[:before.parameter_bits], new_pressure[:before.parameter_bits], strict=True,
                    )
                )
        return {name: dict(counts) for name, counts in groups.items()}

    def summary(self, state):
        groups = {"body": Counter(), "head": Counter()}
        for _, signal, name, before in self.tracked:
            after = state.program.cells[signal - self.start]
            counts = groups[name]
            counts["bits"] += before.routing_bits
            counts["ever_flipped"] += self.seen.get(signal, 0).bit_count()
            counts["flipped_repeatedly"] += self.repeated.get(signal, 0).bit_count()
            counts["final_different_from_initial"] += (after.selectors ^ before.selectors).bit_count()
        return {name: dict(counts) for name, counts in groups.items()}


def _credit_layers(model, metrics, preferences, size, merge):
    layers = {}
    start = model.program.n_inputs
    for name, width in zip(model.layer_names, model.layer_widths, strict=True):
        stop = start + width
        layer = preferences[start:stop]
        layers[name] = {
            "signal_example_positions": width * size,
            "informative_positions": sum((zero | one).bit_count() for zero, one in layer),
            "informed_signals": sum(bool(zero | one) for zero, one in layer),
            "incoming_zero_requests": sum(metrics.incoming_zero[start:stop]),
            "incoming_one_requests": sum(metrics.incoming_one[start:stop]),
            "ties": sum(metrics.ties[start:stop]),
            "recovered_positions": sum(metrics.recovered[start:stop]),
            **({"abstained_conflicts": sum(metrics.abstained_conflicts[start:stop])}
               if merge == "supermajority" else {}),
        }
        start = stop
    return layers


def _routing_quality(model, inputs, labels, trace, preferences, objective, margin):
    program = model.program
    outputs = set(program.outputs)
    trainable = program.trainable_signals
    all_evidence = routing_evidence(program, trace, preferences, trainable, len(labels))
    pools = {"body": [], "head": []}
    for signal, per_lut in zip(trainable, all_evidence, strict=True):
        cell = program.cells[signal - program.n_inputs]
        for port, evidence in zip(cell.routing_ports, per_lut, strict=True):
            local_improvement = -evidence if cell.selectors & (1 << port) else evidence
            pools["head" if signal in outputs else "body"].append((signal, port, local_improvement))

    rng = Random(731)
    sampled = []
    before = sum(example_losses(model, trace, labels, objective=objective, margin=margin))
    for bucket, candidates in pools.items():
        strongest = sorted(candidates, key=lambda value: -abs(value[2]))[:2]
        remainder = [item for item in candidates if item not in strongest]
        for signal, port, local in strongest + rng.sample(remainder, min(2, len(remainder))):
            cell = program.cells[signal - program.n_inputs]
            program_after = replace_parameters(program, selectors={signal: cell.selectors ^ (1 << port)})
            current = replace(model, program=program_after)
            altered_trace = forward(program_after, inputs, len(labels))
            after = sum(example_losses(current, altered_trace, labels, objective=objective, margin=margin))
            sampled.append({
                "group": bucket, "signal": signal, "port": port,
                "local_improvement": local, "actual_loss_improvement": before - after,
                "changed_cell_examples": (trace[signal] ^ altered_trace[signal]).bit_count(),
            })
    return sampled


def composition_snapshot(model, inputs, labels, *, merge, objective, margin, interventions):
    """Audit one frozen batch with separate read-only measurement of requests and graph use."""
    from .composition import composition_summary

    size = len(labels)
    program = model.program
    planes = {}
    trace = forward(program, inputs, size, aggregation_cache=planes)
    scores = classification_scores(model, trace, size)
    targets, masks = classification_credit(
        model, trace, labels, size, scores=scores, objective=objective, margin=margin,
    )
    metrics = CreditMetrics()
    preferences = consensus_credit(
        program, trace, targets, size, masks, aggregation_cache=planes, merge=merge, metrics=metrics,
    )
    count = size if interventions else min(size, 64)
    comparison = {"rules": ("consensus", "majority", "supermajority")} if merge == "supermajority" else {}
    sample = compare_intervention_credit(
        model, tuple(signal & batch_mask(count) for signal in inputs), labels[:count],
        sample_per_stage=3 if interventions else 2, seed=803, objective=objective, margin=margin,
        **comparison,
    )
    return {
        "credit_layers": _credit_layers(model, metrics, preferences, size, merge),
        "consumer_requests": metrics.consumer_requests,
        "direct_requests": metrics.direct_requests,
        "multiplicity_signals": metrics.multiplicity_signals,
        "peak_count_planes": metrics.peak_count_planes,
        "aggregation_cpu_seconds": metrics.aggregation_cpu_seconds,
        "graph": composition_summary(model),
        "intervention_examples": count,
        "interventions": sample,
        "routing_interventions": _routing_quality(
            model, inputs, labels, trace, preferences, objective, margin,
        ) if program.has_trainable_routes else [],
    }


def cross_score_updates(model, previous, current, inputs, labels, objective, margin):
    """Score the isolated table and route edits from one actual combined update."""
    tables, selectors = {}, {}
    for index in previous.trainable_signals:
        offset = index - previous.n_inputs
        old, new = previous.cells[offset], current.cells[offset]
        if old.table != new.table:
            tables[index] = new.table
        if old.selectors != new.selectors:
            selectors[index] = new.selectors
    alternatives = {
        "table_edits_only": replace_parameters(previous, tables=tables),
        "route_edits_only": replace_parameters(previous, selectors=selectors),
    }
    return {
        name: sum(example_losses(replace(model, program=program), forward(program, inputs, len(labels)),
                                 labels, objective=objective, margin=margin))
        for name, program in alternatives.items()
    } | {"changed_tables": len(tables), "changed_selector_cells": len(selectors)}
