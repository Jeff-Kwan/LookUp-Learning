"""One-pass supervised classification using packed credit and integer inertia."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from time import perf_counter, process_time
from typing import TYPE_CHECKING

from .architecture import Model
from .bitvectors import batch_mask
from .credit import consensus_credit
from .lut import _pattern_masks_variable
from .objectives import _required_margin, classification_credit, classification_scores, evaluate_predictions
from .optimization import (
    OptimizerState, RoutingMetrics, entry_evidence, initialize_state, propose_update, routing_evidence,
)
from .program import AggregationCache, Cell, forward

if TYPE_CHECKING:
    from .adaptation105 import AdaptationMetrics
    from .coherent import CoherentMetrics
    from .graded_credit import PackedWeight

Batch = tuple[Sequence[int], Sequence[int]]


@dataclass(frozen=True)
class BatchUpdate:
    """A frozen-trace proposal and the data needed to inspect the update."""

    state: OptimizerState
    trace: tuple[int, ...]
    evidence: tuple[tuple[int, ...], ...]
    preferences: tuple[tuple[int, int], ...]
    cpu_seconds: dict[str, float]
    aggregation_cache: AggregationCache
    conflicts: list[int] | None = None
    routing_votes: tuple[tuple[int, ...], ...] = ()
    routing_profile: RoutingMetrics | CoherentMetrics | None = None
    fitting_weights: tuple[PackedWeight, ...] | None = None
    adaptation_profile: AdaptationMetrics | None = None


_WEIGHTED_MODES = {"signed-raw", "signed-normalized", "local-normalized"}
_GRADED_MODES = _WEIGHTED_MODES | {"signed-sign"}
_GRADED_DIRECT_MODES = {"full-normalized", "bounded-normalized"}
_GRADED_OBJECTIVES = {"cross_entropy", "all_rival"}


def train_batch(
    model: Model,
    state: OptimizerState,
    packed_inputs: Sequence[int],
    labels: Sequence[int],
    *,
    threshold: int,
    objective: str = "multiclass",
    margin: int | None = None,
    measure_conflicts: bool = False,
    credit_merge: str = "consensus",
    instruction_update: str = "independent",
    propagate_inputs: bool = True,
) -> BatchUpdate:
    """Produce one unconditional update, scoring and fitting the same frozen program."""
    if credit_merge in _GRADED_DIRECT_MODES:
        from .learning105 import train_graded_batch

        return train_graded_batch(
            model, state, packed_inputs, labels, threshold=threshold, objective=objective,
            margin=margin, credit_merge=credit_merge, instruction_update=instruction_update,
            propagate_inputs=propagate_inputs,
        )
    program = state.program
    size = len(labels)
    trainable = program.trainable_signals
    started = process_time()
    aggregation_cache: AggregationCache = {}
    trace = forward(program, packed_inputs, size, aggregation_cache=aggregation_cache)
    after_forward = process_time()
    scores = classification_scores(model, trace, size)
    targets, masks = classification_credit(
        model, trace, labels, size, objective=objective, margin=margin, scores=scores,
    )
    after_output = process_time()
    conflicts = [] if measure_conflicts else None
    weights = None
    if credit_merge in _GRADED_MODES:
        from .graded_credit import graded_credit

        credit = graded_credit(
            program, trace, targets, size, masks, mode=credit_merge, aggregation_cache=aggregation_cache,
            conflicts=conflicts, propagate_inputs=propagate_inputs,
        )
        preferences = credit.preferences
        threshold *= credit.unit_scale
        if credit_merge in _WEIGHTED_MODES:
            weights = credit.weights
    else:
        preferences = consensus_credit(
            program, trace, targets, size, masks, aggregation_cache=aggregation_cache, conflicts=conflicts,
            merge=credit_merge, propagate_inputs=propagate_inputs,
        )
    after_backward = process_time()
    routing_votes = ()
    routing_profile = None
    timing = {}
    if instruction_update != "independent":
        from .coherent import CoherentMetrics, propose_coherent_update

        if instruction_update not in ("coherent", "invalidate"):
            raise ValueError("instruction update must be independent, coherent, or invalidate")
        routing_profile = CoherentMetrics()
        updated = propose_coherent_update(
            state, trace, preferences, trainable, size, threshold, weights=weights,
            invalidate_pressure=instruction_update == "invalidate", profile=routing_profile,
        )
        evidence = routing_profile.table_votes
        routing_votes = routing_profile.routing_votes
        timing = {
            "conditional_patterns": routing_profile.pattern_cpu_seconds,
            "conditional_profiles": routing_profile.profile_cpu_seconds,
            "optimizer": routing_profile.optimizer_cpu_seconds,
            "coherent_support": max(
                0.0, process_time() - after_backward - routing_profile.pattern_cpu_seconds
                - routing_profile.profile_cpu_seconds - routing_profile.optimizer_cpu_seconds,
            ),
        }
    else:
        if weights is None:
            evidence = entry_evidence(program, trace, preferences, trainable, size, aggregation_cache=aggregation_cache)
        else:
            from .graded_credit import weighted_entry_evidence

            evidence = weighted_entry_evidence(program, trace, weights, trainable, size, aggregation_cache=aggregation_cache)
        after_evidence = process_time()
        timing["entry_evidence"] = after_evidence - after_backward
        routing_finished = after_evidence
        if program.has_trainable_routes:
            routing_profile = RoutingMetrics()
            if weights is None:
                routing_votes = routing_evidence(
                    program, trace, preferences, trainable, size, profile=routing_profile,
                )
            else:
                from .coherent import weighted_routing_evidence

                routing_votes = weighted_routing_evidence(
                    program, trace, weights, trainable, size, profile=routing_profile,
                )
            routing_finished = process_time()
            timing.update({
                "routing_alternative_evaluation": routing_profile.evaluation_cpu_seconds,
                "routing_evidence": routing_profile.evidence_cpu_seconds,
                "routing_support": max(
                    0.0, routing_finished - after_evidence
                    - routing_profile.evaluation_cpu_seconds - routing_profile.evidence_cpu_seconds,
                ),
            })
            updated = propose_update(state, trainable, evidence, threshold, routing_votes=routing_votes)
        else:
            updated = propose_update(state, trainable, evidence, threshold)
        timing["optimizer"] = process_time() - routing_finished
    return BatchUpdate(
        updated, trace, evidence, preferences,
        {
            "forward": after_forward - started,
            "output_scores_and_credit": after_output - after_forward,
            "backward_consensus": after_backward - after_output,
            **timing,
        },
        aggregation_cache,
        conflicts,
        routing_votes,
        routing_profile,
    )


def evaluate(
    model: Model,
    batches: Iterable[Batch],
    *,
    objective: str = "multiclass",
    margin: int | None = None,
    class_diagnostics: bool = False,
    common_metrics: bool = False,
) -> dict:
    """Score a fixed executable model without access to pressure or an update path."""
    started, wall = process_time(), perf_counter()
    examples = correct = loss = ties = 0
    confusion = [[0] * model.classes for _ in range(model.classes)]
    target_scores: Counter = Counter()
    competitor_scores: Counter = Counter()
    score_margins: Counter = Counter()
    class_score_sums = [0] * model.classes
    conditional_sums = [[0] * model.classes for _ in range(model.classes)]
    use_graded_metrics = common_metrics or objective in _GRADED_OBJECTIVES
    if use_graded_metrics:
        from .objectives105 import common_scores

        common_margin = _required_margin("multiclass", margin, model.votes_per_class)

    score_totals: Counter = Counter()
    prediction_objective = "multiclass" if objective in _GRADED_OBJECTIVES else objective
    objective_metric = {"cross_entropy": "scaled_cross_entropy", "all_rival": "all_rival_hinge"}.get(objective)
    for inputs, labels in batches:
        size = len(labels)
        trace = forward(model.program, inputs, size)
        scores = classification_scores(model, trace, size)
        result = evaluate_predictions(
            scores, labels, votes_per_class=model.votes_per_class,
            objective=prediction_objective, margin=margin,
        )
        if use_graded_metrics:
            score_totals.update(common_scores(scores, labels, margin=common_margin))
        examples += result.observed
        correct += result.correct
        loss += result.loss
        ties += result.ties
        target_scores.update(result.target_scores)
        competitor_scores.update(result.competitor_scores)
        score_margins.update(result.margins)
        for index, column in enumerate(scores):
            class_score_sums[index] += sum(column)
        if class_diagnostics:
            for label, row_scores in zip(labels, zip(*scores, strict=True), strict=True):
                sums = conditional_sums[label]
                for pred_class, score in enumerate(row_scores):
                    sums[pred_class] += score
        for index, row in enumerate(result.confusion):
            for pred, count in enumerate(row):
                confusion[index][pred] += count
    if not examples:
        raise ValueError("evaluation requires at least one labeled example")
    predictions = [sum(column) for column in zip(*confusion, strict=True)]
    support = list(map(sum, confusion))
    return {
        "examples": examples,
        "correct": correct,
        "accuracy": correct / examples,
        "mean_optimized_loss": (score_totals[objective_metric] if objective_metric else loss) / examples,
        **({f"mean_{key}": value / examples for key, value in score_totals.items()} if use_graded_metrics else {}),
        "mean_correct_minus_competitor": sum(value * count for value, count in score_margins.items()) / examples,
        "tie_rate": ties / examples,
        "predicted_class_counts": predictions,
        **({
            "classes_never_predicted": [label for label, count in enumerate(predictions) if count == 0],
            "precision_by_class": [confusion[i][i] / count if count else None for i, count in enumerate(predictions)],
            "recall_by_class": [confusion[i][i] / count if count else None for i, count in enumerate(support)],
            "class_conditional_score_means": [
                [score / count for score in conditional_sums[i]] if count else None
                for i, count in enumerate(support)
            ],
        } if class_diagnostics else {}),
        "confusion": confusion,
        "correct_class_score_histogram": dict(sorted(target_scores.items())),
        "competitor_score_histogram": dict(sorted(competitor_scores.items())),
        "correct_minus_competitor_histogram": dict(sorted(score_margins.items())),
        "mean_class_scores": [value / examples for value in class_score_sums],
        "cpu_seconds": process_time() - started,
        "wall_seconds": perf_counter() - wall,
    }


def _dense_batch_counts(
    receiver, candidate, votes, pressures, changes, seen, previous, statistics,
) -> None:
    """Accumulate per-family dynamics in compact adjustable word order."""
    n = len(receiver.sources)
    cursor = 0
    for family, count, enabled in (
        ("mixer", receiver.mixer_bits, receiver.train_mixer),
        ("activation", receiver.activation_bits, receiver.train_activation),
    ):
        stats = statistics[family]
        stats["stored_entries"] += count
        stats["adjustable_entries"] += count if enabled else 0
        if not enabled:
            continue
        stop = cursor + count
        region = ((1 << count) - 1) << cursor
        family_votes = votes[cursor:stop]
        family_pressures = pressures[cursor:stop]
        changed = changes & region
        stats["flipped_entries"] += changed.bit_count()
        stats["first_modifications"] += (changed & ~seen).bit_count()
        stats["previously_modified_flips"] += (changed & seen).bit_count()
        stats["consecutive_reversals"] += (changed & previous).bit_count()
        stats["never_modified_entries"] += count - ((seen | changed) & region).bit_count()
        stats["nonzero_evidence_entries"] += sum(value != 0 for value in family_votes)
        stats["absolute_evidence_sum"] += sum(map(abs, family_votes))
        stats["positive_pressure_entries"] += sum(value > 0 for value in family_pressures)
        stats["pressure_sum"] += sum(family_pressures)
        cursor = stop
    lane_mask = ((1 << (2 * n)) - 1) // 3
    previous_active = (receiver.mixer ^ (receiver.mixer >> 1)) & lane_mask
    current_active = (candidate.mixer ^ (candidate.mixer >> 1)) & lane_mask
    stats = statistics["mixer"]
    stats["potential_connections"] += n
    stats["active_connections"] += current_active.bit_count()
    stats["activated_connections"] += (current_active & ~previous_active).bit_count()
    stats["removed_connections"] += (previous_active & ~current_active).bit_count()


def _batch_diagnostics(
    model: Model,
    old: OptimizerState,
    update: BatchUpdate,
    size: int,
    seen_flips: list[int],
    previous_flips: list[int],
    repeated_flips: list[int],
    parameter_bits: int,
) -> dict:
    from .dense import DenseReceiver

    trace, evidence, preferences = update.trace, update.evidence, update.preferences
    dense = {"mixer": Counter(), "activation": Counter()}
    full_mask = batch_mask(size)
    flipped = prior_flips = consecutive = nonzero = evidence_total = 0
    pressure_sum = pressure_entries = 0
    layers = []
    start = lut_index = 0
    n_inputs = model.program.n_inputs
    for name, width in zip(model.layer_names, model.layer_widths, strict=True):
        stop = start + width
        layer_trace = trace[n_inputs + start:n_inputs + stop]
        informed = visited = layer_nonzero = luts = layer_bits = 0
        informed_luts = 0
        for offset in range(start, stop):
            before = old.program.cells[offset]
            zero, one = preferences[n_inputs + offset]
            informed += bool(zero or one)
            candidate = update.state.program.cells[offset]
            if isinstance(before, DenseReceiver):
                frozen = update.aggregation_cache.get(before)
                if frozen is not None:
                    dense["activation"]["visited_addresses"] += len(frozen.occupied)
                    visited += len(frozen.occupied)
                if not before.parameter_bits:
                    _dense_batch_counts(before, candidate, (), (), 0, 0, 0, dense)
                    continue
            elif not isinstance(before, Cell):
                continue
            changes = before.table ^ candidate.table
            votes = evidence[lut_index]
            pressures = update.state.pressures[lut_index][:before.parameter_bits]
            if isinstance(before, DenseReceiver):
                _dense_batch_counts(
                    before, candidate, votes, pressures, changes,
                    seen_flips[lut_index], previous_flips[lut_index], dense,
                )
            flipped += changes.bit_count()
            repeated_flips[lut_index] |= changes & seen_flips[lut_index]
            prior_flips += (changes & seen_flips[lut_index]).bit_count()
            consecutive += (changes & previous_flips[lut_index]).bit_count()
            previous_flips[lut_index] = changes
            seen_flips[lut_index] |= changes
            informed_luts += any(votes)
            layer_nonzero += sum(value != 0 for value in votes)
            evidence_total += sum(map(abs, votes))
            pressure_sum += sum(pressures)
            pressure_entries += sum(value > 0 for value in pressures)
            if isinstance(before, Cell):
                inputs = tuple(trace[index] for index in before.sources)
                visited += sum(map(bool, _pattern_masks_variable(inputs, full_mask)))
            luts += 1
            layer_bits += before.parameter_bits
            lut_index += 1
        nonzero += layer_nonzero
        signal_start, signal_stop = n_inputs + start, n_inputs + stop
        extra = {}
        if update.conflicts is not None:
            layer_preferences = preferences[signal_start:signal_stop]
            extra = {
                "zero_credit_positions": sum(zero.bit_count() for zero, _ in layer_preferences),
                "one_credit_positions": sum(one.bit_count() for _, one in layer_preferences),
                "conflict_positions": sum(mask.bit_count() for mask in update.conflicts[signal_start:signal_stop]),
                "signal_example_positions": width * size,
            }
        layers.append({
            "name": name,
            **extra,
            "cells": width,
            "trainable_luts": luts,
            "parameter_bits": layer_bits,
            "informative_cells": informed,
            "luts_with_nonzero_table_evidence": informed_luts,
            "nonzero_evidence_entries": layer_nonzero,
            "visited_patterns": visited,
            "constant_signals": sum(value == 0 or value == full_mask for value in layer_trace),
            "duplicate_signals": width - len(set(layer_trace)),
            "ones_fraction": sum(value.bit_count() for value in layer_trace) / (size * width),
        })
        start = stop
    return {
        **({"dense_families": {name: dict(counts) for name, counts in dense.items()}}
           if dense["activation"] else {}),
        "flipped_entries": flipped,
        "reversals": prior_flips,
        "consecutive_reversals": consecutive,
        "pressure_only": flipped == 0 and old.pressures != update.state.pressures,
        "pressure_entries": pressure_entries,
        "mean_pressure": pressure_sum / parameter_bits,
        "mean_abs_entry_evidence": evidence_total / parameter_bits,
        "nonzero_evidence_entries": nonzero,
        "layers": layers,
    }


def train_one_epoch(
    model: Model,
    train_batches: Iterable[Batch],
    validation_batches: Iterable[Batch],
    *,
    threshold: int,
    objective: str = "multiclass",
    margin: int | None = None,
    study_diagnostics: bool = False,
    communication_diagnostics: bool = False,
    credit_merge: str = "consensus",
    composition_diagnostics: bool = False,
    exact_interventions: bool = False,
    instruction_update: str = "independent",
    coherence_diagnostics: bool = False,
    initial_state: OptimizerState | None = None,
    return_state: bool = False,
    flip_history: dict[str, list[str]] | None = None,
    class_diagnostics: bool | None = None,
    curve_train_batches: Iterable[Batch] | None = None,
    observe_update: Callable[[Model, OptimizerState, BatchUpdate, Batch, int], dict | None] | None = None,
    propagate_inputs: bool = True,
    common_metrics: bool = False,
) -> tuple[Model, dict] | tuple[Model, dict, OptimizerState]:
    """Train one pass, optionally resuming pressure and returning a continuation state."""
    class_diagnostics = study_diagnostics if class_diagnostics is None else class_diagnostics
    training_probe = None if curve_train_batches is None else tuple(curve_train_batches)
    started_wall = perf_counter()
    train_batches = tuple(train_batches)
    validation_batches = tuple(validation_batches)
    examples = sum(len(labels) for _, labels in train_batches)
    if not examples:
        raise ValueError("training requires at least one example")
    trainable = model.program.trainable_signals
    if not trainable or sum(model.layer_widths) != len(model.program.cells):
        raise ValueError("epoch diagnostics require the model's layer widths and trainable cells")
    table_widths = tuple(model.program.cells[i - model.program.n_inputs].parameter_bits for i in trainable)
    parameter_bits = sum(table_widths)
    checkpoints: list[dict] = []
    completed = 0
    batches = []
    reached = iter(((examples + 3) // 4, (examples + 1) // 2, (3 * examples + 3) // 4, examples))
    boundary = next(reached)
    training_cpu = training_wall = 0.0
    stage_cpu: Counter = Counter()
    if flip_history is None:
        seen_flips = [0] * len(trainable)
        previous_flips = seen_flips.copy()
        repeated_flips = seen_flips.copy()
    else:
        seen_flips, previous_flips, repeated_flips = (
            [int(word, 16) for word in flip_history[key]] for key in ("seen", "previous", "repeated")
        )
        for values in (seen_flips, previous_flips, repeated_flips):
            if len(values) != len(table_widths) or any(
                word < 0 or word.bit_length() > width for word, width in zip(values, table_widths, strict=True)
            ):
                raise ValueError("flip history must match the adjustable tables")
    study_checkpoints: list[dict] = []
    objective_changes: list[dict] = []
    study_cpu = study_wall = 0.0

    if study_diagnostics:
        from .diagnostics import frozen_snapshot, update_loss_change
    if composition_diagnostics or coherence_diagnostics:
        from .adaptive_diagnostics import cross_score_updates
    if composition_diagnostics:
        from .adaptive_diagnostics import composition_snapshot
    if coherence_diagnostics:
        from .coherence_study import learning_snapshot
    route_history = None
    if model.program.has_trainable_routes:
        from .adaptive_diagnostics import RoutingHistory

        route_history = RoutingHistory(model)

    def study_snapshot(current: Model, frozen_state: OptimizerState) -> None:
        nonlocal study_cpu, study_wall
        cpu_started, wall_started = process_time(), perf_counter()
        sample = frozen_snapshot(
            current, train_batches[:4], objective=objective, margin=margin,
            probe_input=completed == examples, communication=communication_diagnostics,
            probe_perturbation=communication_diagnostics and completed in (0, examples),
            merge=credit_merge,
        )
        if coherence_diagnostics:
            sample["coherence"] = learning_snapshot(
                current, frozen_state, *train_batches[0], mode=credit_merge, threshold=threshold,
                objective=objective, margin=margin,
                intervention_probe=completed in (0, examples),
                invalidate_pressure=instruction_update == "invalidate",
            )
        if composition_diagnostics:
            sample["composition"] = composition_snapshot(
                current, *train_batches[0], merge=credit_merge, objective=objective, margin=margin,
                interventions=exact_interventions,
            )
        study_checkpoints.append({"updates": len(batches), **sample})
        study_cpu += process_time() - cpu_started
        study_wall += perf_counter() - wall_started

    def record_checkpoint(current: Model) -> None:
        checkpoint = {
            "examples_seen": completed,
            "updates": len(batches),
            "fraction": completed / examples,
            "validation": evaluate(
                current, validation_batches, objective=objective, margin=margin, class_diagnostics=class_diagnostics,
                common_metrics=common_metrics,
            ),
        }
        if training_probe is not None:
            checkpoint["training_probe"] = evaluate(
                current, training_probe, objective=objective, margin=margin, common_metrics=common_metrics,
            )
            checkpoint["cumulative_training_cpu_seconds"] = training_cpu
        checkpoints.append(checkpoint)

    if initial_state is None:
        state = initialize_state(model.program, trainable)
    elif initial_state.program != model.program:
        raise ValueError("initial optimizer state must describe the supplied executable")
    else:
        state = initial_state
    record_checkpoint(model)
    if study_diagnostics:
        study_snapshot(model, state)
    for inputs, labels in train_batches:
        started_cpu, batch_wall = process_time(), perf_counter()
        size = len(labels)
        update = train_batch(
            model, state, inputs, labels, threshold=threshold, objective=objective, margin=margin,
            measure_conflicts=communication_diagnostics, credit_merge=credit_merge,
            instruction_update=instruction_update, propagate_inputs=propagate_inputs,
        )
        stage_cpu.update(update.cpu_seconds)
        diagnostics_started = process_time()
        diagnostics = _batch_diagnostics(
            model, state, update, size, seen_flips, previous_flips, repeated_flips, parameter_bits,
        )
        if route_history is not None:
            diagnostics["routing"] = route_history.observe(state, update)
        if update.adaptation_profile is not None:
            diagnostics["adaptation"] = update.adaptation_profile.summary()
        if coherence_diagnostics and update.routing_profile is not None:
            profile = update.routing_profile
            diagnostics["candidate_evaluations"] = profile.evaluated_alternatives
            if instruction_update != "independent":
                diagnostics["conditional_profiles"] = profile.candidate_profiles
                diagnostics["frozen_local_disagreement_reduction"] = profile.local_disagreement_reduction
        stage_cpu["diagnostics"] += process_time() - diagnostics_started
        completed += size
        previous = state
        state = update.state
        batches.append({"examples": size, "examples_seen": completed, **diagnostics})
        training_cpu += process_time() - started_cpu
        training_wall += perf_counter() - batch_wall
        if observe_update is not None:
            cpu_started, wall_started = process_time(), perf_counter()
            observations = observe_update(model, previous, update, (inputs, labels), len(batches))
            if observations:
                batches[-1]["observations"] = observations
            study_cpu += process_time() - cpu_started
            study_wall += perf_counter() - wall_started
        if study_diagnostics and (len(batches) == 1 or len(batches) % 9 == 0 or completed == examples):
            cpu_started, wall_started = process_time(), perf_counter()
            current = replace(model, program=state.program)
            changes = update_loss_change(
                model, current, update.trace, inputs, labels, objective, margin,
                communication=communication_diagnostics,
            )
            if (composition_diagnostics or coherence_diagnostics) and route_history is not None:
                changes["isolated_edits"] = cross_score_updates(
                    model, previous.program, state.program, inputs, labels, objective, margin,
                )
            objective_changes.append({"updates": len(batches), **changes})
            study_cpu += process_time() - cpu_started
            study_wall += perf_counter() - wall_started
        if completed >= boundary:
            current = replace(model, program=state.program)
            record_checkpoint(current)
            if study_diagnostics and (len(checkpoints) == 3 or completed == examples):
                study_snapshot(current, state)
            while completed >= boundary:
                boundary = next(reached, examples + 1)

    trained = replace(model, program=state.program)
    final_train = evaluate(
        trained, train_batches, objective=objective, margin=margin, class_diagnostics=class_diagnostics,
        common_metrics=common_metrics,
    )
    evidence_scale = 1
    if coherence_diagnostics or return_state:
        from .graded_credit import AGREEMENT_SCALE

        if credit_merge.endswith("-normalized"):
            evidence_scale = AGREEMENT_SCALE
    curve_metrics = tuple(c["training_probe"] for c in checkpoints) if training_probe is not None else ()
    report = {
        "checkpoints": checkpoints,
        "final_train": final_train,
        "final_validation": checkpoints[-1]["validation"],
        "examples_seen": completed,
        "optimizer_updates": len(batches),
        "batches": batches,
        "parameter_fraction_changed": sum(value.bit_count() for value in seen_flips) / parameter_bits,
        "parameter_fraction_flipped_repeatedly": sum(value.bit_count() for value in repeated_flips) / parameter_bits,
        "threshold": threshold,
        "objective": objective,
        "credit_merge": credit_merge,
        **({
            "instruction_update": instruction_update,
            "evidence_unit_scale": evidence_scale,
            "encoded_threshold": threshold * evidence_scale,
        } if coherence_diagnostics or return_state else {}),
        **({"routing_summary": route_history.summary(state)} if route_history is not None else {}),
        "margin": _required_margin(
            "multiclass" if objective in _GRADED_OBJECTIVES else objective, margin, model.votes_per_class,
        ),
        "training_cpu_seconds": training_cpu,
        "training_wall_seconds": training_wall,
        "training_examples_per_second": completed / training_wall,
        "training_cpu_by_stage": dict(stage_cpu),
        "evaluation_cpu_seconds": (
            final_train["cpu_seconds"] + sum(row["validation"]["cpu_seconds"] for row in checkpoints)
            + sum(row["cpu_seconds"] for row in curve_metrics)
        ),
        "evaluation_wall_seconds": (
            final_train["wall_seconds"] + sum(row["validation"]["wall_seconds"] for row in checkpoints)
            + sum(row["wall_seconds"] for row in curve_metrics)
        ),
        "epoch_wall_seconds": perf_counter() - started_wall,
        **({
            "frozen_study": study_checkpoints,
            "sampled_update_objectives": objective_changes,
        } if study_diagnostics else {}),
        **({"study_cpu_seconds": study_cpu, "study_wall_seconds": study_wall}
           if study_diagnostics or observe_update is not None else {}),
    }
    if return_state:
        report["flip_history"] = {
            name: [format(word, "x") for word in words]
            for name, words in (("seen", seen_flips), ("previous", previous_flips), ("repeated", repeated_flips))
        }
        return trained, report, state
    return trained, report
