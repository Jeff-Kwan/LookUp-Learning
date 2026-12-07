"""One-pass supervised classification using packed credit and integer inertia."""

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from time import perf_counter, process_time

from .architecture import Model
from .bitvectors import batch_mask
from .credit import consensus_credit
from .lut import _pattern_masks
from .objectives import classification_credit, classification_scores, evaluate_predictions
from .optimization import OptimizerState, entry_evidence, initialize_state, propose_update
from .program import Program, forward

Batch = tuple[Sequence[int], Sequence[int]]


@dataclass(frozen=True)
class BatchUpdate:
    """A frozen-trace proposal and the data needed to inspect the update."""

    state: OptimizerState
    trace: tuple[int, ...]
    evidence: tuple[tuple[int, ...], ...]
    preferences: tuple[tuple[int, int], ...]
    cpu_seconds: dict[str, float]


def _trainable(program: Program) -> range:
    return range(program.n_inputs, program.n_inputs + len(program.cells))


def train_batch(
    model: Model,
    state: OptimizerState,
    packed_inputs: Sequence[int],
    labels: Sequence[int],
    *,
    threshold: int,
    objective: str = "multiclass",
    margin: int | None = None,
) -> BatchUpdate:
    """Produce one unconditional update, scoring and fitting the same frozen program."""
    program = state.program
    size = len(labels)
    trainable = _trainable(program)
    started = process_time()
    trace = forward(program, packed_inputs, size)
    after_forward = process_time()
    scores = classification_scores(model, trace, size)
    targets, masks = classification_credit(
        model, trace, labels, size, objective=objective, margin=margin, scores=scores,
    )
    after_output = process_time()
    preferences = consensus_credit(program, trace, targets, size, masks)
    after_backward = process_time()
    evidence = entry_evidence(program, trace, preferences, trainable, size)
    after_evidence = process_time()
    updated = propose_update(state, trainable, evidence, threshold)
    return BatchUpdate(
        updated, trace, evidence, preferences,
        {
            "forward": after_forward - started,
            "output_scores_and_credit": after_output - after_forward,
            "backward_consensus": after_backward - after_output,
            "entry_evidence": after_evidence - after_backward,
            "optimizer": process_time() - after_evidence,
        },
    )


def evaluate(
    model: Model,
    batches: Iterable[Batch],
    *,
    objective: str = "multiclass",
    margin: int | None = None,
) -> dict:
    """Score a fixed executable model without access to pressure or an update path."""
    started, wall = process_time(), perf_counter()
    examples = correct = loss = ties = 0
    confusion = [[0] * model.classes for _ in range(model.classes)]
    target_scores: Counter = Counter()
    competitor_scores: Counter = Counter()
    score_margins: Counter = Counter()
    class_score_sums = [0] * model.classes
    for inputs, labels in batches:
        size = len(labels)
        trace = forward(model.program, inputs, size)
        scores = classification_scores(model, trace, size)
        result = evaluate_predictions(
            scores, labels, votes_per_class=model.votes_per_class,
            objective=objective, margin=margin,
        )
        examples += result.observed
        correct += result.correct
        loss += result.loss
        ties += result.ties
        target_scores.update(result.target_scores)
        competitor_scores.update(result.competitor_scores)
        score_margins.update(result.margins)
        for index, column in enumerate(scores):
            class_score_sums[index] += sum(column)
        for index, row in enumerate(result.confusion):
            for pred, count in enumerate(row):
                confusion[index][pred] += count
    if not examples:
        raise ValueError("evaluation requires at least one labeled example")
    return {
        "examples": examples,
        "correct": correct,
        "accuracy": correct / examples,
        "mean_optimized_loss": loss / examples,
        "mean_correct_minus_competitor": sum(value * count for value, count in score_margins.items()) / examples,
        "tie_rate": ties / examples,
        "predicted_class_counts": [sum(column) for column in zip(*confusion)],
        "confusion": confusion,
        "correct_class_score_histogram": dict(sorted(target_scores.items())),
        "competitor_score_histogram": dict(sorted(competitor_scores.items())),
        "correct_minus_competitor_histogram": dict(sorted(score_margins.items())),
        "mean_class_scores": [value / examples for value in class_score_sums],
        "cpu_seconds": process_time() - started,
        "wall_seconds": perf_counter() - wall,
    }


def _batch_diagnostics(
    model: Model, old: OptimizerState, update: BatchUpdate, size: int, seen_flips: list[int]
) -> dict:
    trace, evidence, preferences = update.trace, update.evidence, update.preferences
    full_mask = batch_mask(size)
    flipped = prior_flips = nonzero = evidence_total = 0
    pressure_sum = 0
    pressure_entries = 0
    layers = []
    start = 0
    widths = (*model.hidden_widths, model.classes * model.votes_per_class)
    n_inputs = model.program.n_inputs
    for width in widths:
        stop = start + width
        layer_trace = trace[n_inputs + start:n_inputs + stop]
        informed = visited = layer_nonzero = 0
        for offset in range(start, stop):
            before, after = old.program.cells[offset], update.state.program.cells[offset]
            changes = before.table ^ after.table
            flipped += changes.bit_count()
            prior_flips += (changes & seen_flips[offset]).bit_count()
            seen_flips[offset] |= changes
            zero, one = preferences[n_inputs + offset]
            informed += bool(zero or one)
            layer_nonzero += sum(value != 0 for value in evidence[offset])
            evidence_total += sum(map(abs, evidence[offset]))
            pressure_sum += sum(update.state.pressures[offset])
            pressure_entries += sum(value > 0 for value in update.state.pressures[offset])
            inputs = tuple(trace[index] for index in before.sources)
            visited += sum(bool(pattern) for pattern in _pattern_masks(*inputs, full_mask))
        nonzero += layer_nonzero
        layers.append({
            "cells": width,
            "informative_cells": informed,
            "nonzero_evidence_entries": layer_nonzero,
            "visited_patterns": visited,
            "constant_signals": sum(value == 0 or value == full_mask for value in layer_trace),
            "duplicate_signals": width - len(set(layer_trace)),
            "ones_fraction": sum(value.bit_count() for value in layer_trace) / (size * width),
        })
        start = stop
    return {
        "flipped_entries": flipped,
        "reversals": prior_flips,
        "pressure_only": flipped == 0 and old.pressures != update.state.pressures,
        "pressure_entries": pressure_entries,
        "mean_pressure": pressure_sum / (8 * len(old.program.cells)),
        "mean_abs_entry_evidence": evidence_total / (8 * len(old.program.cells)),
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
) -> tuple[Model, dict]:
    """Consume all supplied training batches once and retain optimizer pressure across them."""
    started_wall = perf_counter()
    train_batches = tuple(train_batches)
    validation_batches = tuple(validation_batches)
    examples = sum(len(labels) for _, labels in train_batches)
    if not examples:
        raise ValueError("training requires at least one example")
    trainable = _trainable(model.program)
    if not trainable or sum(model.hidden_widths) + model.classes * model.votes_per_class != len(trainable):
        raise ValueError("epoch diagnostics require the model's layer widths")
    checkpoints: list[dict] = []
    completed = 0
    batches = []
    reached = iter(((examples + 3) // 4, (examples + 1) // 2, (3 * examples + 3) // 4, examples))
    boundary = next(reached)
    training_cpu = training_wall = 0.0
    stage_cpu: Counter = Counter()
    seen_flips = [0] * len(model.program.cells)

    def record_checkpoint(current: Model) -> None:
        checkpoints.append({
            "examples_seen": completed,
            "updates": len(batches),
            "fraction": completed / examples,
            "validation": evaluate(current, validation_batches, objective=objective, margin=margin),
        })

    record_checkpoint(model)
    state = initialize_state(model.program, trainable)
    for inputs, labels in train_batches:
        started_cpu, batch_wall = process_time(), perf_counter()
        size = len(labels)
        update = train_batch(model, state, inputs, labels, threshold=threshold, objective=objective, margin=margin)
        stage_cpu.update(update.cpu_seconds)
        diagnostics_started = process_time()
        diagnostics = _batch_diagnostics(model, state, update, size, seen_flips)
        stage_cpu["diagnostics"] += process_time() - diagnostics_started
        completed += size
        state = update.state
        batches.append({"examples": size, "examples_seen": completed, **diagnostics})
        training_cpu += process_time() - started_cpu
        training_wall += perf_counter() - batch_wall
        if completed >= boundary:
            record_checkpoint(replace(model, program=state.program))
            while completed >= boundary:
                boundary = next(reached, examples + 1)

    trained = replace(model, program=state.program)
    final_train = evaluate(trained, train_batches, objective=objective, margin=margin)
    return trained, {
        "checkpoints": checkpoints,
        "final_train": final_train,
        "final_validation": checkpoints[-1]["validation"],
        "examples_seen": completed,
        "optimizer_updates": len(batches),
        "batches": batches,
        "parameter_fraction_changed": sum(value.bit_count() for value in seen_flips) / (8 * len(seen_flips)),
        "threshold": threshold,
        "objective": objective,
        "margin": margin if margin is not None else (
            (model.votes_per_class + 3) // 4 if objective == "multiclass" else (3 * model.votes_per_class + 3) // 4
        ),
        "training_cpu_seconds": training_cpu,
        "training_wall_seconds": training_wall,
        "training_examples_per_second": completed / training_wall,
        "training_cpu_by_stage": dict(stage_cpu),
        "evaluation_cpu_seconds": final_train["cpu_seconds"] + sum(row["validation"]["cpu_seconds"] for row in checkpoints),
        "evaluation_wall_seconds": final_train["wall_seconds"] + sum(row["validation"]["wall_seconds"] for row in checkpoints),
        "epoch_wall_seconds": perf_counter() - started_wall,
    }
