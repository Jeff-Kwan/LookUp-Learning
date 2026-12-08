"""Assay fitted receiving tables, head credit, and read-only executable restorations."""

import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import os
from time import process_time

_THREAD_LIMITS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")
if __name__ == "__main__":
    for name in _THREAD_LIMITS:
        os.environ.setdefault(name, "1")

import numpy as np

from lrp.behavior import fit_credit
from lrp.learner import ArrayTrainer, prepare_batch
from lrp.unary_head import UnaryDirect

from .epoch_data import prepare_epochs
from .io import add_data_arguments, write_report
from .step11_metrics import loss_vector
from .training_checkpoint import load_training_checkpoint


def count_histograms(counts, addresses):
    """Return receiver × address visit counts on a fixed set of inputs."""
    groups = counts.T + addresses * np.arange(counts.shape[1], dtype=np.intp)[:, None]
    return np.bincount(groups.ravel(), minlength=counts.shape[1] * addresses).reshape(-1, addresses)


def closest_threshold(activation, histogram, initial_activation):
    """Fit upward thresholds to learned bits, weighted by visits and using no labels."""
    signed = np.where(activation, histogram, -histogram)
    suffixes = np.concatenate((np.cumsum(signed[:, ::-1], axis=1)[:, ::-1],
                               np.zeros((len(signed), 1), dtype=np.int64)), axis=1)
    addresses = np.arange(suffixes.shape[1])
    initial_tau = (initial_activation == 0).sum(axis=1)
    distance = np.abs(addresses[None, :] - initial_tau[:, None])
    best = suffixes == suffixes.max(axis=1, keepdims=True)
    thresholds = np.argmin(np.where(best, distance, suffixes.shape[1]), axis=1)
    return addresses[:-1][None, :] >= thresholds[:, None], thresholds


def closest_step(activation, histogram, initial_activation, upward):
    """Also allow a decreasing threshold, preferring the upward choice on ties."""
    downward, _ = closest_threshold(~activation.astype(bool, copy=False), histogram, initial_activation)
    downward = ~downward
    better = (histogram * (downward != activation)).sum(axis=1) < (histogram * (upward != activation)).sum(axis=1)
    return np.where(better[:, None], downward, upward)


def _shape(row):
    """Classify Boolean runs on one ordered support."""
    rising = int(np.count_nonzero(~row[:-1] & row[1:]))
    falling = int(np.count_nonzero(row[:-1] & ~row[1:]))
    if not rising and not falling:
        return "constant_one" if row[0] else "constant_zero"
    if not falling:
        return "increasing_threshold"
    if not rising:
        return "decreasing_threshold"
    if rising == falling == 1:
        return "zero_interval" if row[0] else "one_interval"
    return "multiple_bands"


def _specialization(traces, state, original, *, detail, both_orientations):
    table, initial = state.activation.astype(bool, copy=False), original.activation.astype(bool, copy=False)
    counts = np.concatenate([trace.counts for trace in traces])
    outputs = np.concatenate([trace.outputs for trace in traces])
    hist = count_histograms(counts, table.shape[1])
    closest, taus = closest_threshold(table, hist, initial)
    visited = hist > 0
    changed = table != initial
    boundaries = table[:, :-1] != table[:, 1:]
    support_shapes = [_shape(row[obs]) for row, obs in zip(table, visited, strict=True)]
    full_shapes = [_shape(row) for row in table]
    different_probe_outputs = (hist * (closest != table)).sum(axis=1)
    activity = outputs.mean(axis=0)
    active = (activity > 0) & (activity < 1)
    p = activity[active]
    old_dependencies = original.mixer[:, :, 0] != original.mixer[:, :, 1]
    new_dependencies = state.mixer[:, :, 0] != state.mixer[:, :, 1]
    sensitive = sum(int(np.count_nonzero((trace.d0 != 0) | (trace.d1 != 0))) for trace in traces)
    summary = {
        "valid_addresses": int(table.size),
        "empirically_visited_addresses": int(visited.sum()),
        "changed_activation_entries": int(changed.sum()),
        "changed_visited_activation_entries": int((changed & visited).sum()),
        "activation_movement_at_initial_threshold": int((hist * changed).sum()),
        "mixer_entries_changed_from_initial": int(np.count_nonzero(state.mixer != original.mixer)),
        "activated_dependencies": int((new_dependencies & ~old_dependencies).sum()),
        "removed_dependencies": int((old_dependencies & ~new_dependencies).sum()),
        "active_dependencies": int(new_dependencies.sum()),
        "total_count_boundaries": int(boundaries.sum()),
        "visited_count_boundaries": int((boundaries & (visited[:, :-1] | visited[:, 1:])).sum()),
        "sensitive_receiver_examples": sensitive,
        "sensitivity_fraction": sensitive / outputs.size,
        "distinct_examples": len(np.unique(outputs, axis=0)),
        "constant_features": int((~active).sum()),
        "mean_activation_balance": activity.mean().item(),
        "mean_bit_entropy": float((-p * np.log2(p) - (1 - p) * np.log2(1 - p)).sum() / outputs.shape[1]),
        "mean_count_variance": counts.var(axis=0).mean().item(),
        "count_histogram": hist.sum(axis=0).tolist(),
        "full_table_shapes": {name: full_shapes.count(name) for name in sorted(set(full_shapes))},
        "visited_table_shapes": {name: support_shapes.count(name) for name in sorted(set(support_shapes))},
        "nonthreshold_receivers_on_probe": int(np.count_nonzero(different_probe_outputs)),
        "closest_threshold_output_disagreement": int(different_probe_outputs.sum()),
        "closest_threshold_output_disagreement_fraction": different_probe_outputs.sum().item() / outputs.size,
    }
    if detail:
        receivers = []
        for i in range(len(table)):
            occupied = np.flatnonzero(visited[i])
            receivers.append({
                "receiver": i, "count_distribution": list(zip(occupied.tolist(), hist[i, occupied].tolist(), strict=True)),
                "initial_one_runs": _one_runs(initial[i]), "learned_one_runs": _one_runs(table[i]),
                "output_on_occupied_counts": table[i, occupied].astype(int).tolist(),
                "full_table_shape": full_shapes[i], "visited_table_shape": support_shapes[i],
                "closest_threshold": int(taus[i]), "ones_fraction": float(activity[i]),
                "changed_entries": int(changed[i].sum()), "changed_visited_entries": int((changed[i] & visited[i]).sum()),
                "closest_threshold_output_disagreements": int(different_probe_outputs[i]),
            })
        summary["receivers"] = receivers
    choices = {"closest_threshold": closest}
    if both_orientations:
        step = closest_step(table, hist, initial, closest)
        disagreements = (hist * (step != table)).sum(axis=1)
        summary.update(non_step_receivers_on_probe=int(np.count_nonzero(disagreements)),
                       closest_step_output_disagreement=int(disagreements.sum()),
                       closest_step_output_disagreement_fraction=disagreements.sum().item() / outputs.size)
        choices["closest_step"] = step
    return summary, choices


def _one_runs(bits):
    padded = np.concatenate(([False], bits, [False])).astype(np.int8)
    edges = np.diff(padded)
    # Half-open count-address intervals.
    return list(zip(np.flatnonzero(edges > 0).tolist(), np.flatnonzero(edges < 0).tolist(), strict=True))


def _probe(trainer, batches, original, *, detail, both_orientations=False):
    forward = tuple(trainer.forward(inputs) for inputs, _ in batches)
    summaries, thresholds = zip(*[
        _specialization([f.banks[i] for f in forward], current, initial, detail=detail,
                        both_orientations=both_orientations)
        for i, (current, initial) in enumerate(zip(trainer.banks, original, strict=True))
    ], strict=True)
    return {"examples": sum(len(labels) for _, labels in batches), "banks": list(summaries)}, thresholds


def snapshot(trainer, batches, initial_banks):
    """Return compact, read-only specialization metrics for training trajectories."""
    if len(batches) == 2 and isinstance(batches[0], np.ndarray):
        batches = (batches,)
    return _probe(trainer, batches, initial_banks, detail=False)[0]


def head_edit_effect(trainer, old_banks, old_forward, direct_credit, batch):
    """Compare the sum of isolated output improvements with their joint CE effect."""
    inputs, labels = batch
    prior = old_forward.head
    changed = trainer.forward(inputs, banks=old_banks).head
    emissions = changed.votes.astype(np.int8) - prior.votes.astype(np.int8)
    if isinstance(direct_credit, UnaryDirect):
        grouped = emissions.reshape(len(inputs), trainer.model.classes, trainer.model.votes_per_class)
        positive = np.count_nonzero(grouped > 0, axis=2)
        negative = np.count_nonzero(grouped < 0, axis=2)
        contributions = positive * direct_credit.zero - negative * direct_credit.one
    else:
        contributions = emissions * direct_credit
    isolated = contributions.sum(dtype=np.float64).item() / 32
    joint = (loss_vector(prior.scores, labels) - loss_vector(changed.scores, labels)).sum().item()
    return {
        "head_isolated_gain": isolated, "head_joint_gain": joint, "head_interaction": joint - isolated,
        "head_changed_contributions": int(np.count_nonzero(emissions)),
    }


def _paired_forward(trainer, batch, *, banks=None, original=None):
    forward = [trainer.forward(inputs, banks=banks) for inputs, _ in batch]
    scores = np.concatenate([item.head.scores for item in forward], axis=0)
    labels = np.concatenate([labels for _, labels in batch], axis=0).astype(np.intp, copy=False)
    rows, classes = np.arange(len(labels)), scores.shape[1]
    rival = scores.copy()
    rival[rows, labels] = -1
    margins = scores[rows, labels] - rival.max(axis=1)
    result = {
        "examples": len(labels),
        "accuracy": np.mean(scores.argmax(axis=1) == labels).item(),
        "mean_cross_entropy": loss_vector(scores, labels).mean().item(),
        "mean_correct_minus_competitor": margins.mean().item(),
        "tie_rate": np.mean(np.sum(scores == scores.max(axis=1, keepdims=True), axis=1) > 1).item(),
        "predicted_class_counts": np.bincount(scores.argmax(axis=1), minlength=classes).tolist(),
        "class_score_histograms": [np.bincount(column, minlength=trainer.model.votes_per_class + 1).tolist()
                                  for column in scores.T],
    }
    if original is not None:
        pairs = zip(forward, original, strict=True)
        changed_outputs = np.zeros(len(trainer.banks), dtype=np.int64)
        changed_votes = changed_scores = 0
        for left, right in pairs:
            changed_outputs += [np.count_nonzero(a.outputs != b.outputs)
                                for a, b in zip(left.banks, right.banks, strict=True)]
            changed_votes += int(np.count_nonzero(left.head.votes != right.head.votes))
            changed_scores += int(np.count_nonzero(left.head.scores != right.head.scores))
        result.update(changed_votes=changed_votes, changed_class_scores=changed_scores,
                      changed_bank_outputs=changed_outputs.tolist())
    return result, forward


def _credit_profile(trace, wishes, masses):
    sensitive = (trace.d0 != 0) | (trace.d1 != 0)
    flipped_direction = 1 - 2 * trace.outputs.astype(np.int8)
    return {
        "mean_absolute_credit": np.abs(wishes).mean().item(),
        "maximum_absolute_credit": np.abs(wishes).max().item(),
        "credit_coverage": np.count_nonzero(wishes) / wishes.size,
        "sensitivity_coverage": np.count_nonzero(sensitive) / wishes.size,
        "upstream_sensitive_credit_coverage": np.count_nonzero(sensitive & (wishes != 0)) / wishes.size,
        "positive_mass_coverage": np.count_nonzero(masses) / masses.size,
        "mean_backward_mass": masses.mean().item(),
        "remaining_local_repair_budget": np.maximum(wishes * flipped_direction, 0).sum().item(),
    }


def _summed_time(function, repeats=7):
    measures = []
    for _ in range(repeats):
        start = process_time()
        function()
        measures.append(process_time() - start)
    return {"median_cpu_seconds": float(np.median(measures)), "trial_cpu_seconds": measures}


def _output_mappings(trainer):
    bits = trainer.head_bits
    if bits.shape[1] != 2:
        return None
    codes = (2 * bits[:, 0] + bits[:, 1]).reshape(trainer.model.classes, trainer.model.votes_per_class)
    return [dict(zip(("constant_zero", "identity", "negation", "constant_one"),
                     np.bincount(row, minlength=4).tolist(), strict=True)) for row in codes]


def _head_diagnostics(trainer, batch):
    inputs, labels = batch
    frozen = trainer.forward(inputs)
    hidden = frozen.banks[-1].outputs
    actual_head = frozen.head
    direct = trainer.head_direct(frozen, labels)
    raw, terminal_mass = trainer.head.backward(actual_head, direct)
    bounded = fit_credit(raw, terminal_mass)
    wishes, _, masses = trainer.backward_credit(frozen, direct)
    # Rebuild the actual head from two forced Boolean input arrays per feature.
    # This uses independent full-score CE evaluation and covers all features.
    baseline = hidden.copy()
    reference = []
    for feature in range(hidden.shape[1]):
        baseline[:, feature] = 0
        zero = trainer.head.trace(baseline, actual_head.tables).scores
        baseline[:, feature] = 1
        one = trainer.head.trace(baseline, actual_head.tables).scores
        reference.append(32 * (loss_vector(zero, labels) - loss_vector(one, labels)))
        baseline[:, feature] = hidden[:, feature]
    exact = np.stack(reference, axis=1)
    residual = bounded - 0.5 * exact
    informative = (np.abs(exact) > 1e-7) & (np.abs(bounded) > 1e-7)
    directional_agreement = np.count_nonzero((exact[informative] > 0) == (bounded[informative] > 0))
    covariance = float(np.corrcoef(bounded.ravel(), exact.ravel())[0, 1]) if bounded.std() and exact.std() else None
    exact_head = trainer.head_bits.shape[1] == 2
    if isinstance(direct, UnaryDirect):
        ones = actual_head.scores
        zeroes = trainer.model.votes_per_class - ones
        mean_direct = (zeroes * np.abs(direct.zero) + ones * np.abs(direct.one)).sum().item() / actual_head.votes.size
    else:
        mean_direct = np.abs(direct).mean().item()
    return {
        "parameters": int(trainer.head_bits.size), "features": hidden.shape[1],
        "classes": actual_head.scores.shape[1], "score_range": [0, trainer.model.votes_per_class],
        "direct_credit_mean_absolute": mean_direct,
        "raw_exact_delta_mean_absolute": np.abs(exact).mean().item(),
        "raw_exact_delta_maximum_absolute": np.abs(exact).max().item(),
        "raw_exact_delta_nonzero_fraction": np.count_nonzero(np.abs(exact) > 1e-7) / exact.size,
        "raw_terminal_mean_absolute": np.abs(raw).mean().item(),
        "bounded_terminal_mean_absolute": np.abs(bounded).mean().item(),
        "bounded_terminal_maximum_absolute": np.abs(bounded).max().item(),
        "bounded_terminal_nonzero_fraction": np.count_nonzero(bounded) / bounded.size,
        "exact_intervention_correlation": covariance,
        "selected_nonzero_agreement": directional_agreement / np.count_nonzero(informative)
        if informative.any() else None,
        "jointly_informative_count": int(informative.sum()),
        "maximum_absolute_error_to_exact_bounded": np.abs(residual).max().item(),
        "maximum_absolute_error_to_exact_raw": np.abs(raw - exact).max().item() if exact_head else None,
        "forward_cpu": _summed_time(lambda: trainer.head.trace(hidden, actual_head.tables)),
        "direct_credit_cpu": _summed_time(lambda: trainer.head_direct(frozen, labels)),
        "terminal_cpu": _summed_time(lambda: trainer.head.backward(actual_head, direct)),
        "output_entry_evidence_cpu": _summed_time(lambda: trainer.head.evidence(actual_head, direct)),
        "class_unary_entries": _output_mappings(trainer),
        "banks": [_credit_profile(trace, q, mass) for trace, q, mass
                  in zip(frozen.banks, wishes, masses, strict=True)],
    }


def _variants(trainer, initial, thresholds):
    for index, (current, original, closest) in enumerate(zip(trainer.banks, initial.banks, thresholds, strict=True)):
        new_dependency = ((current.mixer[:, :, 0] != current.mixer[:, :, 1]) &
                          (original.mixer[:, :, 0] == original.mixer[:, :, 1]))
        alterations = {
            "initial_activation": replace(current, activation=original.activation),
            "initial_mixer": replace(current, mixer=original.mixer),
            "initial_bank": original,
            "new_dependencies": replace(current, mixer=np.where(new_dependency[:, :, None], original.mixer, current.mixer)),
        }
        alterations.update({name: replace(current, activation=table) for name, table in closest.items()})
        for label, state in alterations.items():
            banks = list(trainer.banks)
            banks[index] = state
            yield index + 1, label, banks
    if len(trainer.banks) > 1:
        yield None, "initial_body", initial.banks
        for scope in thresholds[0]:
            yield None, f"{scope}s", [replace(b, activation=t[scope]) for b, t in zip(trainer.banks, thresholds, strict=True)]


def _statistical_fingerprint(trainer):
    return tuple(sha256(array.tobytes()).digest()
                 for state in (trainer.activation_states or ())
                 for array in (state.signed, state.squared, state.age))


def assay(trainer, initial, probe, independent, validation, *, both_orientations=False):
    """Profile a trained program and replay exact substitutions with its frozen head."""
    before = trainer.snapshot()
    statistical_before = _statistical_fingerprint(trainer)
    profile, thresholds = _probe(trainer, probe, initial.banks, detail=True, both_orientations=both_orientations)
    strength = _head_diagnostics(trainer, probe[0])
    old_strength = _head_diagnostics(initial, probe[0])
    training_ref, training_forward = _paired_forward(trainer, independent)
    validation_ref, validation_forward = _paired_forward(trainer, validation)
    rows = []
    for bank, scope, states in _variants(trainer, initial, thresholds):
        if all(np.array_equal(a.activation, b.activation) and np.array_equal(a.mixer, b.mixer)
               for a, b in zip(trainer.banks, states, strict=True)):
            no_change = {"changed_class_scores": 0, "changed_votes": 0,
                         "changed_bank_outputs": [0] * len(states)}
            changed_training = {**training_ref, **no_change}
            changed_validation = {**validation_ref, **no_change}
        else:
            changed_training, _ = _paired_forward(trainer, independent, banks=states, original=training_forward)
            changed_validation, _ = _paired_forward(trainer, validation, banks=states, original=validation_forward)
        rows.append({
            "bank": bank, "scope": scope,
            "restored_mixer_entries": sum(int(np.count_nonzero(a.mixer != b.mixer))
                                          for a, b in zip(trainer.banks, states, strict=True)),
            "replaced_activation_entries": sum(int(np.count_nonzero(a.activation != b.activation))
                                               for a, b in zip(trainer.banks, states, strict=True)),
            "independent_training": changed_training, "validation": changed_validation,
            "delta_independent_training_ce": changed_training["mean_cross_entropy"] - training_ref["mean_cross_entropy"],
            "delta_validation_ce": changed_validation["mean_cross_entropy"] - validation_ref["mean_cross_entropy"],
            "delta_validation_accuracy": changed_validation["accuracy"] - validation_ref["accuracy"],
        })
    if trainer.snapshot() != before or _statistical_fingerprint(trainer) != statistical_before:
        raise AssertionError("a diagnostic pass changed the executable or pressure")
    return {"fitting_probe": profile, "initial_terminal": old_strength, "trained_terminal": strength,
            "baseline_independent_training": training_ref, "baseline_validation": validation_ref,
            "restorations": rows}


def main():
    from .step12_learning import build_for, condition_from_checkpoint, trainer_for

    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--both-orientations", action="store_true",
                        help="also fit the closest increasing or decreasing step on the training probe")
    args = parser.parse_args()
    data = prepare_epochs(args.data_dir, batch_size=512, split_seed=42, order_seed=4201, epochs=5,
                          download=args.download)
    probe = tuple(map(prepare_batch, data.train[0][:4]))
    independent = tuple(map(prepare_batch, data.train[0][4:14]))
    validation = tuple(map(prepare_batch, data.validation))
    rows = []
    for path in args.checkpoint:
        saved = load_training_checkpoint(path, dataset=data.metadata)
        condition = condition_from_checkpoint(saved.configuration)
        initial = ArrayTrainer(build_for(condition))
        trainer = trainer_for(condition, saved.model, state=saved.state, optimizer_memory=saved.optimizer_memory)
        row = assay(trainer, initial, probe, independent, validation, both_orientations=args.both_orientations)
        rows.append({"checkpoint": str(path), "configuration": saved.configuration, "epochs": saved.completed_epochs, **row})
        print(f"{path.stem} read-only probes complete", flush=True)
    write_report(args.output, {
        "dataset": data.metadata, "threshold_fit_training_order_batches": [1, 2, 3, 4],
        "independent_replay_training_order_batches": list(range(5, 15)),
        "both_threshold_orientations": args.both_orientations, "assays": rows,
    })


if __name__ == "__main__":
    main()
