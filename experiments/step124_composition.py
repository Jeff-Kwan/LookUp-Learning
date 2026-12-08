"""Frozen force, representation, and pathway assays for composed LCL models."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from lcl.adaptation import ScaledMoments, deterministic_eligibility, mixer_moments, receiving_moments
from lcl.connectivity import ResidualTrace, invert_coupling
from lcl.learner import ArrayTrainer, prepare_batch

from .epoch_data import prepare_epochs
from .io import add_data_arguments, write_report
from .step122_checkpoint import load_checkpoint
from .step122_diagnostics import _agreement, _binary_entropy, _by_correctness, _oracle_loss, evaluate, evaluate_scores
from .step122_learning import _prepared_window
from .step123_diagnostics import _adaptation_fingerprint, restorations


def _feature_summary(features, labels):
    examples, width = features.shape
    within_pairs = within_changes = 0
    for label in np.unique(labels):
        rows = features[labels == label]
        ones = rows.sum(axis=0, dtype=np.int64)
        within_pairs += len(rows) * (len(rows) - 1)
        within_changes += int(2 * np.sum(ones * (len(rows) - ones)))
    total_ones = features.sum(axis=0, dtype=np.int64)
    total_changes = int(2 * np.sum(total_ones * (examples - total_ones)))
    between_pairs = examples * (examples - 1) - within_pairs
    within = within_changes / (width * within_pairs) if within_pairs else None
    between = (total_changes - within_changes) / (width * between_pairs) if between_pairs else None
    return {
        "width": width,
        "distinct": len(np.unique(features, axis=0)),
        "mean_entropy_bits": _binary_entropy(features),
        "within_class_hamming_fraction": within,
        "between_class_hamming_fraction": between,
        "between_minus_within_class_fraction": between - within if within is not None and between is not None else None,
    }


def _exact_feature_credit(trainer, inputs, labels, wishes, bank_index, max_examples):
    """Force individual physical signals and rerun all paths to the head."""
    sample = min(len(labels), max_examples)
    width = wishes.shape[1]
    features = np.linspace(0, width - 1, min(width, 8), dtype=np.intp)
    rows = np.repeat(np.arange(sample), len(features))
    columns = np.tile(features, sample)
    low = trainer.forward(inputs[rows], forced_feature=(bank_index, columns, 0)).head.scores
    high = trainer.forward(inputs[rows], forced_feature=(bank_index, columns, 1)).head.scores
    exact = _oracle_loss(low, labels[rows], "count") - _oracle_loss(high, labels[rows], "count")
    approximate = wishes[rows, columns]
    return {
        "source_examples": sample,
        "feature_columns": features.tolist(),
        "exact_nonzero_fraction": float(np.mean(exact != 0)),
        "exact_mean_absolute": float(np.mean(np.abs(exact))),
        "agreement": _agreement(approximate, exact),
    }


def _opportunity(bits, moment, threshold):
    signed = moment.signed * (1 - 2 * bits.astype(np.int8))
    opposing = ScaledMoments(signed, moment.squared, moment.exponent)
    return {
        "parameters": bits.size,
        "observed": int(np.count_nonzero(moment.squared)),
        "nonzero_signed": int(np.count_nonzero(signed)),
        "positive_signed": int(np.count_nonzero(signed > 0)),
        "support_within_probe": int(np.count_nonzero(deterministic_eligibility(opposing, threshold, signed > 0))),
    }


def probe_composition(trainer, batch, *, max_examples=32):
    """Measure code retention and compare local wishes with exact forced logits."""
    inputs, labels = batch
    labels = np.asarray(labels)
    frozen = trainer.forward(inputs)
    correct = frozen.head.scores.argmax(axis=1) == labels
    direct = trainer.head.direct(frozen.head, labels, "count")
    terminal = trainer.head.backward(frozen.head, direct)
    fitting = trainer.backward_credit(frozen, terminal)
    widths = trainer.model.hidden_widths
    sources = np.asarray(trainer.model.readout_sources) - trainer.model.program.n_inputs
    direct_wishes = np.zeros((len(inputs), sum(widths)), dtype=terminal.dtype)
    direct_wishes[:, sources] = terminal
    states = frozen.states()
    bank_results = []
    start = 0
    for i, (trace, bank, local, state) in enumerate(zip(frozen.banks, trainer.banks, fitting, states, strict=True)):
        stop = start + widths[i]
        head_indices = (start <= sources) & (sources < stop)
        active_head = trainer.head_bits.reshape(trainer.model.classes, -1, 2)[:, head_indices]
        head_local = direct_wishes[:, start:stop]
        detail = {
            "bank": i + 1,
            "physical_outputs": _feature_summary(trace.outputs, labels),
            "logical_state": _feature_summary(state, labels),
            "direct_readout_features": int(head_indices.sum()),
            "active_head_unaries": int(np.count_nonzero(active_head[..., 0] != active_head[..., 1])),
            "active_head_votes": int(np.count_nonzero(active_head.any(axis=-1))),
            "direct_head_credit": _by_correctness(head_local, correct),
            "indirect_credit": _by_correctness(local - head_local, correct),
            "combined_credit": _by_correctness(local, correct),
            "exact_whole_model_interventions": _exact_feature_credit(trainer, inputs, labels, local, i, max_examples),
        }
        if i and trainer.model.connectivity == "coupling":
            inverse = invert_coupling(state, bank.mixer, bank.activation, update_left=(i % 2 == 0))
            detail["inverse_roundtrip"] = bool(np.array_equal(inverse, states[i - 1]))
        if isinstance(trace, ResidualTrace):
            receiving_local = local if trace.receiving_direction is None else local * trace.receiving_direction
            detail["correction_ones"] = int(np.count_nonzero(trace.branch_outputs))
            detail["parameter_opportunities"] = {
                "mixer": _opportunity(bank.mixer, mixer_moments(trace, local), trainer.threshold),
                "receiving": _opportunity(bank.activation, receiving_moments(trace, receiving_local,
                                          bank.activation.shape[1]), trainer.threshold),
            }
        bank_results.append(detail)
        start = stop
    return {"examples": len(inputs), "backward": trainer.backward,
            "scores": evaluate_scores(frozen.head.scores, labels), "composition_banks": bank_results}


def _differences(base, revised):
    return {"accuracy_drop": base["accuracy"] - revised["accuracy"],
            "count_ce_increase": revised["count_ce"] - base["count_ce"],
            "raw_ce_increase": revised["raw_ce"] - base["raw_ce"]}


def readout_ablations(trainer, initial_model, independent, validation):
    """Measure direct bank votes and restoration's effect through other banks."""
    before = trainer.snapshot(), _adaptation_fingerprint(trainer)
    source_signals = np.asarray(trainer.model.readout_sources)
    classes = trainer.model.classes
    original = trainer.head_bits.reshape(classes, -1, 2)
    reference = ArrayTrainer(initial_model)
    baseline = {"validation": evaluate(trainer, validation), "separate_training": evaluate(trainer, independent)}
    base_trace = trainer.forward(independent[0][0])
    results = []
    first = trainer.model.program.n_inputs
    for index, width in enumerate(trainer.model.hidden_widths):
        direct = (first <= source_signals) & (source_signals < first + width)
        masked = original.copy()
        masked[:, direct] = 0
        head = masked.reshape(-1, 2)
        banks = list(trainer.banks)
        banks[index] = reference.banks[index]
        restored_trace = trainer.forward(independent[0][0], banks=banks)
        row = {"bank": index + 1, "direct_readout_features": int(direct.sum()),
               "downstream_physical_movement": [float(np.mean(a.outputs != b.outputs)) for a, b in
                                                zip(base_trace.banks[index + 1:], restored_trace.banks[index + 1:], strict=True)],
               "final_logical_state_movement": float(np.mean(base_trace.states()[-1] != restored_trace.states()[-1]))}
        for label, batches in (("validation", validation), ("separate_training", independent)):
            no_direct = evaluate(trainer, batches, head_bits=head)
            both = evaluate(trainer, batches, banks=banks, head_bits=head)
            row[label] = {"direct_removal": _differences(baseline[label], no_direct),
                          "restoration_without_direct": _differences(no_direct, both)}
        first += width
        results.append(row)
    if (trainer.snapshot(), _adaptation_fingerprint(trainer)) != before:
        raise AssertionError("readout ablation altered the executable or optimizer")
    return results


def receiving_geometry(trainer, initial_model, inputs):
    """Inspect the occupied count addresses and their immediate neighbors."""
    result = []
    reference = ArrayTrainer(initial_model)
    frozen = trainer.forward(inputs)
    for i, (trace, bank, initial) in enumerate(zip(frozen.banks, trainer.banks, reference.banks, strict=True)):
        visited = np.zeros_like(bank.activation, dtype=bool)
        visited[np.arange(len(visited)), trace.counts] = True
        neighbor = np.zeros_like(visited)
        neighbor[:, 1:] |= visited[:, :-1]
        neighbor[:, :-1] |= visited[:, 1:]
        neighbor &= ~visited
        modified = bank.activation != initial.activation
        transitions = bank.activation[:, 1:] != bank.activation[:, :-1]
        result.append({
            "bank": i + 1,
            "visited_addresses": int(visited.sum()),
            "neighbor_addresses": int(neighbor.sum()),
            "modified_visited_addresses": int(np.count_nonzero(modified & visited)),
            "modified_neighbor_addresses": int(np.count_nonzero(modified & neighbor)),
            "modified_far_addresses": int(np.count_nonzero(modified & ~(visited | neighbor))),
            "all_transitions": int(transitions.sum()),
            "transitions_between_visited_counts": int(np.count_nonzero(transitions & visited[:, 1:] & visited[:, :-1])),
        })
    return result


def matched_initialization(initial_batch):
    """Require identical decoded initialization for the matched width-128 controls."""
    from .step124_learning import build_for, catalog

    presets = catalog()
    tags = ("shallow128", "sequential4", "xor4", "coupling4")
    states = [ArrayTrainer(build_for(presets[tag], initial_batch)[0]).forward(initial_batch[0])
              for tag in tags]
    baseline = states[0]
    evidence = {}
    for tag, frozen in zip(tags, states, strict=True):
        equal = all(np.array_equal(features, baseline.head.features) for features in frozen.states())
        head_equal = np.array_equal(frozen.head.tables, baseline.head.tables)
        scores_equal = np.array_equal(frozen.head.scores, baseline.head.scores)
        if not (equal and head_equal and scores_equal):
            raise AssertionError(f"{tag} does not match the initial shallow executable")
        evidence[tag] = {
            "all_logical_states_equal_to_initial_shallow_features": equal,
            "equal_head_tables": head_equal,
            "equal_integer_scores": scores_equal,
            "score_and_readout_feature_sha256": sha256(
                frozen.head.scores.tobytes() + frozen.head.features.tobytes()).hexdigest(),
        }
    return {"seed": presets["shallow128"].seed, "examples": len(initial_batch[0]), "matched": evidence}


def main():
    from .step124_learning import Condition, build_for, trainer_for

    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--checkpoint", action="append", type=Path)
    mode.add_argument("--matched-initialization", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.matched_initialization:
        data = prepare_epochs(args.data_dir, batch_size=512, split_seed=42, order_seed=4201,
                              epochs=1, train_limit=512, validation_limit=32, download=args.download)
        first = _prepared_window(data.train[0], 0, 512)
        write_report(args.output, {"dataset": data.metadata, **matched_initialization(first)})
        return
    data = prepare_epochs(args.data_dir, batch_size=128, split_seed=42, order_seed=4201,
                          epochs=1, train_limit=2560, download=args.download)
    initial_batch = _prepared_window(data.train[0], 0, 512)
    fitting = _prepared_window(data.train[0], 0, 2048)
    separate = _prepared_window(data.train[0], 2048, 2560)
    validation = tuple(map(prepare_batch, data.validation))
    output = []
    for path in args.checkpoint:
        checkpoint = load_checkpoint(path)
        config = Condition(**checkpoint.configuration)
        initial, _ = build_for(config, initial_batch)
        fitted = trainer_for(config, checkpoint.model, state=checkpoint.state, adaptation=checkpoint.adaptation)
        output.append({
            "checkpoint": str(path), "configuration": checkpoint.configuration, "epochs": len(checkpoint.history),
            "frozen_probe": probe_composition(fitted, separate),
            "restoration": restorations(fitted, initial, fitting, (separate,), validation),
            "readout_removal": readout_ablations(fitted, initial, (separate,), validation),
            "receiving_geometry": receiving_geometry(fitted, initial, fitting[0]),
        })
    write_report(args.output, {"dataset": data.metadata, "runs": output})


if __name__ == "__main__":
    main()
