"""Read-only sensitivity, exact forced-signal, and trained-stage restoration assay."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from lrp.composition107 import CompositionTrainer
from lrp.credit import _local_sensitivities
from lrp.credit106 import direct_ce
from lrp.kernels106 import unpack_columns
from lrp.learning106 import prepare_batch

from .epoch_data import prepare_epochs
from .mnist import write_report
from .step106_metrics import loss_vector, scores_report
from .step107_learning import build_for, catalog
from .training_checkpoint import load_training_checkpoint


def _hidden_signals(trainer):
    depth = len(trainer.banks)
    n_inputs = trainer.model.program.n_inputs
    for i in range(depth):
        width = len(trainer.banks[i].mixer)
        start = n_inputs + trainer._bank_starts[i]
        yield f"dense_{i + 1}", slice(start, start + width)
        if trainer._residual_banks[i]:
            yield f"xor_{i + 1}", slice(start + width, start + 2 * width)


def _merge_diagnostics(program, frozen, direct, backward):
    """Reuse the packed local sensitivities in an independent FP64 reverse pass."""
    packed = frozen.packed()
    size, signals = len(direct), len(packed)
    mask = (1 << size) - 1
    raw = np.zeros((signals, size), dtype=np.float64)
    mass = np.zeros((signals, size), dtype=np.int64)
    fit = np.zeros_like(raw)
    absolute = np.zeros_like(raw)
    sensitive = np.zeros_like(mass)
    signed = np.zeros_like(mass)
    unsupported = np.zeros_like(mass)
    silent = np.zeros_like(mass)
    raw[list(program.outputs)] = direct.T
    mass[list(program.outputs)] = 1
    first = program.n_inputs
    cache = {}
    for signal in range(signals - 1, first - 1, -1):
        fit[signal] = np.divide(raw[signal], mass[signal], out=fit[signal], where=mass[signal] != 0)
        outgoing = fit[signal] if backward == "bounded" else raw[signal]
        for source, negative, positive in _local_sensitivities(
            program.cells[signal - first], packed, packed[signal], mask, cache, first,
        ):
            if source < first or not (negative or positive):
                continue
            minus, plus = unpack_columns((negative, positive), size).T
            direction = plus.astype(np.int8) - minus.astype(np.int8)
            active = direction != 0
            raw[source] += direction * outgoing
            absolute[source] += active * np.abs(outgoing)
            mass[source] += active if backward == "bounded" else active * mass[signal]
            sensitive[source] += active
            signed[source] += direction
            unsupported[source] += active & (mass[signal] == 0)
            silent[source] += active & (fit[signal] == 0) & (mass[signal] != 0)
    return raw, mass, fit, absolute, sensitive, signed, unsupported, silent


def _directions(trainer, inputs, labels, indices, weights):
    """Measure the isolated loss difference of forcing an entire signal column."""
    effects, changes = [], []
    for signal in indices:
        zero = trainer.forward(inputs, force=(int(signal), 0))
        one = trainer.forward(inputs, force=(int(signal), 1))
        effects.append(32 * (loss_vector(zero.head.scores, labels) - loss_vector(one.head.scores, labels)))
        changes.append(int(np.count_nonzero(zero.head.votes ^ one.head.votes)))
    exact = np.asarray(effects)
    estimated = weights[indices]
    present = np.abs(exact) > 1e-12
    proposed = np.abs(estimated) > 1e-12
    return {
        "signal_indices": indices.tolist(),
        "positions": exact.size,
        "exact_nonzero": int(present.sum()),
        "estimated_nonzero": int(proposed.sum()),
        "both_nonzero_equal_direction": int(np.count_nonzero(present & proposed & (exact * estimated > 0))),
        "both_nonzero_opposite_direction": int(np.count_nonzero(present & proposed & (exact * estimated < 0))),
        "estimated_silent_when_exact_nonzero": int(np.count_nonzero(present & ~proposed)),
        "estimated_nonzero_when_exact_silent": int(np.count_nonzero(~present & proposed)),
        "mean_absolute_exact_gain": float(np.abs(exact).mean()),
        "mean_absolute_fitting_wish": float(np.abs(estimated).mean()),
        "mean_head_vote_perturbations_per_signal": float(np.mean(changes)),
    }


def _summary(trainer, probe, samples_per_stage):
    inputs, labels = probe
    frozen = trainer.forward(inputs)
    direct = direct_ce(frozen.head.scores, labels, frozen.head.votes, fixed=False, dtype=np.float64)
    raw, mass, fit, absolute, sensitive, signed, unsupported, silent = _merge_diagnostics(
        trainer.model.program, frozen, direct, trainer.backward,
    )
    stages = {}
    for name, window in _hidden_signals(trainer):
        values, support = fit[window], mass[window]
        before = float(absolute[window].sum())
        after = float(np.abs(raw[window]).sum())
        sample = np.linspace(window.start, window.stop - 1,
                             min(samples_per_stage, window.stop - window.start), dtype=np.intp)
        stages[name] = {
            "backward_credit_nonzero_fraction": np.count_nonzero(values) / values.size,
            "mean_absolute_fitted_credit": float(np.abs(values).mean()),
            "mean_signed_fitted_credit": float(values.mean()),
            "zero_merge_mass_positions": int(np.count_nonzero(support == 0)),
            "mean_merge_mass": float(support.mean()),
            "max_merge_mass": int(support.max()),
            "sensitive_consumer_positions": int(sensitive[window].sum()),
            "positive_sensitivity_positions": int(((sensitive[window] + signed[window]) // 2).sum()),
            "negative_sensitivity_positions": int(((sensitive[window] - signed[window]) // 2).sum()),
            "positions_without_sensitive_consumers": int(np.count_nonzero(sensitive[window] == 0)),
            "sensitive_consumers_without_merge_support": int(unsupported[window].sum()),
            "sensitive_consumers_with_supported_zero_fit": int(silent[window].sum()),
            "cancelled_fraction_of_incoming_absolute_evidence": max(0., 1 - after / before) if before else 0.,
            "source_positions_with_complete_cancellation": int(np.count_nonzero(
                (absolute[window] > 1e-12) & (np.abs(raw[window]) <= 1e-12),
            )),
            "exact_forward_interventions": _directions(trainer, inputs, labels, sample, fit),
        }
    for index, (bank, values) in enumerate(zip(frozen.banks, frozen.effective_banks, strict=True), 1):
        frequencies = values.mean(axis=0)
        varied = frequencies[(frequencies > 0) & (frequencies < 1)]
        entropy = -(varied * np.log2(varied) + (1 - varied) * np.log2(1 - varied)).sum()
        stages[f"dense_{index}"]["representation"] = {
            "effective_distinct_rows": len(np.unique(values, axis=0)),
            "effective_constant_features": int(values.shape[1] - len(varied)),
            "effective_mean_bit_entropy": float(entropy / values.shape[1]),
            "raw_constant_receivers": int(np.count_nonzero(np.all(bank.outputs == bank.outputs[0], axis=0))),
            "active_unary_dependencies": int(np.count_nonzero(bank.u0 != bank.u1)),
            "activation_boundary_visits": float(np.mean((bank.d0 != 0) | (bank.d1 != 0))),
            "effective_fraction_equal_incoming": float(np.mean(values == bank.inputs))
            if values.shape == bank.inputs.shape else None,
        }
    native_direct = direct_ce(frozen.head.scores, labels, frozen.head.votes, fixed=False, dtype=trainer.dtype)
    native_fit, _, _ = trainer.backward_credit(frozen, native_direct)
    errors = [float(np.abs(weights.T - fit[window]).max())
              for (_, window), weights in zip(
                  ((name, window) for name, window in _hidden_signals(trainer) if name.startswith("dense_")),
                  native_fit, strict=True)]
    return {"stages": stages, "native_fitting_max_abs_error_by_dense_bank": errors}


def _validation(trainer, validation, banks=None):
    heads = [trainer.forward(inputs, banks=banks).head for inputs, _ in validation]
    return np.concatenate([head.scores for head in heads]), np.concatenate([head.votes for head in heads])


def _restorations(trainer, initial, validation):
    unchanged, baseline_votes = _validation(trainer, validation)
    labels = np.concatenate([labels for _, labels in validation])
    baseline = scores_report(unchanged, labels)
    result = {}
    groups = [[index] for index in range(1, len(trainer.banks))]
    if len(groups) > 1:
        groups.append(list(range(1, len(trainer.banks))))
    for group in groups:
        restored = list(trainer.banks)
        entries = active_new = active_removed = 0
        for index in group:
            old, trained = initial.banks[index], restored[index]
            active0 = old.mixer[:, :, 0] != old.mixer[:, :, 1]
            active1 = trained.mixer[:, :, 0] != trained.mixer[:, :, 1]
            active_new += int(np.count_nonzero(active1 & ~active0))
            active_removed += int(np.count_nonzero(active0 & ~active1))
            entries += int(np.count_nonzero(old.mixer != trained.mixer))
            restored[index] = replace(trained, mixer=old.mixer, activation=old.activation)
        scores, restored_votes = _validation(trainer, validation, restored)
        metrics = scores_report(scores, labels)
        result["+".join(str(index + 1) for index in group)] = {
            "examples": len(labels), "restored_mixer_entries": entries,
            "trained_new_dependencies": active_new, "trained_removed_dependencies": active_removed,
            "baseline_accuracy": baseline["accuracy"], "restored_accuracy": metrics["accuracy"],
            "baseline_cross_entropy": baseline["mean_cross_entropy"],
            "restored_cross_entropy": metrics["mean_cross_entropy"],
            "changed_predictions": int(np.count_nonzero(scores.argmax(axis=1) != unchanged.argmax(axis=1))),
            "mean_absolute_class_score_change": float(np.abs(scores - unchanged).mean()),
            "output_vote_perturbation_fraction": float(np.mean(baseline_votes != restored_votes)),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    parser.add_argument("--initial", choices=catalog(), action="append", default=[])
    parser.add_argument("--checkpoint", type=Path, action="append", default=[])
    parser.add_argument("--samples-per-stage", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.samples_per_stage < 1 or not (args.initial or args.checkpoint):
        parser.error("supply an initial model or a checkpoint and at least one sample per stage")
    data = prepare_epochs(args.data_dir, batch_size=512, split_seed=42, order_seed=4201,
                          epochs=1, train_limit=512)
    probe = prepare_batch(data.train[0][0])
    validation = tuple(map(prepare_batch, data.validation))
    cases = []
    for name in args.initial:
        condition = catalog()[name]
        cases.append((None, condition, build_for(condition), None, 0))
    for path in args.checkpoint:
        stored = load_training_checkpoint(path)
        seed = stored.configuration["seed"]
        name = stored.configuration["name"].removesuffix(f"-{seed}")
        condition = replace(catalog()[name], seed=seed, name=stored.configuration["name"])
        cases.append((str(path), condition, stored.model, stored.state, stored.completed_epochs))
    rows = []
    for source, condition, model, state, epochs in cases:
        options = dict(fixed=False, precision=condition.representation,
                       backward=condition.credit_merge.removesuffix("-normalized"))
        original = CompositionTrainer(build_for(condition), **options)
        trainer = CompositionTrainer(model, state=state, **options)
        before = trainer.snapshot()
        record = _summary(trainer, probe, args.samples_per_stage)
        if state is not None:
            record["restorations"] = _restorations(trainer, original, validation)
        if trainer.snapshot() != before:
            raise AssertionError("diagnostic changed optimizer state")
        rows.append({"name": condition.name, "checkpoint": source, "configuration": asdict(condition),
                     "completed_epochs": epochs, **record})
    write_report(args.output, {"dataset": data.metadata, "probe_examples": len(probe[1]),
                              "sampled_signals_per_stage": args.samples_per_stage,
                              "threshold_for_diagnostic_sign": 1e-12, "cases": rows})


if __name__ == "__main__":
    main()
