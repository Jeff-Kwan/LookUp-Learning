"""Restore learned dependencies and entire banks while freezing the fitted head."""

import argparse
from dataclasses import fields, replace
from pathlib import Path

import numpy as np

from lrp.behavior import direct_ce
from lrp.learner import prepare_batch

from .epoch_data import prepare_epochs
from .io import add_data_arguments, write_report
from .step11_learning import Condition, build_for, trainer_for
from .step11_metrics import evaluate
from .training_checkpoint import load_training_checkpoint


def structure(trainer, batch):
    inputs, labels = batch
    frozen = trainer.forward(inputs)
    direct = direct_ce(frozen.head.scores, labels, frozen.head.votes)
    fitting, _, _ = trainer.backward_credit(frozen, direct)
    return [
        {
            "sensitive_receiver_examples": int(np.count_nonzero((trace.d0 != 0) | (trace.d1 != 0))),
            "receiver_examples": int(q.size),
            "informative_receiver_examples": int(np.count_nonzero(q)),
            "informative_insensitive_examples": int(np.count_nonzero(
                (q != 0) & (trace.d0 == 0) & (trace.d1 == 0)
            )),
            "available_disagreement": np.maximum(-q * (2 * trace.outputs.astype(np.int8) - 1), 0).sum().item(),
            "absolute_evidence": np.abs(q).sum().item(),
        }
        for trace, q in zip(frozen.banks, fitting, strict=True)
    ]


def interventions(original, final):
    old_dependency = original.mixer[:, :, 0] != original.mixer[:, :, 1]
    new_dependency = final.mixer[:, :, 0] != final.mixer[:, :, 1]
    gained = new_dependency & ~old_dependency
    removed = old_dependency & ~new_dependency
    return {
        "new_dependencies": replace(final, mixer=np.where(gained[:, :, None], original.mixer, final.mixer)),
        "lost_dependencies": replace(final, mixer=np.where(removed[:, :, None], original.mixer, final.mixer)),
        "mixer": replace(final, mixer=original.mixer),
        "thresholds": replace(final, activation=original.activation),
        "whole_bank": replace(final, mixer=original.mixer, activation=original.activation),
    }


def executable_change(trainer, batches, states, references):
    permutations = [trainer.forward(inputs, banks=states) for inputs, _ in batches]
    compared = [(getattr(a, "effective_banks", tuple(bank.outputs for bank in a.banks)),
                 getattr(b, "effective_banks", tuple(bank.outputs for bank in b.banks)))
                for a, b in zip(permutations, references, strict=True)]
    return {
        "changed_votes": sum(int(np.count_nonzero(a.head.votes != b.head.votes))
                             for a, b in zip(permutations, references, strict=True)),
        "changed_scores": sum(int(np.count_nonzero(a.head.scores != b.head.scores))
                              for a, b in zip(permutations, references, strict=True)),
        "changed_bank_outputs": [
            sum(int(np.count_nonzero(a[i] != b[i])) for a, b in compared) for i in range(len(states))
        ],
    }


def assess(path, data, probe, validation):
    saved = load_training_checkpoint(path, dataset=data)
    condition = Condition(**{field.name: saved.configuration[field.name] for field in fields(Condition)})
    initial = trainer_for(condition, build_for(condition))
    trainer = trainer_for(condition, saved.model, saved.state)
    baseline_model, baseline_memory = trainer.snapshot()
    baseline = evaluate(trainer, validation)
    references = tuple(trainer.forward(inputs) for inputs, _ in validation)
    rows = []
    for i, (original, final) in enumerate(zip(initial.banks, trainer.banks, strict=True)):
        for scope, restored in interventions(original, final).items():
            altered = list(trainer.banks)
            altered[i] = restored
            result = evaluate(trainer, validation, banks=altered)
            rows.append({
                "bank": i + 1, "scope": scope, "validation": result,
                "mixer_bits_restored": int(np.count_nonzero(restored.mixer != final.mixer)),
                "activation_entries_restored": int(np.count_nonzero(restored.activation != final.activation)),
                "delta_validation_ce": result["mean_cross_entropy"] - baseline["mean_cross_entropy"],
                "delta_validation_accuracy": result["accuracy"] - baseline["accuracy"],
                **executable_change(trainer, validation, altered, references),
            })
    model, memory = trainer.snapshot()
    if model != baseline_model or memory.fingerprint() != baseline_memory.fingerprint():
        raise AssertionError("a restoration changed the fitted executable or its pressure")
    return {
        "checkpoint": str(path), "configuration": saved.configuration, "epochs": saved.completed_epochs,
        "initial_credit": structure(initial, probe), "trained_credit": structure(trainer, probe),
        "baseline_validation": baseline, "restorations": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--checkpoint", action="append", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    data = prepare_epochs(args.data_dir, batch_size=512, split_seed=42, order_seed=4201,
                          epochs=5, download=args.download)
    probe = prepare_batch(data.train[0][0])
    validation = tuple(map(prepare_batch, data.validation))
    write_report(args.output, {
        "dataset": data.metadata,
        "assays": [assess(path, data.metadata, probe, validation) for path in args.checkpoint],
    })


if __name__ == "__main__":
    main()
