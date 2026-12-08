"""Read-only one- and two-bank analysis on validation and a fixed training probe."""

import argparse
from dataclasses import replace
from pathlib import Path

from lcl.learner import ArrayTrainer, prepare_batch

from .epoch_data import prepare_epochs
from .io import add_data_arguments, write_report
from .step122_checkpoint import load_checkpoint
from .step122_diagnostics import evaluate, representation, restore_identity
from .step122_learning import Condition, _prepared_window, build_for, trainer_for


def analyze(checkpoint, initial, holdout, validation):
    saved = load_checkpoint(checkpoint)
    condition = Condition(**saved.configuration)
    starting_model, geometry = build_for(condition, initial)
    initial_trainer = ArrayTrainer(starting_model)
    fitted = trainer_for(condition, saved.model, state=saved.state, adaptation=saved.adaptation)
    result = {
        "checkpoint": str(checkpoint), "configuration": saved.configuration, "epochs": len(saved.history),
        "construction": geometry, "representation": representation(fitted, holdout, reference_banks=initial_trainer.banks),
    }
    if condition.depth == 2:
        reference = initial_trainer.banks[1]
        for name, batches in (("validation", validation), ("fixed_training_probe", (holdout,))):
            row = restore_identity(fitted, starting_model, batches)
            for family, field in (("mixer", "mixer"), ("receiving", "activation")):
                restored = replace(fitted.banks[1], **{field: getattr(reference, field)})
                metrics = evaluate(fitted, batches, banks=(fitted.banks[0], restored))
                row[f"restored_initial_{family}_only"] = {
                    "accuracy": metrics["accuracy"], "count_ce": metrics["count_ce"], "raw_ce": metrics["raw_ce"],
                    "accuracy_drop": row["fitted"]["accuracy"] - metrics["accuracy"],
                    "count_ce_increase": metrics["count_ce"] - row["fitted"]["count_ce"],
                }
            result[name] = row
    else:
        result["validation"] = {"fitted": evaluate(fitted, validation)}
        result["fixed_training_probe"] = {"fitted": evaluate(fitted, (holdout,))}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--checkpoint", action="append", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    data = prepare_epochs(args.data_dir, batch_size=128, split_seed=42, order_seed=4201, epochs=1,
                          train_limit=2560, download=args.download)
    initial = _prepared_window(data.train[0], 0, 512)
    holdout = _prepared_window(data.train[0], 2048, 2560)
    validation = tuple(map(prepare_batch, data.validation))
    write_report(args.output, {
        "data": data.metadata, "fixed_training_probe": {"order_seed": 4201, "row_range_start_inclusive_end_exclusive": [2048, 2560]},
        "runs": [analyze(checkpoint, initial, holdout, validation) for checkpoint in args.checkpoint],
    })


if __name__ == "__main__":
    main()
