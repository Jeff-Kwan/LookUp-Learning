"""Frozen interventions and direct supervision profiles before any Step 10.5 update."""

import argparse
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import process_time

from lrp.architecture import load_model
from lrp.dense_architecture import build_dense_classifier
from lrp.objectives import classification_scores, evaluate_predictions
from lrp.objectives105 import (
    OBJECTIVES, common_scores, direct_credit_diagnostics, direct_supervision, vote_credit_cases,
)
from lrp.program import forward

from .epoch_data import prepare_epochs
from .mnist import write_report


_DEFAULT_MODELS = (
    Path("experiments/results/step10-models/epoch1/threshold-frozen-42.json"),
    Path("experiments/results/step10-models/epoch1/threshold-mixer-normalized-42.json"),
    Path("experiments/results/step10-models/epoch1/threshold-activation-normalized-42.json"),
    Path("experiments/results/step10-models/epoch1/threshold-full-normalized-42.json"),
)


def _geometry() -> dict:
    cases = {
        "all_zero_tie": (0,) * 10,
        "nonzero_tie": (32,) * 10,
        "strongly_incorrect": (8, 115, 60, 31, 48, 19, 28, 16, 39, 20),
        "weakly_correct": (88, 83, 45, 32, 36, 35, 30, 47, 41, 18),
        "confident_correct": (128, 44, 35, 18, 19, 25, 31, 27, 10, 6),
        "multiple_strong_rivals": (61, 69, 69, 53, 36, 44, 69, 31, 36, 40),
        "margin_boundary": (90, 58, 58, 34, 33, 31, 27, 39, 21, 26),
    }
    result = {}
    for name, row in cases.items():
        scores = tuple((score,) for score in row)
        result[name] = {
            "class_scores": row,
            "true_class": 0,
            "losses": common_scores(scores, (0,)),
            "objectives": {},
        }
        for objective in OBJECTIVES:
            credit = vote_credit_cases(row, 0, objective=objective)
            result[name]["objectives"][objective] = {
                "by_class_current_zero_current_one": credit,
                "sum_over_classes_if_current_zero": sum(q[0] for q in credit),
                "sum_over_classes_if_current_one": sum(q[1] for q in credit),
                "actual_vote_profile": direct_credit_diagnostics(
                    scores, (0,), votes_per_class=128, objective=objective,
                ),
            }
    return result


def _frozen_report(model, inputs, labels) -> dict:
    size = len(labels)
    trace = forward(model.program, inputs, size)
    scores = classification_scores(model, trace, size)
    objective_reports = {}
    for objective in OBJECTIVES:
        profile = direct_credit_diagnostics(scores, labels, votes_per_class=model.votes_per_class, objective=objective)
        timings = []
        for _ in range(5):
            started = process_time()
            direct_supervision(model, trace, labels, size, scores=scores, objective=objective)
            timings.append(process_time() - started)
        objective_reports[objective] = {
            **profile,
            "median_direct_supervision_cpu_seconds": median(timings),
            "total_declared_vote_cases_per_example": 2 * model.classes,
            "actual_votes_per_example": len(model.program.outputs),
        }
    result = evaluate_predictions(
        scores, labels, votes_per_class=model.votes_per_class, objective="multiclass", margin=32,
    )
    return {
        "examples": size,
        "accuracy": result.correct / size,
        "tie_rate": result.ties / size,
        "mean_target_minus_strongest_rival": sum(result.margins) / size,
        "predicted_class_counts": [result.predictions.count(k) for k in range(model.classes)],
        "per_class_recall": [row[k] / sum(row) if sum(row) else None for k, row in enumerate(result.confusion)],
        "common_metrics": {name: value / size for name, value in common_scores(scores, labels).items()},
        "objectives": objective_reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    parser.add_argument("--model", action="append", type=Path, help="repeat to compare saved executables")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = prepare_epochs(
        args.data_dir, batch_size=512, split_seed=42, order_seed=4201, epochs=1,
        train_limit=512, validation_limit=1,
    )
    inputs, labels = data.train[0][0]
    started = build_dense_classifier(784, (32,), 10, 128, 42, activation="threshold")
    frozen = {"initial-threshold-full-42": {"kind": "initial", **_frozen_report(started, inputs, labels)}}
    for path in args.model or _DEFAULT_MODELS:
        model = load_model(path)
        frozen[path.stem] = {
            "kind": "saved",
            "model": str(path),
            "sha256": sha256(path.read_bytes()).hexdigest(),
            **_frozen_report(model, inputs, labels),
        }
    write_report(args.output, {
        "dataset": data.metadata,
        "measurement": "one fixed training minibatch, read-only on every executable",
        "constructed_score_geometries": _geometry(),
        "frozen_mnist": frozen,
    })


if __name__ == "__main__":
    main()
