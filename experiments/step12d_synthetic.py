"""Run signed recycling and prospective inertia on the exact synthetic domains."""

import argparse
import os
from pathlib import Path
from time import process_time

if __name__ == "__main__":
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ.setdefault(variable, "1")

import numpy as np

from lcl.plasticity import Plasticity, PlasticityConfig

from .io import write_report
from .step126_geometry import packed_scores
from .step126_learning import class_probabilities, evaluate
from .step126_redundancy import numerical_floor
from .step126_tasks import tasks
from .step12d_learning import Observations, readiness_bins


def run(task, destination, *, updates=300, config=None):
    config = config or PlasticityConfig()
    learner = Plasticity(task.inputs.shape[1], 2, config)
    bins = readiness_bins(config)
    scores = np.zeros((len(task.inputs), 2), dtype=np.int64)
    initial = evaluate(scores, task.targets)
    history = []
    clock = process_time()
    for number in range(1, updates + 1):
        event = learner.step(task.inputs, scores, task.targets)
        scores += event.delta
        observation = Observations(bins)
        observation.record(event)
        row = {"update": number, "width": len(learner.active), "full": evaluate(scores, task.targets),
               "lut_bits": learner.committed_lut_bits, "retirement_fates": learner.retirement_fates(),
               "activity": observation.payload(), "cpu_seconds": process_time() - clock}
        history.append(row)
        if number in (1, 5, 10, 100, updates):
            print(task.name, number, row["width"], row["full"], flush=True)
        if number == 10 and min(h["full"]["count_ce"] for h in history) >= initial["count_ce"] - 1e-6:
            break

    program = learner.program()
    reference = packed_scores(program.to_model(), task.inputs)[1] if program.width else np.zeros_like(scores)
    np.testing.assert_array_equal(scores, reference)
    probabilities = class_probabilities(scores)
    if task.soft:
        floor = numerical_floor(task, program.width)
        detail = {"encoding_rmse_floor": floor["encoding_only_minimum_rmse"],
                  "probability_range": [float(probabilities[:, 1].min()), float(probabilities[:, 1].max())]}
    else:
        detail = {"by_count": [
            {"count": i, "mean_class_one_probability": float(probabilities[task.inputs.sum(axis=1) == i, 1].mean())}
            for i in range(task.inputs.shape[1] + 1)
        ], "class_recall": [float((scores.argmax(axis=1)[task.targets == i] == i).mean()) for i in range(2)]}
    result = {"task": task.specification(), "configuration": config.checkpoint_settings(), "requested_updates": updates,
              "observation": "complete domain per update", "readiness_bins": bins,
              "initial": initial, "history": history, "detail": detail,
              "scores": scores.tolist(), "state": learner.payload(), "score_audit": len(scores)}
    write_report(destination / f"{task.name}-s{config.seed}.json.gz", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=tuple(tasks()), action="append")
    parser.add_argument("--updates", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fixed-threshold", action="store_true")
    parser.add_argument("--receiving-entries", type=int,
                        help="CountQuant receiving LUT resolution (default: one entry per raw count)")
    parser.add_argument("--surrogate-mixer-credit", nargs="?", const="adaptive", choices=("adaptive", "narrow"),
                        help="use adaptive slopes or a narrow band around LUT transitions")
    parser.add_argument("--surrogate-radius", type=int, default=2,
                        help="counts on each side of a narrow surrogate boundary (default: %(default)s)")
    parser.add_argument("--retirement-budget-bits", type=int)
    parser.add_argument("--budget-admission-offset", action="store_true")
    parser.add_argument("--bit-decay-factor", type=float, default=PlasticityConfig().bit_decay_factor,
                        help="fraction of previous bit readiness retained (default: %(default)s)")
    parser.add_argument("--module-decay-factor", type=float,
                        help="fraction of previous module readiness retained (default: 0.99 for additive, 1.0 for tanh)")
    parser.add_argument("--tanh-scale", type=float)
    parser.add_argument("--destination", type=Path, default=Path("artifacts/step12d-unified-synthetic"))
    args = parser.parse_args()
    if args.updates < 1:
        parser.error("updates must be positive")
    try:
        config = PlasticityConfig(seed=args.seed, fixed_threshold=args.fixed_threshold,
                                  retirement_budget_bits=args.retirement_budget_bits,
                                  budget_admission_offset=args.budget_admission_offset,
                                  bit_decay_factor=args.bit_decay_factor, module_decay_factor=args.module_decay_factor,
                                  tanh_scale=args.tanh_scale,
                                  receiving_entries=args.receiving_entries,
                                  surrogate_mixer_credit=args.surrogate_mixer_credit,
                                  surrogate_radius=args.surrogate_radius)
    except ValueError as error:
        parser.error(str(error))
    for name in args.task or tasks():
        run(tasks()[name], args.destination, updates=args.updates, config=config)


if __name__ == "__main__":
    main()
