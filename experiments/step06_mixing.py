"""One-epoch MNIST comparisons of arity, dense mixing, and score encodings."""

import argparse
from dataclasses import replace
from pathlib import Path

from .mnist import Condition, add_data_arguments, prepare, write_report
from .run_sweep import run_sweep


def _sparse(name, arity, width):
    return Condition(name, threshold=32, hidden_widths=(width, width), arity=arity, study_diagnostics=True)


def _direct(arity):
    return Condition(
        f"direct-lut{arity}", threshold=32, hidden_widths=(), family="direct", arity=arity,
        study_diagnostics=True,
    )


def _hidden(name, widths, thresholds, placement="central", arity=3):
    return Condition(
        name, threshold=32, hidden_widths=widths, family="hidden", arity=arity,
        thresholds=thresholds, placement=placement, study_diagnostics=True,
    )


def condition_catalog():
    """Keep comparison designs and stable condition identifiers together."""
    conditions = [
        *(_sparse(f"sparse-lut{arity}-512", arity, 512) for arity in (3, 4, 5, 6)),
        *(_sparse(f"sparse-lut{arity}-budget", arity, width)
          for arity, width in ((4, 256), (5, 128), (6, 64))),
        _sparse("sparse-lut3-2090", 3, 2090),
        *(_direct(arity) for arity in (1, 2, 3)),
        _hidden("hidden-q1", (16,), 1, "midpoint"),
        _hidden("hidden-q4", (16,), 4),
        _hidden("hidden-q8", (16,), 8),
        _hidden("hidden-q4-wide", (16,), 4, "midpoint"),
        _hidden("composed-q1", (16, 8), 1, "midpoint"),
        _hidden("composed-q4", (16, 8), 4),
        _hidden("composed-q8", (16, 8), 8),
    ]
    return {condition.name: condition for condition in conditions}


STAGES = {
    "sparse": (
        "sparse-lut3-512", "sparse-lut4-budget", "sparse-lut5-budget", "sparse-lut6-budget",
        "sparse-lut4-512", "sparse-lut5-512", "sparse-lut6-512",
    ),
    "direct": ("direct-lut1", "direct-lut2", "direct-lut3"),
    "hidden": ("hidden-q1", "hidden-q4", "hidden-q8", "hidden-q4-wide", "sparse-lut3-2090"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--stage", choices=STAGES)
    parser.add_argument("--condition", action="append", choices=condition_catalog(), help="repeat to select conditions")
    parser.add_argument("--seed", type=int, action="append", help="repeat to run additional model seeds")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--validation-limit", type=int)
    parser.add_argument("--models-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.stage) == bool(args.condition):
        parser.error("choose one stage or one or more named conditions")
    if args.batch_size != 512:
        parser.error("the Step 6 study uses a nominal batch size of 512")
    selections = STAGES[args.stage] if args.stage else args.condition
    seeds = args.seed or [42]
    if len(set(seeds)) != len(seeds) or len(set(selections)) != len(selections):
        parser.error("model seeds and conditions must be distinct")
    catalog = condition_catalog()
    conditions = tuple(
        replace(catalog[name], name=f"{name}-{seed}", model_seed=seed)
        for seed in seeds for name in selections
    )
    data = prepare(
        args.data_dir, batch_size=args.batch_size, split_seed=args.split_seed, order_seed=args.order_seed,
        download=args.download, train_limit=args.train_limit, validation_limit=args.validation_limit,
    )
    results = run_sweep(conditions, data, args.workers, args.models_dir)
    write_report(args.output, results)
    for run in results["runs"]:
        print(f"{run['configuration']['name']} train={run['final_train']['accuracy']:.2%} "
              f"validation={run['final_validation']['accuracy']:.2%} "
              f"updates={run['optimizer_updates']} train_cpu={run['training_cpu_seconds']:.2f}s")


if __name__ == "__main__":
    main()
