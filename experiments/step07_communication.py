"""Controlled one-epoch MNIST trials for programmable communication."""

import argparse
from dataclasses import replace
from pathlib import Path

from .mnist import Condition, add_data_arguments, prepare, write_report
from .run_sweep import run_sweep

RADICES = (5, 5, 4, 4, 2)


def _sparse(name, arity, width, threshold=32, depth=2):
    return Condition(
        name, threshold=threshold, hidden_widths=(width,) * depth, arity=arity,
        study_diagnostics=True, communication_diagnostics=True,
    )


def _communication(
    name, topology, stages, *, radices=RADICES, reversible=False,
    initialization="random", retain=False, shuffle_inputs=False,
):
    return Condition(
        name, threshold=32, family="communication", radices=radices, stages=stages, topology=topology,
        reversible=reversible, initialization=initialization, retain=retain, shuffle_inputs=shuffle_inputs,
        study_diagnostics=True, communication_diagnostics=True,
    )


def _dense(name, thresholds=1, encoding="threshold", depth=1):
    return Condition(
        name, threshold=32, family="hidden", hidden_widths=(16, 8)[:depth],
        thresholds=thresholds, placement="central", encoding=encoding,
        study_diagnostics=True, communication_diagnostics=True,
    )


def condition_catalog():
    conditions = [
        _sparse("lut3-h32", 3, 512),
        _sparse("lut3-h128", 3, 512, 128),
        _sparse("lut4-h64", 4, 256, 64),
        _sparse("lut5-h8", 5, 128, 8),
        _sparse("lut5-h32", 5, 128),
        _sparse("lut5-h128", 5, 128, 128),
        _sparse("lut6-h16", 6, 64, 16),
        _sparse("lut6-h32", 6, 64),
        _sparse("lut5-wide", 5, 512),
        *(_communication(f"{topology}-s{stages}", topology, stages)
          for topology in ("independent", "grouped", "butterfly") for stages in (2, 5)),
        _communication("grouped-id-s2", "grouped", 2, initialization="identity"),
        _communication("anchored-s2", "independent", 2, retain=True),
        *(_communication(f"rev-{topology}-{initialization}-s2", topology, 2,
                         reversible=True, initialization=initialization)
          for topology in ("grouped", "butterfly") for initialization in ("random", "identity")),
        _communication("rev-butterfly-identity-s5", "butterfly", 5,
                       reversible=True, initialization="identity"),
        _dense("count-threshold1"),
        _dense("count-threshold9", 9),
        _dense("count-binary", encoding="binary"),
        _dense("count-gray", encoding="gray"),
        _dense("xor-mix", encoding="xor"),
        _dense("count-binary-d2", encoding="binary", depth=2),
        _dense("count-gray-d2", encoding="gray", depth=2),
        _communication("butterfly-s10", "butterfly", 10),
        _communication("butterfly-s2-shuffled", "butterfly", 2, shuffle_inputs=True),
        _communication("independent-w1000-s2", "independent", 2, radices=(5, 5, 4, 5, 2)),
        _communication("independent-w1000-s3", "independent", 3, radices=(5, 5, 4, 5, 2)),
        _communication("butterfly-w1000-s3", "butterfly", 3, radices=(5, 5, 4, 5, 2)),
        _sparse("lut5-three", 5, 128, depth=3),
        _sparse("lut5-four", 5, 128, depth=4),
        _sparse("lut5-four-budget", 5, 64, depth=4),
    ]
    return {condition.name: condition for condition in conditions}


STAGES = {
    "granularity": ("lut3-h32", "lut3-h128", "lut4-h64", "lut5-h8", "lut5-h32", "lut5-h128",
                    "lut6-h16", "lut6-h32", "lut5-wide"),
    "topology": tuple(f"{topology}-s{stages}" for stages in (2, 5)
                      for topology in ("independent", "grouped", "butterfly")),
    "preservation": ("grouped-id-s2", "anchored-s2", "rev-grouped-random-s2", "rev-grouped-identity-s2",
                     "rev-butterfly-random-s2", "rev-butterfly-identity-s2", "rev-butterfly-identity-s5"),
    "encoding": ("count-threshold1", "count-threshold9", "count-binary", "count-gray", "xor-mix"),
    "scaling": ("butterfly-s2-shuffled", "independent-w1000-s2", "independent-w1000-s3",
                "butterfly-w1000-s3", "lut5-three", "lut5-four", "lut5-four-budget"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    selected = parser.add_mutually_exclusive_group(required=True)
    selected.add_argument("--stage", choices=STAGES)
    selected.add_argument("--condition", choices=condition_catalog(), action="append")
    parser.add_argument("--seed", type=int, action="append", help="repeat for further circuit seeds")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--validation-limit", type=int)
    parser.add_argument("--models-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.batch_size != 512:
        parser.error("the Step 7 study uses nominal batch size 512")
    catalog = condition_catalog()
    names = STAGES[args.stage] if args.stage else args.condition
    seeds = args.seed or [42]
    if len(set(seeds)) != len(seeds) or len(set(names)) != len(names):
        parser.error("model seeds and conditions must be distinct")
    conditions = tuple(
        replace(catalog[name], name=f"{name}-{seed}", model_seed=seed)
        for seed in seeds for name in names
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
              f"cpu={run['training_cpu_seconds']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
