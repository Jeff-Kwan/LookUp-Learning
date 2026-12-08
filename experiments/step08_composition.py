"""One-epoch MNIST controls for majority credit, state and static dependencies."""

import argparse
from dataclasses import replace
from pathlib import Path

from .mnist import Condition, add_data_arguments, prepare, write_report
from .run_sweep import run_sweep


def _compose(name, depth, *, state="layered", routing="off", merge="consensus", width=128, oracle=False):
    return Condition(
        name, threshold=32, hidden_widths=(width,) * depth, arity=5, family="composition",
        state_pool=state, routing=routing, credit_merge=merge, study_diagnostics=True,
        communication_diagnostics=True, composition_diagnostics=True, exact_interventions=oracle,
    )


def _credit_control(name, merge):
    common = dict(
        threshold=32, credit_merge=merge, study_diagnostics=True,
        communication_diagnostics=True, composition_diagnostics=True, exact_interventions=True,
    )
    if name == "xor":
        return Condition(f"xor-{merge}", family="hidden", hidden_widths=(16,), encoding="xor", **common)
    return Condition(
        f"wide-{merge}", family="communication", radices=(5, 5, 4, 4, 2),
        stages=2, topology="independent", **common,
    )


def condition_catalog():
    conditions = [
        *(_compose(f"{name}-{merge}", depth, merge=merge, oracle=True)
          for name, depth in (("shallow", 2), ("deep", 4))
          for merge in ("consensus", "majority", "supermajority")),
        *(_credit_control(name, merge) for name in ("xor", "wide")
          for merge in ("consensus", "majority", "supermajority")),
        *(_compose(f"{state}{depth}-fixed", depth, state=state)
          for depth in (2, 4, 8) for state in ("body", "all")),
        _compose("layered8-fixed", 8),
        *(_compose(f"{state}4-{routing}", 4, state=state, routing=routing)
          for state in ("layered", "body", "all") for routing in ("frozen", "adaptive")),
        *(_compose(f"{state}4-{routing}-majority", 4, state=state, routing=routing, merge="majority")
          for state in ("layered", "body", "all") for routing in ("off", "frozen", "adaptive")),
        *(_compose(f"{state}4-{routing}-supermajority", 4, state=state, routing=routing, merge="supermajority")
          for state in ("body", "all") for routing in ("frozen", "adaptive")),
        _compose("layered4-budget", 4, width=178),
        _compose("all4-budget", 4, state="all", width=178),
    ]
    return {condition.name: condition for condition in conditions}


STAGES = {
    "credit": tuple(f"{name}-{merge}" for name in ("shallow", "deep", "xor", "wide")
                    for merge in ("consensus", "majority")),
    "state": ("body2-fixed", "all2-fixed", "body4-fixed", "all4-fixed"),
    "routing": ("layered4-frozen", "layered4-adaptive", "all4-frozen", "all4-adaptive", "layered4-budget"),
    "supermajority": (
        "shallow-supermajority", "deep-supermajority", "xor-supermajority", "wide-supermajority",
        "all4-frozen-supermajority", "all4-adaptive-supermajority",
        "body4-frozen-supermajority", "body4-adaptive-supermajority",
    ),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    selected = parser.add_mutually_exclusive_group(required=True)
    selected.add_argument("--stage", choices=STAGES)
    selected.add_argument("--condition", choices=condition_catalog(), action="append")
    parser.add_argument("--seed", type=int, action="append", help="repeat to add circuit seeds")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--validation-limit", type=int)
    parser.add_argument("--models-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.batch_size != 512:
        parser.error("Step 8 uses nominal batch size 512")
    catalog = condition_catalog()
    names = STAGES[args.stage] if args.stage else args.condition
    seeds = args.seed or [42]
    if len(set(seeds)) != len(seeds) or len(set(names)) != len(names):
        parser.error("circuit seeds and conditions must be distinct")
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
