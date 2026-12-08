"""One-epoch controls for graded credit, coherent instructions, and bank access."""

import argparse
from dataclasses import replace
from pathlib import Path

from .mnist import Condition, add_data_arguments, prepare, write_report
from .run_sweep import run_sweep

CREDIT = ("consensus", "signed-sign", "signed-raw", "signed-normalized", "local-normalized")


def _condition(name, depth, *, state="layered", merge="consensus",
               routing="off", optimizer="independent", policy="signals"):
    return Condition(
        name, threshold=32, hidden_widths=(128,) * depth, family="composition", arity=5,
        study_diagnostics=True, communication_diagnostics=True, credit_merge=merge,
        state_pool=state, routing=routing, route_ports="first" if routing != "off" else "all",
        instruction_update=optimizer, operand_policy=policy, coherence_diagnostics=True,
    )


def condition_catalog():
    conditions = [
        *(_condition(f"{name}-{merge}", depth, state=state, merge=merge)
          for name, depth, state in (("shallow", 2, "layered"), ("deep", 4, "layered"), ("body4", 4, "body"))
          for merge in CREDIT),
        _condition("body8-consensus", 8, state="body"),
        _condition("body4-frozen-consensus", 4, state="body", routing="frozen"),
        _condition("body4-invalidate-consensus", 4, state="body", routing="adaptive", optimizer="invalidate"),
        *(_condition(f"body4-{optimizer}-{merge}", 4, state="body", merge=merge,
                     routing="adaptive", optimizer=optimizer)
          for merge in ("consensus", "signed-normalized")
          for optimizer in ("independent", "coherent")),
        _condition("body4-banks", 4, state="body", policy="banks"),
        _condition("body8-banks", 8, state="body", policy="banks"),
        _condition("body4-banks-coherent", 4, state="body", policy="banks", routing="adaptive", optimizer="coherent"),
    ]
    return {condition.name: condition for condition in conditions}


STAGES = {
    "credit": tuple(f"{name}-{merge}" for name in ("shallow", "deep", "body4") for merge in CREDIT),
    "coherent": tuple(f"body4-{name}-consensus" for name in ("frozen", "independent", "coherent", "invalidate")),
    "access": ("body4-banks", "body8-consensus", "body8-banks", "body4-banks-coherent"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--stage", choices=STAGES)
    selection.add_argument("--condition", choices=condition_catalog(), action="append")
    parser.add_argument("--seed", type=int, action="append", help="repeat to add circuit seeds")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--validation-limit", type=int)
    parser.add_argument("--models-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.batch_size != 512:
        parser.error("Step 9 uses nominal batch size 512")
    names = STAGES[args.stage] if args.stage else args.condition
    seeds = args.seed or [42]
    if len(set(seeds)) != len(seeds) or len(set(names)) != len(names):
        parser.error("circuit seeds and conditions must be distinct")
    catalog = condition_catalog()
    conditions = tuple(
        replace(catalog[name], name=f"{name}-{seed}", model_seed=seed) for seed in seeds for name in names
    )
    data = prepare(
        args.data_dir, batch_size=args.batch_size, split_seed=args.split_seed, order_seed=args.order_seed,
        download=args.download, train_limit=args.train_limit, validation_limit=args.validation_limit,
    )
    result = run_sweep(conditions, data, args.workers, args.models_dir)
    write_report(args.output, result)
    for run in result["runs"]:
        print(f"{run['configuration']['name']} train={run['final_train']['accuracy']:.2%} "
              f"validation={run['final_validation']['accuracy']:.2%} "
              f"cpu={run['training_cpu_seconds']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
