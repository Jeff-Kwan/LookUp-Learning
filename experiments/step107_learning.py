"""Run the fixed-protocol methodological consolidation comparisons."""

import argparse
from dataclasses import dataclass, replace
from functools import partial
import os
from pathlib import Path

_THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")
if __name__ == "__main__":
    for _var in _THREADS:
        os.environ.setdefault(_var, "1")

from lrp.dense_architecture import build_dense_classifier

from .epoch_data import prepare_epochs
from .mnist import add_data_arguments, write_report
from .run_sweep import run_sweep
from .step106_learning import ArrayCondition, _run


@dataclass(frozen=True)
class Condition(ArrayCondition):
    initialization: str = "random"
    composition: str = "sequential"


_DEPTHS = {"one": 1, "two": 2, "four": 4}


def catalog():
    cases = {}
    for letter, precision in (("f32", "float32"), ("f64", "float64")):
        for depth in _DEPTHS:
            for merge in ("bounded", "full"):
                for scheme in ("greedy", "ranked-prefix"):
                    name = f"{letter}-{depth}-{merge}-{scheme}"
                    cases[name] = Condition(name, "mixer", credit_merge=f"{merge}-normalized",
                                            instruction_update=scheme, shape=depth, representation=precision)
        for merge in ("bounded", "full"):
            for init, composition in (("identity", "sequential"), ("zero-correction", "residual"),
                                      ("random", "residual")):
                name = f"{letter}-four-{merge}-greedy-{composition}-{init}"
                cases[name] = Condition(name, "mixer", credit_merge=f"{merge}-normalized",
                                        instruction_update="greedy", shape="four", representation=precision,
                                        initialization=init, composition=composition)
    return cases


def build_for(condition):
    widths = (32,) * _DEPTHS[condition.shape]
    if condition.initialization == "random" and condition.composition == "sequential":
        return build_dense_classifier(784, widths, 10, 128, condition.seed, train_activation=False)
    from lrp.composition107 import build_composed_classifier

    return build_composed_classifier(784, widths, 10, 128, condition.seed,
                                     initialization=condition.initialization, composition=condition.composition)


def trainer_for(condition, model, *, state=None, fixed=False, pressure_policy="original"):
    if condition.composition == "residual":
        from lrp.composition107 import CompositionTrainer as Trainer
    else:
        from lrp.learning106 import ArrayTrainer as Trainer
    return Trainer(model, state=state, fixed=fixed, precision=condition.representation,
                   backward=condition.credit_merge.removesuffix("-normalized"),
                   allocation=condition.instruction_update, threshold=condition.threshold,
                   pressure_policy=pressure_policy)


STAGES = {
    "precision": ("f32-one-bounded-greedy", "f64-one-bounded-greedy", "f32-two-bounded-greedy", "f64-two-bounded-greedy"),
    "prefix": ("f32-one-bounded-greedy", "f32-one-bounded-ranked-prefix"),
    "depth": ("f32-two-bounded-greedy", "f32-two-full-greedy", "f32-four-bounded-greedy", "f32-four-full-greedy"),
    "initialization": ("f32-four-bounded-greedy", "f32-four-bounded-greedy-sequential-identity",
                       "f32-four-bounded-greedy-residual-random", "f32-four-bounded-greedy-residual-zero-correction"),
}


def main():
    import numpy as np
    from .step107_metrics import stage_metrics

    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--stage", choices=STAGES)
    choice.add_argument("--condition", action="append", choices=catalog())
    parser.add_argument("--seed", action="append", type=int)
    parser.add_argument("--epochs", type=int, choices=(1, 5), default=5)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--validation-limit", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checkpoints-dir", required=True, type=Path)
    parser.add_argument("--models-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if (args.batch_size, args.split_seed, args.order_seed) != (512, 42, 4201):
        parser.error("use the established batch size and data seeds")
    names, seeds = args.condition or STAGES[args.stage], args.seed or [42]
    if len(set(names)) != len(names) or len(set(seeds)) != len(seeds):
        parser.error("configuration names and seeds must be distinct")
    available = catalog()
    conditions = tuple(replace(available[name], seed=seed, name=f"{name}-{seed}") for seed in seeds for name in names)
    data = prepare_epochs(args.data_dir, batch_size=512, split_seed=42, order_seed=4201, epochs=args.epochs,
                          train_limit=args.train_limit, validation_limit=args.validation_limit, download=args.download)
    work = partial(_run, checkpoint_dir=args.checkpoints_dir, resume=args.resume, probes=True,
                   model_factory=build_for, trainer_factory=trainer_for, batch_diagnostic=stage_metrics)
    result = run_sweep(conditions, data, args.workers, args.models_dir, run=work)
    cpu_path = Path("/proc/cpuinfo")
    model = next((line.partition(":")[2].strip() for line in cpu_path.read_text().splitlines()
                  if line.startswith("model name")), "") if cpu_path.is_file() else ""
    result["environment"].update(cpu_model=model, numpy=np.__version__,
                                 numerical_libraries=np.__config__.show(mode="dicts").get("Build Dependencies", {}),
                                 thread_limits={key: os.getenv(key) for key in _THREADS})
    write_report(args.output, result)


if __name__ == "__main__":
    main()
