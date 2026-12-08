"""Run the prespecified Step 12.3 LCL learning panels."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
import multiprocessing
import os
from pathlib import Path
import platform
from time import perf_counter

_THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")
if __name__ == "__main__":
    for name in _THREADS:
        os.environ.setdefault(name, "1")

import numpy as np

from lcl.architecture import build_programmable_classifier
from lcl.learner import ArrayTrainer

from .epoch_data import prepare_epochs
from .io import add_data_arguments, write_report
from .step122_learning import Condition as BaseCondition, run, trainer_for


@dataclass(frozen=True)
class Condition(BaseCondition):
    eta: float = 1
    connectivity: str = "sequential"
    later: str = "identity"
    latent: str = "threshold"

    @property
    def rng_seed(self):
        return 122_000 + self.seed


def catalog():
    base = Condition("count-exact")
    two = replace(base, name="two-identity", depth=2)
    four = replace(base, name="four-identity", depth=4)
    raw_chain = replace(four, name="four-additive", backward="additive")
    cases = (
        base, replace(base, name="raw-exact", objective="raw"),
        replace(base, name="support2", threshold=2.0), replace(base, name="support8", threshold=8.0),
        replace(base, name="batch64", batch=64), replace(base, name="batch512", batch=512),
        replace(base, name="sign", policy="sign"), replace(base, name="runs", receiving="runs"),
        two, replace(two, name="latent-random", latent="random"),
        replace(two, name="latent-parity", latent="parity"), replace(two, name="two-random", later="random"),
        four, replace(four, name="four-random", later="random"), raw_chain,
        replace(raw_chain, name="four-accumulating", connectivity="accumulating"),
        replace(raw_chain, name="four-xor", connectivity="xor"),
        replace(raw_chain, name="four-count-additive", connectivity="count_additive"),
    )
    return {case.name: case for case in cases}


def build_for(condition, initial_batch):
    args = (784, (condition.width,) * condition.depth, 10, condition.seed)
    options = {
        "initialization": condition.later if condition.depth > 1 else "random",
        "identity_background": condition.latent,
        "later_receiving_init": "random" if condition.depth > 1 and condition.later == "random" else None,
    }
    if condition.connectivity != "sequential":
        options["connectivity"] = condition.connectivity
    if condition.receiving != "runs":
        return build_programmable_classifier(*args, **options, receiving_init=condition.receiving), {}
    # Use the fixed first 512 training images with the same initial mixer.
    frozen = ArrayTrainer(build_programmable_classifier(*args, **options)).forward(initial_batch[0])
    sigma = float(np.median(frozen.banks[0].counts.std(axis=0)))
    probability = 1 / max(1.0, 2 * sigma)
    return build_programmable_classifier(*args, **options, receiving_init="runs",
                                         transition_probability=probability), {
        "within_receiver_count_sigma_median": sigma, "transition_probability": probability,
    }


def _configure(schedules, kwargs):
    global _SCHEDULES, _OPTIONS
    _SCHEDULES, _OPTIONS = schedules, kwargs


def _work(case):
    from .step123_diagnostics import probe_graph
    return run(case, _SCHEDULES[case.batch], **_OPTIONS, builder=build_for, factory=trainer_for,
               objective_probe=probe_graph if case.connectivity != "sequential" else None,
               restore=case.depth == 2 and case.later == "identity")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--condition", choices=catalog(), action="append", required=True)
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--epochs", type=int, default=5, choices=(1, 5, 15))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--validation-limit", type=int)
    parser.add_argument("--checkpoints-dir", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--early-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-probes", action="store_true")
    args = parser.parse_args()
    seeds = args.seed or [42]
    if args.workers < 1 or len(set(seeds)) != len(seeds) or len(set(args.condition)) != len(args.condition):
        parser.error("provide distinct conditions and seeds and at least one worker")
    options = catalog()
    cases = tuple(replace(options[name], seed=seed, name=f"{name}-{seed}") for seed in seeds for name in args.condition)
    schedules = {
        size: prepare_epochs(args.data_dir, batch_size=size, split_seed=42, order_seed=4201, epochs=args.epochs,
                             download=args.download, train_limit=args.train_limit, validation_limit=args.validation_limit)
        for size in sorted({case.batch for case in cases})
    }
    params = dict(checkpoints=args.checkpoints_dir, models=args.models_dir, early=args.early_dir,
                  resume=args.resume, probes=not args.no_probes)
    workers = min(len(cases), args.workers)
    started = perf_counter()
    if workers == 1:
        _configure(schedules, params)
        runs = [_work(case) for case in cases]
    else:
        method = "fork" if "fork" in multiprocessing.get_all_start_methods() else "spawn"
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context(method),
                                 initializer=_configure, initargs=(schedules, params)) as pool:
            runs = list(pool.map(_work, cases))
    write_report(args.output, {
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "host": platform.platform(), "thread_limits": {key: os.environ.get(key) for key in _THREADS}},
        "workers": workers, "sweep_wall_seconds": perf_counter() - started,
        "datasets": {size: data.metadata for size, data in schedules.items()}, "runs": runs,
    })


if __name__ == "__main__":
    main()
