"""Run Step 12.4 on matched MNIST folds and training orders."""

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

from .epoch_data import prepare_epochs
from .io import add_data_arguments, write_report
from lcl.architecture import build_programmable_classifier

from .step122_learning import run, trainer_for as reference_trainer
from .step123_learning import Condition as ReferenceCondition, build_for as build_reference


@dataclass(frozen=True)
class Condition(ReferenceCondition):
    threshold: float = 2.0
    batch: int = 512
    basis: str = "point"


def catalog():
    base = Condition("shallow128")
    cases = [base, replace(base, name="shallow256", width=256), replace(base, name="shallow512", width=512)]
    cases += [replace(base, name=f"{basis}128", basis=basis)
              for basis in ("threshold", "hierarchical", "algebraic")]
    cases += [
        replace(base, name="persistent32", depth=4, width=32, connectivity="persistent", later="random",
                backward="additive"),
        replace(base, name="persistent128", depth=4, connectivity="persistent", later="random",
                backward="additive"),
        replace(base, name="sequential4", depth=4, backward="additive"),
        replace(base, name="xor4", depth=4, connectivity="xor", backward="additive"),
        replace(base, name="coupling4", depth=4, connectivity="coupling", backward="additive"),
    ]
    return {case.name: case for case in cases}


def build_for(case, initial_batch):
    if case.connectivity == "coupling":
        widths = (case.width, *((case.width // 2,) * (case.depth - 1)))
        model = build_programmable_classifier(784, widths, 10, case.seed,
                                              initialization="identity", connectivity="coupling")
        return model, {}
    return build_reference(case, initial_batch)


def trainer_for(case, model, *, state=None, adaptation=None):
    if case.basis == "point":
        return reference_trainer(case, model, state=state, adaptation=adaptation)
    from lcl.receiving_basis import BasisTrainer

    return BasisTrainer(model, basis=case.basis, state=state, objective=case.objective, backward=case.backward,
                        policy=case.policy, threshold=case.threshold, eta=case.eta, seed=case.rng_seed,
                        optimizer_state=adaptation, commitment=getattr(case, "commitment", "fixed"))


def run_case(case, data, *, factory=trainer_for, **options):
    from .step124_shallow import probe_update

    probes = {"update_probe": probe_update}
    if case.basis != "point":
        from .step124_basis_diagnostics import basis_representation, probe_basis_update

        probes.update(update_probe=probe_basis_update, representation_probe=basis_representation)
    if case.depth > 1:
        from .step124_composition import probe_composition

        probes.update(objective_probe=probe_composition, epoch_probe=probe_composition)
    return run(case, data, **options, builder=build_for, factory=factory, restore=False, **probes)


def _configure(schedules, kwargs):
    global _SCHEDULES, _OPTIONS
    _SCHEDULES, _OPTIONS = schedules, kwargs


def _work(case):
    return run_case(case, _SCHEDULES[case.batch], **_OPTIONS)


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
    presets = catalog()
    cases = tuple(replace(presets[name], seed=seed, name=f"{name}-{seed}")
                  for seed in seeds for name in args.condition)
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
                        "host": platform.platform(), "thread_limits": {name: os.environ.get(name) for name in _THREADS}},
        "workers": workers, "sweep_wall_seconds": perf_counter() - started,
        "datasets": {size: data.metadata for size, data in schedules.items()}, "runs": runs,
    })


if __name__ == "__main__":
    main()
