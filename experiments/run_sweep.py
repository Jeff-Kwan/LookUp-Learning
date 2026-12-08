"""Run paired one-epoch MNIST conditions in independent worker processes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
import platform
from time import perf_counter

from .mnist import Condition, add_data_arguments, prepare, run_condition, write_report

_WORKER_DATA = None
_WORKER_RUN = run_condition


def _initialize(data, run) -> None:
    global _WORKER_DATA, _WORKER_RUN
    _WORKER_DATA = data
    _WORKER_RUN = run


def _work(condition: Condition, model_path: Path | None) -> dict:
    if _WORKER_DATA is None:
        raise RuntimeError("worker received no packed data")
    return _WORKER_RUN(condition, _WORKER_DATA, model_path)


def run_sweep(conditions: tuple, data, workers: int, models_dir: Path | None, *, run=run_condition):
    """Execute paired starts on shared read-only packed inputs and propagate worker failures."""
    if workers < 1 or not conditions:
        raise ValueError("sweep requires positive workers and at least one condition")
    workers = min(workers, len(conditions), os.cpu_count() or 1)
    started = perf_counter()
    paths = [models_dir / f"{condition.name}.json" if models_dir is not None else None
             for condition in conditions]
    if workers == 1:
        method = "serial"
        runs = [run(condition, data, path) for condition, path in zip(conditions, paths, strict=True)]
    else:
        method = "fork" if "fork" in multiprocessing.get_all_start_methods() else "spawn"
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context(method),
            initializer=_initialize, initargs=(data, run),
        ) as pool:
            jobs = [pool.submit(_work, condition, path) for condition, path in zip(conditions, paths, strict=True)]
            runs = []
            for condition, job in zip(conditions, jobs, strict=True):
                try:
                    runs.append(job.result())
                except Exception as error:
                    raise RuntimeError(f"MNIST condition {condition.name} failed") from error
    return {
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "logical_cpus": os.cpu_count()},
        "dataset": data.metadata,
        "workers": workers,
        "process_start_method": method,
        "sweep_wall_seconds": perf_counter() - started,
        "summed_worker_cpu_seconds": sum(run["worker_cpu_seconds"] for run in runs),
        "summed_training_cpu_seconds": sum(run["training_cpu_seconds"] for run in runs),
        "runs": runs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--seed", type=int, action="append", help="paired initialization seed; repeat for multiple starts")
    parser.add_argument("--models-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = prepare(args.data_dir, batch_size=args.batch_size, split_seed=args.split_seed,
                   order_seed=args.order_seed, download=args.download)
    seeds = args.seed or [42]
    if len(set(seeds)) != len(seeds):
        parser.error("paired seeds must be distinct")
    conditions = tuple(
        Condition(f"{label}-{seed}", objective, threshold, model_seed=seed)
        for seed in seeds
        for label, objective, threshold in (
            ("multiclass-weak", "multiclass", None),
            ("multiclass-immediate", "multiclass", 1),
            ("one-vs-all-weak", "one_vs_all", None),
        )
    )
    result = run_sweep(conditions, data, args.workers, args.models_dir)
    write_report(args.output, result)
    for run in result["runs"]:
        print(f"{run['configuration']['name']} "
              f"validation={run['final_validation']['accuracy']:.4f} "
              f"train={run['final_train']['accuracy']:.4f} "
              f"updates={run['optimizer_updates']} train_wall={run['training_wall_seconds']:.2f}s")


if __name__ == "__main__":
    main()
