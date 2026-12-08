"""Parallel execution of independent conditions on shared prepared data."""

from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
import platform
from time import perf_counter


def _initialize(data, run):
    global _DATA, _RUN
    _DATA, _RUN = data, run


def _work(condition, model_path):
    return _RUN(condition, _DATA, model_path)


def run_sweep(conditions, data, workers, models_dir, *, run):
    if not conditions or workers < 1:
        raise ValueError("provide conditions and positive worker count")
    workers = min(workers, len(conditions), os.cpu_count() or 1)
    paths = [models_dir / f"{c.name}.json" for c in conditions]
    started = perf_counter()
    if workers == 1:
        method = "serial"
        rows = [run(c, data, path) for c, path in zip(conditions, paths, strict=True)]
    else:
        method = "fork" if "fork" in multiprocessing.get_all_start_methods() else "spawn"
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context(method),
                                 initializer=_initialize, initargs=(data, run)) as pool:
            rows = list(pool.map(_work, conditions, paths))
    return {
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "logical_cpus": os.cpu_count()},
        "dataset": data.metadata, "workers": workers, "process_start_method": method,
        "sweep_wall_seconds": perf_counter() - started,
        "summed_worker_cpu_seconds": sum(row["worker_cpu_seconds"] for row in rows),
        "summed_training_cpu_seconds": sum(row["training_cpu_seconds"] for row in rows),
        "runs": rows,
    }
