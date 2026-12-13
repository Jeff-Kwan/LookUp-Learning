"""Profile real MNIST training steps through the Unified Deep LCL learner."""

import argparse
from copy import deepcopy
from dataclasses import replace
import cProfile
from functools import partial
from itertools import count, islice
import os
from pathlib import Path
import pstats
import resource
from time import perf_counter, process_time

import numpy as np

from lcl.unified import DEFAULT_UD_LCL_CONFIG, DEFAULT_UD_LCL_DEPTH, UnifiedPlasticity

from .epoch_data import BATCH, DEFAULT_DATA_DIR, Data
from .io import write_report
from .training import add_module_penalty_argument, update_workers


def training_batches(data):
    """Follow the training runner's deterministic order, including the last short batch."""
    for epoch in count(1):
        order = data.order(epoch)
        for first in range(0, len(order), BATCH):
            rows = order[first:first + BATCH]
            yield data.train[rows], data.targets[rows]


def bank_widths(learner):
    return [len(bank.mixer) for bank in learner.network.banks]


def measure_steps(learner, batches, *, executor=None):
    step = learner.step if executor is None else partial(learner.step, executor=executor)
    rows = []
    for inputs, labels in batches:
        width_before = bank_widths(learner)
        start_wall, start_cpu = perf_counter(), process_time()
        events, _, phases, _, _ = step(inputs, labels)
        elapsed_cpu = process_time() - start_cpu
        elapsed_wall = perf_counter() - start_wall
        rows.append(dict(examples=len(labels), wall_ms=elapsed_wall * 1000, cpu_ms=elapsed_cpu * 1000,
                         phase_cpu_ms={name: elapsed * 1000 for name, elapsed in phases.items()},
                         widths_before=width_before, widths_after=bank_widths(learner),
                         admissions=sum(len(event.added) for event in events),
                         retirements=sum(len(event.removed) for event in events),
                         refinements=sum(len(event.refinements) for event in events)))
    return rows


def summarize(rows):
    total_cpu = sum(row["cpu_ms"] for row in rows)
    phases = {}
    for name in rows[0]["phase_cpu_ms"]:
        times = [row["phase_cpu_ms"][name] for row in rows]
        phases[name] = dict(mean_ms=float(np.mean(times)), median_ms=float(np.median(times)),
                            share_of_total_cpu=sum(times) / total_cpu)
    wall = [row["wall_ms"] for row in rows]
    examples = sum(row["examples"] for row in rows)
    return dict(wall_ms=dict(mean=float(np.mean(wall)), median=float(np.median(wall)),
                             p95=float(np.percentile(wall, 95))),
                mean_cpu_ms=total_cpu / len(rows), phase_cpu=phases,
                examples_per_second=examples * 1000 / sum(wall),
                cpu_us_per_example=total_cpu * 1000 / examples)


def profile_calls(learner, batches):
    profiler = cProfile.Profile()
    with profiler:
        for inputs, labels in batches:
            learner.step(inputs, labels)
    stats = pstats.Stats(profiler).strip_dirs()
    rows = []
    for (file, line, function), (primitive, calls, own, cumulative, _) in stats.stats.items():
        rows.append(dict(function=function, file=file, line=line, calls=calls, primitive_calls=primitive,
                         self_ms_per_step=1000 * own / len(batches),
                         cumulative_ms_per_step=1000 * cumulative / len(batches)))
    return {key: sorted(rows, key=lambda row: row[key], reverse=True)[:12]
            for key in ("self_ms_per_step", "cumulative_ms_per_step")}


def print_report(report):
    config = report["config"]
    structure = f"module penalty {config['module_penalty']}"
    print(f"UD-LCL depth {report['depth']} | {report['warmup_steps']} warmup steps | "
          f"{len(report['steps'])} timed steps | {report['workers']} update workers | {structure}")
    print(f"Bank widths (head last) {report['steps'][0]['widths_before']} → {report['steps'][-1]['widths_after']}")
    summary = report["summary"]
    wall = summary["wall_ms"]
    print(f"Step wall time {wall['mean']:.2f} ms mean, {wall['median']:.2f} ms median, {wall['p95']:.2f} ms p95")
    print(f"Step process CPU time {summary['mean_cpu_ms']:.2f} ms mean")
    print(f"{summary['examples_per_second']:.0f} examples/s, {summary['cpu_us_per_example']:.1f} CPU μs/example, "
          f"{report['peak_rss_kib'] / 1024:.1f} MiB peak RSS")
    phase_names = {"forward": "Published forward", "backward": "Published backward",
                   "fixed_updates": "Embedding and reader updates", "constructive": "Constructive bank updates",
                   "parallel_updates": "Concurrent parameter and bank updates"}
    for name, row in summary["phase_cpu"].items():
        print(f"  {phase_names[name]:30} {row['mean_ms']:8.2f} ms CPU mean  "
              f"{row['share_of_total_cpu']:6.1%} of step CPU")
    if report["call_profile"]:
        print(f"\nSequential function profile over {report['profile_steps']} replayed steps (wall ms per step)")
        for kind, rows in report["call_profile"].items():
            print(f"  Top by {'self' if kind == 'self_ms_per_step' else 'cumulative'} time")
            for row in rows:
                print(f"    {row[kind]:7.2f}  {row['file']}:{row['line']}({row['function']})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=int, choices=(1, 2, 4), default=DEFAULT_UD_LCL_DEPTH)
    add_module_penalty_argument(parser, default=DEFAULT_UD_LCL_CONFIG.module_penalty)
    parser.add_argument("--warmup-steps", type=int, default=120, help="training updates before timing")
    parser.add_argument("--steps", type=int, default=12, help="number of unprofiled timing samples")
    parser.add_argument("--profile-steps", type=int, default=4, help="timed steps to replay with cProfile; 0 disables")
    parser.add_argument("--workers", type=int, default=1, help="concurrent update workers (use one BLAS thread)")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output", type=Path, help="optional JSON report path")
    args = parser.parse_args()
    if args.steps < 1 or min(args.warmup_steps, args.profile_steps) < 0:
        parser.error("--steps must be positive and warmup and profile steps must be nonnegative")
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.profile_steps > args.steps:
        parser.error("--profile-steps cannot exceed --steps")

    data = Data(args.data_dir)
    config = replace(DEFAULT_UD_LCL_CONFIG, module_penalty=args.module_penalty)
    learner = UnifiedPlasticity(data.train.shape[1], 10, args.depth, config=config)
    batches = training_batches(data)
    with update_workers(args.workers) as executor:
        step = learner.step if executor is None else partial(learner.step, executor=executor)
        for inputs, labels in islice(batches, args.warmup_steps):
            step(inputs, labels)
        measurement_batches = list(islice(batches, args.steps))
        steps_before = deepcopy(learner) if args.profile_steps else None
        steps = measure_steps(learner, measurement_batches, executor=executor)
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    calls = profile_calls(steps_before, measurement_batches[:args.profile_steps]) if steps_before is not None else {}
    report = dict(depth=args.depth, nominal_batch_size=BATCH, config=config.settings(),
                  dataset=data.metadata, warmup_steps=args.warmup_steps, profile_steps=args.profile_steps,
                  workers=args.workers, peak_rss_kib=peak_rss,
                  thread_environment={name: os.environ.get(name) for name in
                                      ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
                  summary=summarize(steps), steps=steps, call_profile=calls)
    print_report(report)
    if args.output:
        write_report(args.output, report)


if __name__ == "__main__":
    main()
