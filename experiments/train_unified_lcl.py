"""Benchmark unified integer-native LCL on the repository MNIST split."""

import argparse
from collections import Counter
import resource
from time import perf_counter, process_time

import numpy as np

from lcl.count_quant import ENTRIES
from lcl.plasticity import PlasticityConfig
from lcl.unified import UnifiedPlasticity, UnifiedProgram

from .epoch_data import BATCH, Data
from .io import run_directory, write_checkpoint
from .training import (
    add_training_arguments, evaluate, lifecycle_counts, model_sizes, parse_training_args, update_workers,
)


def _fit_epoch(learner, data, train, epoch, executor):
    lifecycle = [Counter() for _ in learner.layers]
    timing, updates = Counter(), Counter()
    readers = [Counter() for _ in learner.network.readers]
    # Unclipped indices include a separate bin for the exact upper endpoint.
    histograms = np.zeros((len(readers), ENTRIES + 1), dtype=np.int64)
    order = data.order(epoch)
    for start in range(0, len(order), BATCH):
        rows = order[start:start + BATCH]
        events, flips, stages, traces, diagnostics = learner.step(train[rows], data.targets[rows], executor=executor)
        timing.update(stages)
        updates.update(dict(enumerate(flips)))
        for row, event in zip(lifecycle, events, strict=True):
            row.update(lifecycle_counts(event), bits_flipped=sum(event.changed_entries))
        for i, (trace, (gs, gm, slope)) in enumerate(zip(traces, diagnostics, strict=True)):
            histograms[i] += np.bincount(trace.indices.ravel(), minlength=ENTRIES + 1)
            n = trace.counts.size
            readers[i].update(samples=n, examples=len(rows), mass_sum=trace.mass * len(rows),
                              normalized_count_sum=float(trace.counts.sum()) / trace.mass,
                              slope_nonzero=int(np.count_nonzero(slope)),
                              count_credit_abs=float(np.abs(gs).sum()),
                              mass_credit_abs=float(np.abs(gm).sum()))
    return lifecycle, timing, updates, readers, histograms


def run(data, depth, epochs, path, budget, *, module_threshold=None, module_decay_factor=None, executor=None):
    config = PlasticityConfig(retirement_budget_bits=budget, budget_admission_offset=budget is not None,
                              module_threshold=module_threshold, module_decay_factor=module_decay_factor)
    learner = UnifiedPlasticity(data.train.shape[1], 10, depth, config=config)
    train = data.train.astype(np.uint8, copy=False)
    validation = data.validation.astype(np.uint8, copy=False)
    path = run_directory(path)
    history = []
    report = dict(depth=depth, config=config.settings(), dataset=data.metadata, history=history)
    for epoch in range(1, epochs + 1):
        wall_start, cpu_start = perf_counter(), process_time()
        lifecycle, timing, updates, readers, histograms = _fit_epoch(learner, data, train, epoch, executor)
        fit_wall = perf_counter() - wall_start
        eval_start = process_time()
        training = evaluate(learner.network, train, data.targets)
        val = evaluate(learner.network, validation, data.val_targets)
        timing["evaluation"] = process_time() - eval_start
        payload = learner.network.payload()
        exported = UnifiedProgram.from_payload(payload)
        np.testing.assert_array_equal(exported.forward(validation[:64], packed=True).scores,
                                      learner.network.forward(validation[:64]).scores)
        sizes = model_sizes(learner)
        diagnostics = [dict(mass_final=mass, mass_mean=row["mass_sum"] / row["examples"],
                            normalized_count_mean=row["normalized_count_sum"] / row["samples"],
                            normalized_count_bins=histograms[i].tolist(),
                            surrogate_coverage=row["slope_nonzero"] / row["samples"],
                            mean_abs_count_credit=row["count_credit_abs"] / row["samples"],
                            mean_abs_mass_credit=row["mass_credit_abs"] / row["examples"])
                       for i, (row, mass) in enumerate(zip(readers, learner.network.masses, strict=True))]
        row = dict(epoch=epoch, training=training, validation=val, **sizes,
                   lifecycle=lifecycle, fixed_bit_flips=dict(updates), reader_diagnostics=diagnostics,
                   cpu_seconds=process_time() - cpu_start, fit_wall_seconds=fit_wall,
                   fit_examples_per_second=len(train) / fit_wall, cpu_phases=dict(timing),
                   peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        history.append(row)
        write_checkpoint(path, payload, report)
        print(f"Unified LCL depth {depth} epoch {epoch} "
              f"train {training['accuracy']:.4f}/{training['ce']:.5f} "
              f"val {val['accuracy']:.4f}/{val['ce']:.5f} widths {sizes['widths']} "
              f"mass {learner.network.masses} CPU {row['cpu_seconds']:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_training_arguments(parser, "artifacts/unified-lcl")
    parser.add_argument("--module-threshold", type=float, help="additive module readiness threshold")
    parser.add_argument("--module-decay-factor", type=float, help="fraction of module readiness retained per update")
    parser.add_argument("--workers", type=int, default=1, help="concurrent update workers (use one BLAS thread)")
    args = parse_training_args(parser)
    if args.workers < 1:
        parser.error("--workers must be positive")
    data = Data(args.data_dir)
    with update_workers(args.workers) as executor:
        run(data, args.depth, args.epochs, args.destination / f"depth-{args.depth}", args.budget or None,
            module_threshold=args.module_threshold, module_decay_factor=args.module_decay_factor, executor=executor)


if __name__ == "__main__":
    main()
