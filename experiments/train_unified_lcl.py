"""Benchmark unified integer-native LCL on the repository MNIST split."""

import argparse
from collections import Counter
import resource
from time import perf_counter, process_time

import numpy as np

from lcl.count_quant import ENTRIES
from lcl.plasticity import PlasticityConfig
from lcl.unified import DEFAULT_UD_LCL_CONFIG, DEFAULT_UD_LCL_DEPTH, UnifiedPlasticity, UnifiedProgram

from .epoch_data import BATCH, Data
from .io import run_directory, write_checkpoint
from .training import (
    add_module_penalty_argument, add_training_arguments, evaluate, lifecycle_counts, model_sizes, parse_training_args, update_workers,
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
        for i, (trace, (gs, slope)) in enumerate(zip(traces, diagnostics, strict=True)):
            histograms[i] += np.bincount(trace.indices.ravel(), minlength=ENTRIES + 1)
            n = trace.counts.size
            normalized_sum = (trace.counts.sum(axis=1) / trace.mass).sum()
            readers[i].update(samples=n, examples=len(rows), mass_sum=float(trace.mass.sum()),
                              normalized_count_sum=float(normalized_sum),
                              slope_nonzero=int(np.count_nonzero(slope)),
                              count_credit_abs=float(np.abs(gs).sum()))
    return lifecycle, timing, updates, readers, histograms


def run(data, depth, epochs, path, *, population=DEFAULT_UD_LCL_CONFIG.population, bit_threshold=None, module_threshold=None,
        bit_decay_factor=DEFAULT_UD_LCL_CONFIG.bit_decay_factor, module_decay_factor=None,
        module_penalty=DEFAULT_UD_LCL_CONFIG.module_penalty, restart=DEFAULT_UD_LCL_CONFIG.restart,
        surrogate_radius=DEFAULT_UD_LCL_CONFIG.surrogate_radius, executor=None,
        ordinary_embedding=False):
    config = PlasticityConfig(population=population, bit_decay_factor=bit_decay_factor, bit_threshold=bit_threshold,
                              restart=restart,
                              module_threshold=module_threshold, module_decay_factor=module_decay_factor,
                              module_penalty=module_penalty, surrogate_radius=surrogate_radius)
    learner = UnifiedPlasticity(data.train.shape[1], 10, depth, config=config, ordinary_embedding=ordinary_embedding)
    train = data.train.astype(np.uint8, copy=False)
    validation = data.validation.astype(np.uint8, copy=False)
    path = run_directory(path)
    history = []
    report = dict(depth=depth, config=config.settings(), dataset=data.metadata, history=history,
                  embedding_initialization="ordinary" if ordinary_embedding else "sparse")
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
        diagnostics = [dict(mass_mean=row["mass_sum"] / row["examples"],
                            normalized_count_mean=row["normalized_count_sum"] / row["samples"],
                            normalized_count_bins=histograms[i].tolist(),
                            surrogate_coverage=row["slope_nonzero"] / row["samples"],
                            mean_abs_count_credit=row["count_credit_abs"] / row["samples"])
                       for i, row in enumerate(readers)]
        row = dict(epoch=epoch, training=training, validation=val, **sizes,
                   lifecycle=lifecycle, fixed_bit_flips=dict(updates), reader_diagnostics=diagnostics,
                   cpu_seconds=process_time() - cpu_start, fit_wall_seconds=fit_wall,
                   fit_examples_per_second=len(train) / fit_wall, cpu_phases=dict(timing),
                   peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        complexity_cost = config.module_penalty * sum(sizes["widths"])
        objective = dict(training=training["ce"] + complexity_cost, validation=val["ce"] + complexity_cost)
        row.update(complexity_cost=complexity_cost, regularized_objective=objective)
        history.append(row)
        write_checkpoint(path, payload, report)
        print(f"Unified LCL depth {depth} epoch {epoch} "
              f"train {training['accuracy']:.4f}/{training['ce']:.5f} "
              f"val {val['accuracy']:.4f}/{val['ce']:.5f} widths {sizes['widths']} "
              f"J train/val {objective['training']:.5f}/{objective['validation']:.5f} "
              f"mean reader mass {[round(d['mass_mean'], 2) for d in diagnostics]} "
              f"CPU {row['cpu_seconds']:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_training_arguments(parser, "artifacts/unified-lcl", depth=DEFAULT_UD_LCL_DEPTH, depths=(1, 2, 4, 8))
    add_module_penalty_argument(parser, default=DEFAULT_UD_LCL_CONFIG.module_penalty)
    parser.add_argument("--bit-threshold", type=float, help="additive bit inertia threshold")
    parser.add_argument("--module-threshold", type=float, help="additive module readiness threshold")
    parser.add_argument("--restart", type=float, default=DEFAULT_UD_LCL_CONFIG.restart,
                        help="random restart probability per prospective candidate per update")
    parser.add_argument("--bit-decay-factor", type=float, default=DEFAULT_UD_LCL_CONFIG.bit_decay_factor,
                        help="fraction of bit inertia retained per minibatch (default: %(default)s)")
    parser.add_argument("--surrogate-radius", type=float, default=DEFAULT_UD_LCL_CONFIG.surrogate_radius,
                        help="CQLUT probe radius as a fraction of attainable mass (default: %(default)s)")
    parser.add_argument("--module-decay-factor", type=float, help="fraction of module readiness retained per update")
    parser.add_argument("--population", type=int, default=DEFAULT_UD_LCL_CONFIG.population,
                        help="prospective modules per bank (default: %(default)s)")
    parser.add_argument("--embedding-initialization", choices=("sparse", "ordinary"), default="sparse")
    parser.add_argument("--workers", type=int, default=1, help="concurrent update workers (use one BLAS thread)")
    args = parse_training_args(parser)
    if min(args.workers, args.population) < 1:
        parser.error("--workers and --population must be positive")
    if not 0. <= args.bit_decay_factor <= 1.:
        parser.error("--bit-decay-factor must be in [0, 1]")
    if not 0. <= args.restart <= 1.:
        parser.error("--restart must be in [0, 1]")
    if not 0. < args.surrogate_radius <= 1.:
        parser.error("--surrogate-radius must be in (0, 1]")
    data = Data(args.data_dir)
    with update_workers(args.workers) as executor:
        run(data, args.depth, args.epochs, args.destination / f"depth-{args.depth}",
            population=args.population, bit_threshold=args.bit_threshold, module_threshold=args.module_threshold,
            bit_decay_factor=args.bit_decay_factor,
            module_decay_factor=args.module_decay_factor, module_penalty=args.module_penalty,
            restart=args.restart, surrogate_radius=args.surrogate_radius, executor=executor,
            ordinary_embedding=args.embedding_initialization == "ordinary")


if __name__ == "__main__":
    main()
