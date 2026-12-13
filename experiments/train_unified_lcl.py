"""Benchmark unified integer-native LCL on the repository MNIST split."""

import argparse
from collections import Counter
from pathlib import Path
import resource
from time import perf_counter, process_time

import numpy as np

from lcl.constructive_scale import metrics
from lcl.plasticity import PlasticityConfig
from lcl.unified import UnifiedPlasticity, UnifiedProgram

from .io import write_report
from .epoch_data import BATCH, Data


def evaluate(network, x, y):
    scores = np.concatenate([network.forward(x[start:start + BATCH]).scores
                             for start in range(0, len(x), BATCH)])
    return metrics(scores, y)


def run(data, depth, epochs, path, budget, *, module_threshold=None, module_decay_factor=None):
    config = PlasticityConfig(retirement_budget_bits=budget, budget_admission_offset=budget is not None,
                              module_threshold=module_threshold, module_decay_factor=module_decay_factor)
    learner = UnifiedPlasticity(data.train.shape[1], 10, depth, config=config)
    train, validation = data.train.astype(np.uint8), data.validation.astype(np.uint8)
    path.mkdir(parents=True, exist_ok=True)
    if (path / "metrics.json").exists():
        raise FileExistsError(f"run already exists at {path}")
    history = []
    for epoch in range(1, epochs + 1):
        lifecycle = [Counter() for _ in learner.layers]
        timing, updates = Counter(), Counter()
        readers = [Counter() for _ in learner.network.readers]
        histograms = np.zeros((len(readers), 17), dtype=np.int64)
        wall_start, cpu_start = perf_counter(), process_time()
        order = data.order(epoch)
        for start in range(0, len(order), BATCH):
            rows = order[start:start + BATCH]
            events, flips, stages, traces, diagnostics = learner.step(train[rows], data.targets[rows])
            timing.update(stages)
            updates.update(dict(enumerate(flips)))
            for row, event in zip(lifecycle, events, strict=True):
                row.update(commit=len(event.added), retire=len(event.removed), refine=len(event.refinements),
                           recycle=event.recycled, restart=len(event.restarted_ages),
                           reflected=event.reflected_replacements, bits_flipped=sum(event.changed_entries))
            for i, (trace, (gs, gm, slope)) in enumerate(zip(traces, diagnostics, strict=True)):
                histograms[i] += np.bincount(trace.indices.ravel(), minlength=17)
                n = trace.counts.size
                readers[i].update(samples=n, examples=len(rows), mass_sum=trace.mass * len(rows),
                                  normalized_count_sum=float(trace.counts.sum()) / trace.mass,
                                  slope_nonzero=int(np.count_nonzero(slope)),
                                  count_credit_abs=float(np.abs(gs).sum()),
                                  mass_credit_abs=float(np.abs(gm).sum()))
        fit_wall = perf_counter() - wall_start
        eval_start = process_time()
        training = evaluate(learner.network, train, data.targets)
        val = evaluate(learner.network, validation, data.val_targets)
        timing["evaluation"] = process_time() - eval_start
        payload = learner.network.payload()
        exported = UnifiedProgram.from_payload(payload)
        np.testing.assert_array_equal(exported.forward(validation[:64], packed=True).scores,
                                      learner.network.forward(validation[:64]).scores)
        widths = [layer.program().width for layer in learner.layers]
        bank_bits = [layer.committed_lut_bits for layer in learner.layers]
        embedding = learner.network.embedding
        fixed_bits = (0 if embedding is None else embedding.bits.size) + sum(
            reader.tables.size for reader in learner.network.readers)
        diagnostics = [dict(mass_final=mass, mass_mean=row["mass_sum"] / row["examples"],
                            normalized_count_mean=row["normalized_count_sum"] / row["samples"],
                            normalized_count_bins=histograms[i].tolist(),
                            surrogate_coverage=row["slope_nonzero"] / row["samples"],
                            mean_abs_count_credit=row["count_credit_abs"] / row["samples"],
                            mean_abs_mass_credit=row["mass_credit_abs"] / row["examples"])
                       for i, (row, mass) in enumerate(zip(readers, learner.network.masses, strict=True))]
        row = dict(epoch=epoch, training=training, validation=val, widths=widths,
                   bank_bits=bank_bits, fixed_bits=fixed_bits, total_bits=sum(bank_bits) + fixed_bits,
                   lifecycle=lifecycle, fixed_bit_flips=dict(updates), reader_diagnostics=diagnostics,
                   cpu_seconds=process_time() - cpu_start, fit_wall_seconds=fit_wall,
                   fit_examples_per_second=len(train) / fit_wall, cpu_phases=dict(timing),
                   peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        history.append(row)
        write_report(path / "model.json.gz", payload)
        write_report(path / "metrics.json", dict(depth=depth, config=learner.config.settings(),
                                                 dataset=data.metadata, history=history))
        print(f"Unified LCL depth {depth} epoch {epoch} "
              f"train {training['accuracy']:.4f}/{training['ce']:.5f} "
              f"val {val['accuracy']:.4f}/{val['ce']:.5f} widths {widths} "
              f"mass {learner.network.masses} CPU {row['cpu_seconds']:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=int, choices=(1, 2, 4), required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--budget", type=int, default=500_000, help="per-bank logical bits; 0 disables")
    parser.add_argument("--module-threshold", type=float, help="additive module readiness threshold")
    parser.add_argument("--module-decay-factor", type=float, help="fraction of module readiness retained per update")
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    parser.add_argument("--destination", type=Path, default=Path("artifacts/unified-lcl"))
    args = parser.parse_args()
    if args.epochs < 1 or args.budget < 0:
        parser.error("epochs must be positive and budget nonnegative")
    run(Data(args.data_dir), args.depth, args.epochs, args.destination / f"depth-{args.depth}", args.budget or None,
        module_threshold=args.module_threshold, module_decay_factor=args.module_decay_factor)


if __name__ == "__main__":
    main()
