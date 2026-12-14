"""Train an ICL model on binarized MNIST with direct bit updates."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
import resource
from statistics import median
from time import perf_counter, process_time

import numpy as np

from icl import DirectBitLearner, ICLProgram
from icl.cqlut import SURROGATE_RADIUS

from .epoch_data import BATCH, Data
from .io import run_directory, write_checkpoint
from .mnist import DEFAULT_CACHE
from .threshold_schedule import ThresholdSchedule
from .training import READINESS_QUANTILES, bit_telemetry, evaluate, parse_training_args, projection_names


def _fit_epoch(learner, data, names, epoch, cold_start, schedule, offset):
    totals = [Counter() for _ in names]
    timing = Counter()
    order = data.order(epoch)
    for step, start in enumerate(range(0, len(order), BATCH), 1):
        rows = order[start:start + BATCH]
        threshold = schedule(offset + step - 1)
        events, stages, trace, diagnostics = learner.step(data.train[rows], data.targets[rows], threshold=threshold)
        if step == 1:
            first_threshold = threshold
        timing.update(stages)
        record_cold_start = epoch == 1 and step <= 20
        cold = {}
        for name, row, event, features, slope in zip(names, totals, events, trace.features, diagnostics, strict=True):
            counts = asdict(event)
            row.update(counts)
            if record_cold_start:
                cold[name] = counts
            if event.nonzero_credit and "first_credit_step" not in row:
                row["first_credit_step"] = step
            row.update(feature_ones=int(np.count_nonzero(features)), features=features.size,
                       surrogate_active=0 if slope is None else int(np.count_nonzero(slope)))
        if record_cold_start:
            cold_start.append(dict(update=step, projections=cold))

    for row, mixer, table in zip(totals, learner.network.mixers, learner.network.tables, strict=True):
        credit_entries = row["credit_entries"]
        row["backward_credit_coverage"] = row["nonzero_credit"] / credit_entries if credit_entries else None
        varying = mixer.bits[..., 0] != mixer.bits[..., 1]
        row["input_dependent_density"] = float(varying.mean())
        if table is not None:
            varying &= np.ptp(table, axis=1) != 0
        row["active_module_fraction"] = float(varying.any(axis=0).mean())
        row["activation_balance"] = row["feature_ones"] / row["features"]
        row["surrogate_coverage"] = None if table is None else row["surrogate_active"] / row["features"]
    return dict(zip(names, totals, strict=True)), dict(timing), step, [first_threshold, threshold]


def _inference_benchmark(network, inputs):
    def predict(packed):
        return np.concatenate([network.forward(inputs[i:i + BATCH], packed=packed).scores
                               for i in range(0, len(inputs), BATCH)])

    np.testing.assert_array_equal(predict(True), predict(False))
    result = {"examples": len(inputs)}
    for name, packed in (("affine", False), ("packed", True)):
        samples = []
        for _ in range(5):
            start = perf_counter()
            predict(packed)
            samples.append(perf_counter() - start)
        result[f"{name}_median_seconds"] = median(samples)
    return result


def run(data, blocks, epochs, path, *, width=256, hidden_width=128, seed=42, ordinary_embedding=False,
        sparse_projections=False, schedule=None):
    if epochs < 1 or not len(data.train):
        raise ValueError("training requires positive epochs and a nonempty dataset")
    planned_updates = epochs * ((len(data.train) + BATCH - 1) // BATCH)
    schedule = ThresholdSchedule(1., planned_updates) if schedule is None else replace(schedule, updates=planned_updates)
    network = ICLProgram.initialize(
        data.train.shape[1], 10, blocks, width=width, hidden_width=hidden_width, seed=seed,
        ordinary_embedding=ordinary_embedding, sparse_projections=sparse_projections,
    )
    learner = DirectBitLearner(network)
    path = run_directory(path)
    names = projection_names(blocks)
    history, cold_start = [], []
    bits = dict(zip(names, network.stage_bits, strict=True))
    report = dict(
        blocks=blocks, stream_width=width, hidden_width=hidden_width, seed=seed,
        embedding_initialization="ordinary" if ordinary_embedding else "sparse",
        projection_initialization="sparse" if sparse_projections else "ordinary",
        bit_decay_factor=learner.decay_factor, surrogate_radius=SURROGATE_RADIUS,
        threshold_schedule=asdict(schedule), readiness_quantiles=READINESS_QUANTILES,
        dataset=data.metadata, projection_bits=bits, total_bits=sum(bits.values()),
        cold_start=cold_start, history=history,
    )
    updates = 0
    for epoch in range(1, epochs + 1):
        wall, cpu = perf_counter(), process_time()
        telemetry, phases, steps, thresholds = _fit_epoch(learner, data, names, epoch, cold_start, schedule, updates)
        fit_wall, fit_cpu = perf_counter() - wall, process_time() - cpu
        updates += steps
        bit_telemetry(learner, telemetry, steps)

        train = evaluate(learner.network, data.train, data.targets)
        val = evaluate(learner.network, data.validation, data.val_targets)
        payload = learner.network.payload()
        packed = ICLProgram.from_payload(payload)
        np.testing.assert_array_equal(packed.forward(data.validation[:64], packed=True).scores,
                                      learner.network.forward(data.validation[:64]).scores)
        history.append(dict(epoch=epoch, training=train, validation=val, telemetry=telemetry, steps=steps,
                            bit_thresholds=thresholds, fit_wall_seconds=fit_wall, fit_cpu_seconds=fit_cpu,
                            cpu_phases=phases, fit_examples_per_second=len(data.train) / fit_wall,
                            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        best_acc = max(history, key=lambda row: row["validation"]["accuracy"])
        best_ce = min(history, key=lambda row: row["validation"]["ce"])
        report["best_validation"] = dict(
            accuracy=dict(epoch=best_acc["epoch"], value=best_acc["validation"]["accuracy"]),
            ce=dict(epoch=best_ce["epoch"], value=best_ce["validation"]["ce"]),
        )
        if epoch == epochs:
            report["inference"] = _inference_benchmark(packed, data.validation[:1024])
        write_checkpoint(path, payload, report)
        flips = sum(row["outgoing_flips"] + row["receiver_flips"] for row in telemetry.values())
        print(f"ICL blocks {blocks} epoch {epoch} train {train['accuracy']:.4f}/{train['ce']:.5f} "
              f"val {val['accuracy']:.4f}/{val['ce']:.5f} bit flips {flips:,} fit {fit_wall:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blocks", type=int, default=0)
    parser.add_argument("--stream-width", type=int, default=256)
    parser.add_argument("--hidden-width", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--destination", type=Path, default=Path("artifacts/icl"))
    parser.add_argument("--bit-threshold", type=float, default=1., help="constant or starting bit readiness threshold")
    parser.add_argument("--threshold-schedule", choices=("constant", "linear"), default="constant")
    parser.add_argument("--threshold-end", type=float, help="final threshold for a linear schedule")
    parser.add_argument("--initialization", choices=("ordinary", "sparse"), default="ordinary",
                        help="initializer for the non-embedding projections")
    parser.add_argument("--embedding-initialization", choices=("sparse", "ordinary"), default="sparse")
    args = parse_training_args(parser)
    if args.blocks < 0 or min(args.stream_width, args.hidden_width) < 1:
        parser.error("blocks must be nonnegative and widths must be positive")
    try:
        schedule = ThresholdSchedule(args.bit_threshold, args.epochs, args.threshold_schedule, args.threshold_end)
    except ValueError as exc:
        parser.error(str(exc))
    run(Data(args.data_dir), args.blocks, args.epochs, args.destination / f"blocks-{args.blocks}",
        width=args.stream_width, hidden_width=args.hidden_width, seed=args.seed, schedule=schedule,
        ordinary_embedding=args.embedding_initialization == "ordinary", sparse_projections=args.initialization == "sparse")


if __name__ == "__main__":
    main()
