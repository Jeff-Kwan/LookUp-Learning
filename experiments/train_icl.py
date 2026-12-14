"""Train fixed-width Integer Count LookUp networks on binarized MNIST."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
import resource
from pathlib import Path
from statistics import median
from time import perf_counter, process_time

import numpy as np

from lcl.bit_learning import DirectBitLearner
from lcl.icl import DEFAULT_ICL_CONFIG, ICLLearner, ICLProgram, projection_seeds
from lcl.projection_credit import SURROGATE_RADIUS
from lcl.refinement import RefinementConfig, RefinementStep

from .epoch_data import BATCH, DEFAULT_DATA_DIR, Data
from .io import run_directory, write_checkpoint
from .threshold_schedule import ThresholdSchedule
from .training import READINESS_QUANTILES, bit_telemetry, evaluate, parse_training_args

def _names(blocks):
    return ["embedding", *(f"residual_{i}_{stage}" for i in range(1, blocks + 1) for stage in (1, 2)), "head"]


def _fit_epoch(learner, data, names, epoch, cold_start, *, row_refinement=False, schedule=None, offset=0):
    totals = [Counter() for _ in names]
    timing = Counter()
    order = data.order(epoch)
    steps = 0
    for start in range(0, len(order), BATCH):
        rows = order[start:start + BATCH]
        inputs, targets = data.train[rows], data.targets[rows]
        if schedule is None:
            events, stages, trace, diagnostics = learner.step(inputs, targets)
        else:
            threshold = schedule(offset + steps)
            events, stages, trace, diagnostics = learner.step(inputs, targets, threshold=threshold)
            events = tuple(RefinementStep(**asdict(event)) for event in events)
            if steps == 0:
                first_threshold = threshold
        timing.update(stages)
        steps += 1
        for row, event, state, slope in zip(totals, events, trace.projections, diagnostics, strict=True):
            row.update(asdict(event))
            if event.nonzero_credit and "first_credit_step" not in row:
                row["first_credit_step"] = steps
            row.update(feature_ones=int(np.count_nonzero(state.features)), features=state.features.size,
                       surrogate_active=0 if slope is None else int(np.count_nonzero(slope)),
                       negative_joint_batches=int(event.joint_gain < 0),
                       publication_batches=int(event.publications > 0))
        if epoch == 1 and steps <= 20:
            cold_start.append(dict(update=steps, projections={name: asdict(event)
                                                             for name, event in zip(names, events, strict=True)}))
    for row, event, layer in zip(totals, events, learner.network.projections, strict=True):
        row["backward_credit_coverage"] = (row["nonzero_credit"] / row["credit_entries"]
                                           if row["credit_entries"] else None)
        varying = layer.bits[..., 0] != layer.bits[..., 1]
        if layer.tables is not None:
            varying &= np.ptp(layer.tables, axis=1) != 0
        dependent = np.any(varying, axis=1 if row_refinement and layer.tables is not None else 0)
        row["active_module_fraction"] = float(dependent.mean())
        row["final_inactive_slots"] = event.inactive_slots
        row["input_dependent_density"] = float(np.mean(layer.bits[..., 0] != layer.bits[..., 1]))
        row["activation_balance"] = row["feature_ones"] / row["features"]
        row["surrogate_coverage"] = None if layer.tables is None else row["surrogate_active"] / row["features"]
        row["mean_divergence"] = row["divergent_bits"] / (steps * layer.logical_bits)
        row["final_divergence"] = event.divergent_bits / layer.logical_bits
    thresholds = None if schedule is None else [first_threshold, threshold]
    return dict(zip(names, totals, strict=True)), dict(timing), steps, thresholds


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


def run(data, blocks, epochs, path, *, width, hidden_width, direct_control=False, config=None, schedule=None):
    if config is None:
        config = RefinementConfig() if direct_control else DEFAULT_ICL_CONFIG
    inputs, classes = data.train.shape[1], 10
    if direct_control or config.fully_inplace:
        network = ICLProgram.initialize(
            inputs, classes, blocks, width=width, hidden_width=hidden_width,
            seeds=projection_seeds(config.seed, blocks), sparse_initialization=config.sparse_initialization,
            ordinary_embedding=config.ordinary_embedding,
        )
        learner = DirectBitLearner(network, decay_factor=config.bit_decay_factor)
        if schedule is None:
            schedule = ThresholdSchedule(config.bit_threshold, epochs * ((len(data.train) + BATCH - 1) // BATCH))
    else:
        if schedule is not None:
            raise ValueError("threshold scheduling requires fully in-place learning")
        learner = ICLLearner(inputs, classes, blocks, width=width, hidden_width=hidden_width, config=config)
    path = run_directory(path)
    names = _names(blocks)
    history, cold_start = [], []
    bits = {name: layer.logical_bits for name, layer in zip(names, learner.network.projections, strict=True)}
    report = dict(blocks=blocks, stream_width=width, hidden_width=hidden_width, direct_control=direct_control,
                  config=asdict(config), surrogate_radius=SURROGATE_RADIUS, dataset=data.metadata,
                  projection_bits=bits, total_bits=sum(bits.values()), cold_start=cold_start, history=history)
    if schedule is not None:
        report["threshold_schedule"] = asdict(schedule)
        report["readiness_quantiles"] = READINESS_QUANTILES
    updates = 0
    for epoch in range(1, epochs + 1):
        wall, cpu = perf_counter(), process_time()
        telemetry, phases, steps, thresholds = _fit_epoch(
            learner, data, names, epoch, cold_start, row_refinement=config.row_refinement, schedule=schedule, offset=updates,
        )
        fit_wall, fit_cpu = perf_counter() - wall, process_time() - cpu
        updates += steps
        if schedule is not None:
            bit_telemetry(learner, telemetry, steps)
        train = evaluate(learner.network, data.train, data.targets)
        val = evaluate(learner.network, data.validation, data.val_targets)
        payload = learner.network.payload()
        packed = ICLProgram.from_payload(payload)
        np.testing.assert_array_equal(packed.forward(data.validation[:64], packed=True).scores,
                                      learner.network.forward(data.validation[:64]).scores)
        history.append(dict(epoch=epoch, training=train, validation=val, telemetry=telemetry, steps=steps,
                            fit_wall_seconds=fit_wall, fit_cpu_seconds=fit_cpu, cpu_phases=phases,
                            fit_examples_per_second=len(data.train) / fit_wall,
                            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        if thresholds is not None:
            history[-1]["bit_thresholds"] = thresholds
            best_acc = max(history, key=lambda row: row["validation"]["accuracy"])
            best_ce = min(history, key=lambda row: row["validation"]["ce"])
            report["best_validation"] = dict(
                accuracy=dict(epoch=best_acc["epoch"], value=best_acc["validation"]["accuracy"]),
                ce=dict(epoch=best_ce["epoch"], value=best_ce["validation"]["ce"]),
            )
        if epoch == epochs:
            report["inference"] = _inference_benchmark(packed, data.validation[:1024])
        write_checkpoint(path, payload, report)
        publications = [p["publications"] for p in telemetry.values()]
        print(f"ICL blocks {blocks} epoch {epoch} train {train['accuracy']:.4f}/{train['ce']:.5f} "
              f"val {val['accuracy']:.4f}/{val['ce']:.5f} publications {publications} fit {fit_wall:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blocks", type=int, default=0)
    parser.add_argument("--stream-width", type=int, default=256)
    parser.add_argument("--hidden-width", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--destination", type=Path, default=Path("artifacts/icl"))
    parser.add_argument("--bit-threshold", type=float, help="constant threshold or starting threshold for a schedule")
    parser.add_argument("--threshold-schedule", choices=("constant", "linear"), default="constant")
    parser.add_argument("--threshold-end", type=float, help="final threshold for linear direct bit learning")
    parser.add_argument("--module-threshold", type=float, default=DEFAULT_ICL_CONFIG.module_threshold)
    parser.add_argument("--functional-retirement", action=argparse.BooleanOptionalAction, default=None,
                        help="fixed-width slot retirement (enabled by default for ICL)")
    parser.add_argument("--initialization", choices=("ordinary", "inactive", "sparse"), default="ordinary")
    parser.add_argument("--grouped-residuals", action="store_true", help="jointly refine each hidden residual path")
    parser.add_argument("--row-refinement", action="store_true")
    parser.add_argument("--embedding-initialization", choices=("sparse", "ordinary"), default="sparse")
    parser.add_argument("--inplace-embedding", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--fully-inplace", action="store_true", help="update every projection directly")
    parser.add_argument("--inplace-output-receiver", action="store_true", help="update only classifier CQLUTs directly")
    parser.add_argument("--inplace-output", action="store_true", help="update classifier LUTs directly")
    parser.add_argument("--inplace-receivers", action="store_true")
    parser.add_argument("--direct-control", action="store_true", help="experimental shallow bit-update control")
    args = parse_training_args(parser)
    defaults = RefinementConfig() if args.direct_control else DEFAULT_ICL_CONFIG
    for option in ("bit_threshold", "functional_retirement", "inplace_embedding"):
        if getattr(args, option) is None:
            setattr(args, option, getattr(defaults, option))
    if args.blocks < 0 or min(args.stream_width, args.hidden_width) < 1:
        parser.error("blocks must be nonnegative and widths must be positive")
    if args.direct_control:
        if args.blocks:
            parser.error("the direct control is shallow only")
        if (args.functional_retirement or args.inplace_receivers or args.inplace_embedding
                or args.fully_inplace or args.inplace_output or args.inplace_output_receiver
                or args.grouped_residuals or args.row_refinement or args.initialization != "ordinary"):
            parser.error("the direct control uses sparse embedding and ordinary initialization without refinement")
    if args.embedding_initialization == "ordinary" and not args.inplace_embedding:
        parser.error("ordinary embedding initialization requires --inplace-embedding")
    try:
        config = RefinementConfig(
            bit_threshold=args.bit_threshold, module_threshold=args.module_threshold,
            functional_retirement=args.functional_retirement and not args.fully_inplace,
            inactive_initialization=args.initialization == "inactive",
            sparse_initialization=args.initialization == "sparse", inplace_receivers=args.inplace_receivers,
            inplace_embedding=args.inplace_embedding, inplace_output=args.inplace_output,
            inplace_output_receiver=args.inplace_output_receiver,
            row_refinement=args.row_refinement, grouped_residuals=args.grouped_residuals,
            ordinary_embedding=args.embedding_initialization == "ordinary", fully_inplace=args.fully_inplace,
        )
    except ValueError as exc:
        parser.error(str(exc))
    if (args.threshold_schedule != "constant" or args.threshold_end is not None) and not (
            args.fully_inplace or args.direct_control):
        parser.error("threshold scheduling requires fully in-place learning")
    try:
        schedule = ThresholdSchedule(args.bit_threshold, args.epochs, args.threshold_schedule, args.threshold_end)
    except ValueError as exc:
        parser.error(str(exc))
    data = Data(args.data_dir)
    if args.fully_inplace or args.direct_control:
        schedule = replace(schedule, updates=args.epochs * ((len(data.train) + BATCH - 1) // BATCH))
    else:
        schedule = None
    name = "direct-control" if args.direct_control else f"blocks-{args.blocks}"
    run(data, args.blocks, args.epochs, args.destination / name,
        width=args.stream_width, hidden_width=args.hidden_width, direct_control=args.direct_control, config=config, schedule=schedule)


if __name__ == "__main__":
    main()
