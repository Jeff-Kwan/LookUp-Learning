"""Fixed-protocol, paired MNIST studies of dense programmable transformations."""

import argparse
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import perf_counter, process_time

from lrp.architecture import architecture_summary, save_model
from lrp.composition import build_composition
from lrp.dense import dense_trace
from lrp.dense_architecture import build_dense_classifier
from lrp.diagnostics import update_loss_change
from lrp.program import Program
from lrp.training import train_one_epoch

from .epoch_data import prepare_epochs
from .mnist import add_data_arguments, write_report
from .run_sweep import run_sweep
from .training_checkpoint import load_training_checkpoint, save_training_checkpoint


ACTIVATIONS = ("threshold", "parity", "random")
MODES = ("frozen", "mixer", "activation", "full")
CREDIT = ("consensus", "signed-normalized")
SHAPES = {
    "one16": ((16,), "sequential", False),
    "one32": ((32,), "sequential", False),
    "one64": ((64,), "sequential", False),
    "seq2": ((32, 32), "sequential", False),
    "seq4": ((32,) * 4, "sequential", False),
    "accum4": ((32,) * 4, "accumulating", False),
    "accum4-budget": ((9,) * 4, "accumulating", False),
    "res4": ((32,) * 4, "residual", False),
    "head16": ((16,), "sequential", True),
}


@dataclass(frozen=True)
class StudyCondition:
    name: str
    hidden_widths: tuple[int, ...] = (32,)
    activation: str = "threshold"
    mode: str = "full"
    composition: str = "sequential"
    dense_head: bool = False
    credit_merge: str = "consensus"
    threshold: int = 32
    seed: int = 42
    sparse: bool = False


def condition_catalog():
    conditions = [StudyCondition(f"{family}-{mode}", activation=family, mode=mode)
                  for family in ACTIVATIONS for mode in MODES]
    conditions += [
        StudyCondition("seq2-threshold-full", (32, 32)),
        StudyCondition("seq2-random-full", (32, 32), activation="random"),
        StudyCondition("threshold-mixer-normalized", mode="mixer", credit_merge="signed-normalized"),
        StudyCondition("threshold-mixer-centered-normalized", activation="centered-threshold",
                       mode="mixer", credit_merge="signed-normalized"),
        StudyCondition("threshold-activation-normalized", mode="activation", credit_merge="signed-normalized"),
        StudyCondition("threshold-full-normalized", credit_merge="signed-normalized"),
        StudyCondition("random-full-normalized", activation="random", credit_merge="signed-normalized"),
        StudyCondition("seq2-threshold-full-normalized", (32, 32), credit_merge="signed-normalized"),
        StudyCondition("threshold-mixer-immediate", mode="mixer", threshold=1),
        StudyCondition("sparse-shallow", (128, 128), sparse=True),
        StudyCondition("sparse-deep-normalized", (128,) * 4, credit_merge="signed-normalized", sparse=True),
        StudyCondition("sparse-width32", (32,), sparse=True),
        StudyCondition("sparse-matched-bits", (2353,), sparse=True),
    ]
    return {condition.name: condition for condition in conditions}


def _build(condition, calibration_batch=None):
    if condition.sparse:
        return build_composition(784, condition.hidden_widths, 10, 128, condition.seed)
    centered = condition.activation == "centered-threshold"
    model = build_dense_classifier(
        784, condition.hidden_widths, 10, 128, condition.seed,
        activation="threshold" if centered else condition.activation,
        train_mixer=condition.mode in ("mixer", "full"),
        train_activation=condition.mode in ("activation", "full"),
        composition=condition.composition, dense_head=condition.dense_head,
    )
    if not centered:
        return model
    if calibration_batch is None or len(condition.hidden_widths) != 1:
        raise ValueError("the centered control uses one dense layer and a fixed training batch")
    inputs, labels = calibration_batch
    size = len(labels)
    rank = (size + 1) // 2
    cells = list(model.program.cells)
    for index in range(condition.hidden_widths[0]):
        cell = cells[index]
        observed = 0
        for count, rows in dense_trace(cell, inputs, (1 << size) - 1).occupied:
            observed += rows.bit_count()
            if observed >= rank:
                break
        table = ((1 << cell.activation_bits) - 1) ^ ((1 << count) - 1)
        cells[index] = replace(cell, activation=table)
    program = Program(model.program.n_inputs, tuple(cells), model.program.outputs)
    return replace(model, program=program, metadata=dict(model.metadata) | {"activation_init": "centered-threshold"})


def _condition_run(condition, data, model_path, *, checkpoint_dir, resume, probes):
    cpu, wall = process_time(), perf_counter()
    configuration = asdict(condition)
    initial = _build(condition, data.train[0][0])
    checkpoint = checkpoint_dir / f"{condition.name}.json.gz" if checkpoint_dir else None
    if resume and checkpoint is not None and checkpoint.exists():
        continuation = load_training_checkpoint(checkpoint, configuration=configuration, dataset=data.metadata)
        model, state, history = continuation.model, continuation.state, list(continuation.history)
    else:
        model, state, history = initial, None, []
    fixed_train = data.train[0][:4]
    if probes and not condition.sparse:
        from lrp.dense_diagnostics import dense_snapshot, dense_update_probe
    snapshots = []
    probe_cpu = 0.0

    def snapshot(executable, epoch):
        nonlocal probe_cpu
        if probes and not condition.sparse:
            started = process_time()
            snapshots.append({
                "epoch": epoch,
                **dense_snapshot(
                    executable, *fixed_train[0], initial=initial, credit_merge=condition.credit_merge,
                ),
            })
            probe_cpu += process_time() - started

    def observe(before_model, before_state, update, batch, number):
        if number != 1 and number not in (27, 54, 81, 108):
            return None
        inputs, labels = batch
        after_model = replace(before_model, program=update.state.program)
        result = update_loss_change(
            before_model, after_model, update.trace, inputs, labels, "multiclass", 32, communication=True,
        )
        if probes and not condition.sparse and number in (1, 54, 108):
            result["dense_replay"] = dense_update_probe(
                before_model, before_state, update.state, inputs, labels,
                credit_merge=condition.credit_merge, threshold=condition.threshold,
            )
        return result

    snapshots.extend(
        row["dense_snapshot"] for row in history if "dense_snapshot" in row and probes
    )
    if probes and not condition.sparse:
        snapshot(initial, 0)
        if history and not any(item["epoch"] == len(history) for item in snapshots):
            snapshot(model, len(history))
    for epoch_index in range(len(history), len(data.train)):
        model, report, state = train_one_epoch(
            model, data.train[epoch_index], data.validation, threshold=condition.threshold, margin=32,
            credit_merge=condition.credit_merge, propagate_inputs=condition.sparse,
            initial_state=state, return_state=True, class_diagnostics=True,
            curve_train_batches=fixed_train, observe_update=observe,
            flip_history=history[-1].get("flip_history") if history else None,
        )
        report["epoch"] = epoch_index + 1
        history.append(report)
        if checkpoint is not None:
            save_training_checkpoint(checkpoint, model, state, configuration=configuration,
                                     dataset=data.metadata, history=history)
        if probes and not condition.sparse:
            snapshot(model, epoch_index + 1)
            report["dense_snapshot"] = snapshots[-1]
            if checkpoint is not None:
                save_training_checkpoint(checkpoint, model, state, configuration=configuration,
                                         dataset=data.metadata, history=history)
        print(f"{condition.name} epoch {epoch_index+1}: "
              f"validation={report['final_validation']['accuracy']:.2%} "
              f"loss={report['final_validation']['mean_optimized_loss']:.3f} "
              f"cpu={report['training_cpu_seconds']:.2f}s", flush=True)
    if model_path is not None:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        save_model(model, model_path)
    final = history[-1]
    snapshots.sort(key=lambda item: item["epoch"])
    return {
        "configuration": configuration, "architecture": architecture_summary(initial),
        "final_architecture": architecture_summary(model),
        "epochs": len(history), "optimizer_updates": sum(row["optimizer_updates"] for row in history),
        "history": history, "snapshots": snapshots, "snapshot_cpu_seconds": probe_cpu,
        "model_path": str(model_path) if model_path is not None else None,
        "model_json_bytes": model_path.stat().st_size if model_path is not None else None,
        "final_train": final["final_train"], "final_validation": final["final_validation"],
        "training_cpu_seconds": sum(x["training_cpu_seconds"] for x in history),
        "training_wall_seconds": sum(x["training_wall_seconds"] for x in history),
        "worker_cpu_seconds": process_time() - cpu, "worker_wall_seconds": perf_counter() - wall,
        "worker_peak_rss_kib": getrusage(RUSAGE_SELF).ru_maxrss,
    }


def main():
    catalog = condition_catalog()
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--screen", action="store_true")
    selection.add_argument("--condition", action="append", choices=tuple(catalog))
    selection.add_argument("--shape", action="append", choices=tuple(SHAPES))
    parser.add_argument("--activation", choices=ACTIVATIONS)
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--credit", choices=CREDIT)
    parser.add_argument("--seed", action="append", type=int)
    parser.add_argument("--epochs", choices=(1, 5), type=int, default=1)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--validation-limit", type=int)
    parser.add_argument("--checkpoints-dir", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--probes", action="store_true")
    parser.add_argument("--models-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.batch_size != 512 or args.split_seed != 42 or args.order_seed != 4201:
        parser.error("Step 10 uses nominal batch size 512, split seed 42, and first order seed 4201")
    if args.resume and not args.checkpoints_dir:
        parser.error("--resume requires --checkpoints-dir")
    if not args.shape and any((args.activation, args.mode, args.credit)):
        parser.error("--activation, --mode, and --credit modify --shape conditions")
    if args.shape:
        activation, mode, credit = args.activation or "threshold", args.mode or "full", args.credit or "consensus"
        conditions = [
            StudyCondition(
                f"{name}-{activation}-{mode}-{credit}", widths, activation,
                mode, composition, head, credit,
            )
            for name in args.shape for widths, composition, head in (SHAPES[name],)
        ]
    else:
        names = ([f"{a}-{m}" for a in ACTIVATIONS for m in MODES]
                 + ["seq2-threshold-full", "seq2-random-full"]) if args.screen else args.condition
        conditions = [catalog[name] for name in names]
    seeds = args.seed or [42]
    selected = tuple(replace(c, name=f"{c.name}-{seed}", seed=seed) for seed in seeds for c in conditions)
    if len(set(c.name for c in selected)) != len(selected):
        parser.error("choose distinct conditions and seeds")
    data = prepare_epochs(
        args.data_dir, epochs=args.epochs, batch_size=512, split_seed=42, order_seed=4201,
        download=args.download, train_limit=args.train_limit, validation_limit=args.validation_limit,
    )
    run = partial(_condition_run, checkpoint_dir=args.checkpoints_dir, resume=args.resume, probes=args.probes)
    result = run_sweep(selected, data, args.workers, args.models_dir, run=run)
    write_report(args.output, result)


if __name__ == "__main__":
    main()
