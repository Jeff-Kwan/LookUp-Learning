"""Matched dense supervision, propagation, and executable adaptation runs."""

import argparse
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import perf_counter, process_time

from lrp.architecture import architecture_summary, save_model
from lrp.composition import build_composition
from lrp.dense_architecture import build_dense_classifier
from lrp.dense_diagnostics import dense_snapshot, dense_update_probe
from lrp.diagnostics105 import mixer_probe, score_update
from lrp.training import train_one_epoch

from .epoch_data import prepare_epochs
from .mnist import add_data_arguments, write_report
from .run_sweep import run_sweep
from .training_checkpoint import load_training_checkpoint, save_training_checkpoint


@dataclass(frozen=True)
class Condition:
    name: str
    mode: str = "full"
    objective: str = "cross_entropy"
    credit_merge: str = "full-normalized"
    instruction_update: str = "independent"
    shape: str = "dense1"
    seed: int = 42
    threshold: int = 32


def catalog():
    conditions = [
        Condition(f"dense-{loss}-{mode}", mode, objective)
        for loss, objective in (("hinge", "multiclass"), ("ce", "cross_entropy"))
        for mode in ("frozen", "activation", "mixer", "full")
    ]
    conditions.extend((
        Condition("dense-allrival-full", objective="all_rival"),
        Condition("dense-hinge-mixer-centered", mode="mixer", objective="multiclass", shape="centered1"),
        Condition("dense-ce-full-bounded", credit_merge="bounded-normalized"),
        Condition("dense-ce-activation-bounded", mode="activation", credit_merge="bounded-normalized"),
        Condition("dense2-ce-full", shape="dense2"),
        Condition("dense2-ce-full-bounded", credit_merge="bounded-normalized", shape="dense2"),
        Condition("sparse4-ce-full", shape="sparse4"),
        Condition("sparse4-ce-bounded", credit_merge="bounded-normalized", shape="sparse4"),
        Condition("sparse2-ce-full", shape="sparse2"),
        Condition("sparse2-hinge-consensus", objective="multiclass", credit_merge="consensus", shape="sparse2"),
    ))
    for mode in ("mixer", "full"):
        for adaptation in ("top-one", "greedy"):
            conditions.append(Condition(f"dense-ce-{mode}-{adaptation}", mode, instruction_update=adaptation))
    conditions.extend((
        Condition("dense-ce-full-conditional", instruction_update="conditional"),
        Condition("dense-ce-full-top-one-conditional", instruction_update="top-one-conditional"),
        Condition("dense-ce-full-greedy-conditional", instruction_update="greedy-conditional"),
        Condition("dense-ce-full-top-one-bounded", credit_merge="bounded-normalized", instruction_update="top-one"),
    ))
    return {condition.name: condition for condition in conditions}


STAGES = {
    "loss": tuple(f"dense-{loss}-{mode}" for loss in ("hinge", "ce") for mode in ("frozen", "activation", "mixer", "full")),
    "credit": ("dense-ce-full-bounded", "dense-ce-activation-bounded", "dense2-ce-full", "dense2-ce-full-bounded",
               "sparse4-ce-full", "sparse4-ce-bounded"),
    "mixer": ("dense-ce-mixer-top-one", "dense-ce-full-top-one"),
    "coherence": ("dense-ce-full-conditional", "dense-ce-full-top-one-conditional"),
}


def build_condition(condition):
    if condition.shape.startswith("sparse"):
        return build_composition(784, (128,) * int(condition.shape[-1]), 10, 128, condition.seed)
    model = build_dense_classifier(
        784, (32,) * int(condition.shape[-1]), 10, 128, condition.seed,
        activation="threshold", train_mixer=condition.mode in ("mixer", "full"),
        train_activation=condition.mode in ("activation", "full"),
    )
    if condition.shape == "centered1":
        from lrp.centered105 import center_threshold_body

        model = center_threshold_body(model)
    return model


def _run(condition, data, model_path, *, checkpoint_dir, resume, probes):
    started_cpu, started_wall = process_time(), perf_counter()
    configuration = asdict(condition)
    initial = build_condition(condition)
    dense = initial.program.has_dense_receivers
    checkpoint = checkpoint_dir / f"{condition.name}.json.gz"
    if resume and checkpoint.is_file():
        restored = load_training_checkpoint(checkpoint, configuration=configuration, dataset=data.metadata)
        model, state, history = restored.model, restored.state, list(restored.history)
    else:
        model, state, history = initial, None, []
    train_probe = data.train[0][:4]
    snapshot_cpu = 0.0
    snapshots = []
    replayed_bulk = False

    def snapshot(executable, epoch):
        nonlocal snapshot_cpu
        started = process_time()
        result = {"epoch": epoch, **dense_snapshot(executable, *train_probe[0], initial=initial)}
        snapshot_cpu += process_time() - started
        return result

    if probes and dense:
        snapshots = [snapshot(initial, 0), *(row["snapshot"] for row in history if "snapshot" in row)]

    def observe(before_model, before_state, update, batch, number):
        nonlocal replayed_bulk
        monitor = number in (1, 27, 54, 81, 108)
        adaptation = update.adaptation_profile
        first_mixer_update = (
            dense and probes and not replayed_bulk and adaptation is not None and adaptation.mixer.committed > 0
        )
        if not (monitor or first_mixer_update):
            return None
        inputs, labels = batch
        result = score_update(before_model, update, inputs, labels, objective=condition.objective)
        if probes and dense and (first_mixer_update or number in (54, 108)):
            replayed_bulk |= first_mixer_update
            result["dense_replay"] = dense_update_probe(
                before_model, before_state, update.state, inputs, labels, weights=update.fitting_weights,
                preferences=update.preferences, credit_merge=condition.credit_merge,
                threshold=condition.threshold, sample_limit=4, objective=condition.objective, compare_metrics=True,
            )
            result["mixer_geometry"] = mixer_probe(before_state, update, len(labels), threshold=condition.threshold)
        return result

    for epoch in range(len(history), len(data.train)):
        replayed_bulk = False
        model, report, state = train_one_epoch(
            model, data.train[epoch], data.validation, objective=condition.objective,
            margin=32, threshold=condition.threshold, credit_merge=condition.credit_merge,
            instruction_update=condition.instruction_update, common_metrics=True,
            initial_state=state, return_state=True, class_diagnostics=True,
            curve_train_batches=train_probe, observe_update=observe, propagate_inputs=False,
            flip_history=history[-1].get("flip_history") if history else None,
        )
        report["epoch"] = epoch + 1
        if probes and dense:
            report["snapshot"] = snapshot(model, epoch + 1)
            snapshots.append(report["snapshot"])
        history.append(report)
        save_training_checkpoint(checkpoint, model, state, configuration=configuration,
                                 dataset=data.metadata, history=history)
        result = report["final_validation"]
        print(f"{condition.name} epoch {epoch + 1}: validation={result['accuracy']:.2%} "
              f"CE={result['mean_cross_entropy']:.3f} hinge={result['mean_max_hinge']:.3f} "
              f"cpu={report['training_cpu_seconds']:.2f}s", flush=True)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    save_model(model, model_path)
    return {
        "configuration": configuration, "architecture": architecture_summary(initial),
        "final_architecture": architecture_summary(model), "history": history, "snapshots": snapshots,
        "epochs": len(history), "optimizer_updates": sum(row["optimizer_updates"] for row in history),
        "snapshot_cpu_seconds": snapshot_cpu, "model_path": str(model_path),
        "model_json_bytes": model_path.stat().st_size, "checkpoint_path": str(checkpoint),
        "final_train": history[-1]["final_train"], "final_validation": history[-1]["final_validation"],
        "training_cpu_seconds": sum(row["training_cpu_seconds"] for row in history),
        "training_wall_seconds": sum(row["training_wall_seconds"] for row in history),
        "worker_cpu_seconds": process_time() - started_cpu, "worker_wall_seconds": perf_counter() - started_wall,
        "worker_peak_rss_kib": getrusage(RUSAGE_SELF).ru_maxrss,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    select = parser.add_mutually_exclusive_group(required=True)
    select.add_argument("--stage", choices=tuple(STAGES))
    select.add_argument("--condition", choices=tuple(catalog()), action="append")
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--epochs", type=int, choices=(1, 5), default=1)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--probes", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--validation-limit", type=int)
    parser.add_argument("--checkpoints-dir", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.batch_size, args.split_seed, args.order_seed) != (512, 42, 4201):
        parser.error("use nominal batch size 512, split seed 42, and first order seed 4201")
    names = args.condition or STAGES[args.stage]
    seeds = args.seed or [42]
    if len(set(names)) != len(names) or len(set(seeds)) != len(seeds):
        parser.error("condition names and seeds must be distinct")
    conditions = catalog()
    selected = tuple(replace(conditions[name], name=f"{name}-{seed}", seed=seed)
                     for seed in seeds for name in names)
    data = prepare_epochs(
        args.data_dir, epochs=args.epochs, batch_size=512, split_seed=42, order_seed=4201,
        download=args.download, train_limit=args.train_limit, validation_limit=args.validation_limit,
    )
    run = partial(_run, checkpoint_dir=args.checkpoints_dir, resume=args.resume, probes=args.probes)
    result = run_sweep(selected, data, args.workers, args.models_dir, run=run)
    write_report(args.output, result)


if __name__ == "__main__":
    main()
