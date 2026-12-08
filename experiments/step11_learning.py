"""Run the Step 11 matched computational-replacement comparisons."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, replace
from functools import partial
import os
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import perf_counter, process_time

_THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")
if __name__ == "__main__":
    for name in _THREADS:
        os.environ.setdefault(name, "1")

from lrp.architecture import architecture_summary, save_model
from lrp.dense_architecture import build_dense_classifier

from .epoch_data import prepare_epochs
from .io import add_data_arguments, write_report
from .step11_metrics import Turnover, evaluate, observe, snapshot
from .training_checkpoint import load_training_checkpoint, save_training_checkpoint


@dataclass(frozen=True)
class Condition:
    name: str
    generator: str = "greedy"
    criterion: str = "bit"
    width: int = 32
    depth: int = 1
    composition: str = "sequential"
    initialization: str = "random"
    seed: int = 42
    threshold: int = 32
    representation: str = "float32"
    historical_memory: str = "ordinary"


def catalog():
    cases = (Condition("greedy"), Condition("count-bit", "count"),
             Condition("count-free", "count", "free"), Condition("count-functional", "count", "functional"),
             Condition("threshold-functional", "threshold", "functional"),
             Condition("greedy-threshold-functional", "greedy-threshold", "functional"),
             Condition("count-threshold-functional", "count-threshold", "functional"))
    entries = {case.name: case for case in cases}
    for geometry, arguments in (
        ("wide", {"width": 128}),
        ("two-identity", {"depth": 2, "initialization": "identity"}),
    ):
        for case in cases:
            if case.name not in ("threshold-functional", "count-threshold-functional"):
                name = f"{case.name}-{geometry}"
                entries[name] = replace(case, name=name, **arguments)
    return entries


def build_for(condition):
    widths = (condition.width,) * condition.depth
    editable = condition.generator != "threshold"
    if condition.initialization == "random" and condition.composition == "sequential":
        return build_dense_classifier(784, widths, 10, 128, condition.seed,
                                      train_mixer=editable, train_activation=False)
    from lrp.learner import build_composed_classifier

    model = build_composed_classifier(784, widths, 10, 128, condition.seed,
                                      initialization=condition.initialization, composition=condition.composition)
    return model


def trainer_for(condition, model, state=None, *, pending_state=None):
    from lrp.learner import ArrayTrainer, CompositionTrainer

    cls = CompositionTrainer if condition.composition == "residual" else ArrayTrainer
    if condition.generator == "greedy":
        return cls(model, state=state)
    from lrp.rewrite11 import PendingRewriteTransition, rewrite_transition

    if condition.historical_memory == "pending":
        if (condition.depth, condition.generator, condition.criterion) != (1, "count", "free"):
            raise ValueError("pending rewrites are an experimental single-bank count-free control")
        return cls(model, state=state, bank_transition=PendingRewriteTransition(pending_state))
    return cls(model, state=state, bank_transition=rewrite_transition(condition.generator, condition.criterion))


def run(condition, data, model_path, *, checkpoint_dir, resume, save_first=None, record_proposals=True):
    from lrp.learner import prepare_batch

    started_cpu, started_wall = process_time(), perf_counter()
    conf = asdict(condition)
    initial = build_for(condition)
    checkpoint = checkpoint_dir / f"{condition.name}.json.gz"
    if resume and checkpoint.is_file():
        saved = load_training_checkpoint(checkpoint, configuration=conf, dataset=data.metadata)
        model, state, history = saved.model, saved.state, list(saved.history)
    else:
        model, state, history = initial, None, []
    pending_state = history[-1]["rewrite_memory"] if history and condition.historical_memory == "pending" else None
    trainer = trainer_for(condition, model, state, pending_state=pending_state)
    initial_banks = trainer_for(condition, initial).banks if state is not None else trainer.banks
    validation = tuple(map(prepare_batch, data.validation))
    training_probe = tuple(map(prepare_batch, data.train[0][:4]))
    initial_snapshot = snapshot(trainer_for(condition, initial), training_probe[0], initial_banks)
    stages = Counter()
    for epoch in range(len(history), len(data.train)):
        started_epoch = perf_counter()
        epoch_cpu = epoch_wall = diagnostic_cpu = 0.0
        examples = 0
        stage = Counter()
        turnover = Turnover(trainer)
        batches, checkpoints, evaluation_batches = [], [], []

        def record_checkpoint():
            checkpoints.append({
                "updates": len(batches), "examples_seen": examples, "cumulative_training_cpu_seconds": epoch_cpu,
                "elapsed_run_wall_seconds": perf_counter() - started_wall,
                "validation": evaluate(trainer, validation), "training_probe": evaluate(trainer, training_probe),
            })

        record_checkpoint()
        quarter = {(len(data.train[epoch]) * i + 3) // 4 for i in range(1, 5)}
        for number, packed in enumerate(data.train[epoch], 1):
            cpu, wall = process_time(), perf_counter()
            batch = prepare_batch(packed)
            stage["input_conversion"] += process_time() - cpu
            evaluation_batches.append(batch)
            sampled = record_proposals and (number == 1 or number in quarter)
            before = (trainer.banks, trainer.head_bits) if sampled else None
            update = trainer.step(batch, audit=False)
            stage.update(update.timing)
            adaptation, consecutive = turnover.record(update)
            epoch_cpu += process_time() - cpu
            epoch_wall += perf_counter() - wall
            examples += len(batch[1])
            row = {
                "examples": len(batch[1]), "examples_seen": examples, "adaptation": adaptation,
                "flipped_entries": sum(adaptation[family].get("committed", 0) for family in ("mixer", "activation", "head")),
                "consecutive_reversals": consecutive,
            }
            if sampled:
                assay = process_time()
                row["observations"] = observe(trainer, before, update, batch)
                diagnostic_cpu += process_time() - assay
            batches.append(row)
            if number in quarter:
                record_checkpoint()

        final_train = evaluate(trainer, evaluation_batches)
        final_validation = checkpoints[-1]["validation"]
        fitted_snapshot = snapshot(trainer, training_probe[0], initial_banks)
        history.append({
            "epoch": epoch + 1, "checkpoints": checkpoints, "batches": batches, "examples_seen": examples,
            "optimizer_updates": len(batches), "training_cpu_seconds": epoch_cpu, "training_wall_seconds": epoch_wall,
            "training_cpu_by_stage": dict(stage), "study_cpu_seconds": diagnostic_cpu,
            "evaluation_cpu_seconds": final_train["cpu_seconds"] + sum(
                c["validation"]["cpu_seconds"] + c["training_probe"]["cpu_seconds"] for c in checkpoints),
            "epoch_wall_seconds": perf_counter() - started_epoch, "snapshot": fitted_snapshot,
            "final_train": final_train, "final_validation": final_validation,
        })
        pending = getattr(trainer.bank_transition, "checkpoint_state", lambda: None)()
        if pending is not None:
            history[-1]["rewrite_memory"] = pending
        io = process_time()
        model, state = trainer.snapshot()
        save_training_checkpoint(checkpoint, model, state, configuration=conf, dataset=data.metadata, history=history)
        if epoch == 0 and save_first is not None:
            save_training_checkpoint(save_first / checkpoint.name, model, state, configuration=conf,
                                     dataset=data.metadata, history=history)
        stages["checkpoint_io"] += process_time() - io
        print(f"{condition.name} epoch {epoch + 1}: {final_validation['accuracy']:.2%} validation, "
              f"CE={final_validation['mean_cross_entropy']:.4f}, train CPU={epoch_cpu:.2f}s", flush=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    save_model(model, model_path)
    return {
        "configuration": conf, "architecture": architecture_summary(initial),
        "final_architecture": architecture_summary(model), "history": history,
        "epochs": len(history), "optimizer_updates": sum(e["optimizer_updates"] for e in history),
        "snapshots": [{"epoch": 0, **initial_snapshot}, *[
            {"epoch": e["epoch"], **e["snapshot"]} for e in history]],
        "checkpoint_path": str(checkpoint), "model_path": str(model_path),
        "final_train": history[-1]["final_train"], "final_validation": history[-1]["final_validation"],
        "training_cpu_seconds": sum(e["training_cpu_seconds"] for e in history),
        "training_wall_seconds": sum(e["training_wall_seconds"] for e in history),
        "worker_cpu_seconds": process_time() - started_cpu, "worker_wall_seconds": perf_counter() - started_wall,
        "worker_peak_rss_kib": getrusage(RUSAGE_SELF).ru_maxrss, "worker_stage_cpu_seconds": dict(stages),
    }


def main():
    from .parallel import run_sweep
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--condition", action="append", choices=catalog(), required=True)
    parser.add_argument("--seed", action="append", type=int)
    parser.add_argument("--epochs", type=int, choices=(1, 5), default=5)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--validation-limit", type=int)
    parser.add_argument("--checkpoints-dir", required=True, type=Path)
    parser.add_argument("--models-dir", required=True, type=Path)
    parser.add_argument("--first-epoch-dir", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-probes", action="store_true")
    args = parser.parse_args()
    names, seeds = args.condition, args.seed or [42]
    if len(set(names)) != len(names) or len(set(seeds)) != len(seeds):
        parser.error("configuration names and seeds must be distinct")
    options = catalog()
    conditions = tuple(replace(options[n], seed=s, name=f"{n}-{s}") for s in seeds for n in names)
    data = prepare_epochs(args.data_dir, batch_size=512, split_seed=42, order_seed=4201, epochs=args.epochs,
                          download=args.download, train_limit=args.train_limit, validation_limit=args.validation_limit)
    work = partial(run, checkpoint_dir=args.checkpoints_dir, resume=args.resume, save_first=args.first_epoch_dir,
                   record_proposals=not args.no_probes)
    result = run_sweep(conditions, data, args.workers, args.models_dir, run=work)
    result["environment"].update(numpy=np.__version__,
                                 numerical_libraries=np.__config__.show(mode="dicts").get("Build Dependencies", {}),
                                 thread_limits={key: os.getenv(key) for key in _THREADS})
    write_report(args.output, result)


if __name__ == "__main__":
    main()
