"""Run the fixed-protocol Step 10.6 array experiments and save complete state."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, replace
from functools import partial
import os
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import perf_counter, process_time

# The dataset loader can import NumPy while these entry-point imports resolve.
_THREAD_LIMITS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")
if __name__ == "__main__":
    for _variable in _THREAD_LIMITS:
        os.environ.setdefault(_variable, "1")

from lrp.architecture import architecture_summary, save_model

from .epoch_data import prepare_epochs
from .mnist import add_data_arguments, write_report
from .run_sweep import run_sweep
from .step105_learning import Condition, build_condition
from .training_checkpoint import load_training_checkpoint, save_training_checkpoint


@dataclass(frozen=True)
class ArrayCondition(Condition):
    representation: str = "q16"
    pressure_policy: str = "original"


def catalog():
    rows = []

    def add(representation, mode, instruction, policy="original", *, shape="dense1", merge="bounded"):
        suffix = "" if policy == "original" else f"-{policy}"
        depth = "" if shape == "dense1" else f"-{shape}"
        name = f"{representation}-{mode}-{instruction}{suffix}{depth}"
        if shape != "dense1":
            name += f"-{merge}"
        rows.append(ArrayCondition(name, mode, credit_merge=f"{merge}-normalized",
                                   instruction_update=instruction, shape=shape,
                                   representation=representation, pressure_policy=policy))

    for instruction in ("independent", "top-one", "greedy"):
        for mode in ("mixer", "full"):
            for representation in ("q16", "float64"):
                add(representation, mode, instruction)
    for instruction in ("conditional", "top-one-conditional", "greedy-conditional"):
        for representation in ("q16", "float64"):
            add(representation, "full", instruction)
    for representation in ("q16", "float64"):
        for merge in ("full", "bounded"):
            add(representation, "full", "independent", shape="dense2", merge=merge)
    for instruction in ("top-one", "greedy"):
        add("float64", "full", instruction, shape="dense2")
    for policy in ("residual", "invalidation", "decay"):
        for mode in ("mixer", "full"):
            add("float64", mode, "greedy", policy)
        add("float64", "full", "greedy-conditional", policy)
    for mode in ("mixer", "full"):
        add("float64", mode, "independent", "decay")
    return {r.name: r for r in rows}


STAGES = {
    "q16-completion": ("q16-mixer-greedy", "q16-full-conditional", "q16-full-greedy", "q16-full-greedy-conditional"),
    "precision": ("float64-mixer-top-one", "float64-mixer-independent"),
    "depth": ("float64-full-independent-dense2-full", "float64-full-independent-dense2-bounded"),
    "reconciliation": ("float64-mixer-greedy", "float64-mixer-greedy-residual", "float64-mixer-greedy-invalidation",
                       "float64-mixer-independent-decay", "float64-mixer-greedy-decay"),
}


def _run(condition, data, model_path, *, checkpoint_dir, resume, probes, model_factory=build_condition,
         trainer_factory=None, batch_diagnostic=None):
    from lrp.learning106 import prepare_batch

    from .step106_equivalence import trainer_for
    from .step106_metrics import Turnover, evaluate, observe, snapshot

    started_cpu, started_wall = process_time(), perf_counter()
    configuration = asdict(condition)
    if trainer_factory is not None:
        trainer_for = trainer_factory
    initial = model_factory(condition)
    checkpoint = checkpoint_dir / f"{condition.name}.json.gz"
    if resume and checkpoint.is_file():
        restored = load_training_checkpoint(checkpoint, configuration=configuration, dataset=data.metadata)
        model, state, history = restored.model, restored.state, list(restored.history)
    else:
        model, state, history = initial, None, []
    fixed = condition.representation == "q16"
    trainer = trainer_for(condition, model, state=state, fixed=fixed, pressure_policy=condition.pressure_policy)
    initial_banks = trainer_for(condition, initial, fixed=fixed).banks if state else trainer.banks
    stages = Counter()
    validation = tuple(map(prepare_batch, data.validation))
    training_probe = tuple(map(prepare_batch, data.train[0][:4]))
    stages["fixed_monitor_conversion"] = process_time() - started_cpu
    initial_snapshot = snapshot(trainer_for(condition, initial, fixed=fixed), training_probe[0], initial_banks)

    for epoch in range(len(history), len(data.train)):
        started_epoch = perf_counter()
        epoch_cpu, epoch_wall, diagnostic_cpu = 0.0, 0.0, 0.0
        examples = 0
        stage = Counter()
        turnover = Turnover(trainer, history[-1]["flip_history"] if history else None)
        batches, checkpoints = [], []
        evaluation_batches = []

        def record_checkpoint():
            monitor_started = perf_counter()
            checkpoints.append({
                "updates": len(batches), "examples_seen": examples,
                "cumulative_training_cpu_seconds": epoch_cpu,
                "elapsed_run_wall_seconds": perf_counter() - started_wall,
                "validation": evaluate(trainer, validation), "training_probe": evaluate(trainer, training_probe),
                "evaluation_wall_seconds": perf_counter() - monitor_started,
            })

        record_checkpoint()
        epoch_size = len(data.train[epoch])
        quarter = {((epoch_size * i + 3) // 4) for i in range(1, 5)}
        for number, packed in enumerate(data.train[epoch], 1):
            cpu, wall = process_time(), perf_counter()
            batch = prepare_batch(packed)
            stage["input_conversion"] += process_time() - cpu
            evaluation_batches.append(batch)
            sampled = probes and (number == 1 or number in quarter)
            before = (trainer.banks, trainer.head_bits) if sampled else None
            # Audit uses the same normal executable proposal. Its extra residual
            # calculation is separated from the training cost when retained
            # pressure depends on the original pre-edit evidence.
            update = trainer.step(batch, audit=sampled)
            stage.update(update.timing)
            adaptation = turnover.record(update)
            audit_only = adaptation["residual_cpu_seconds"] if sampled and condition.pressure_policy in (
                "original", "decay"
            ) else 0.0
            diagnostic_cpu += audit_only
            stage["audit_only"] += audit_only
            epoch_cpu += process_time() - cpu - audit_only
            epoch_wall += perf_counter() - wall
            examples += len(batch[1])
            families = ("mixer", "activation", "head")
            row = {"examples": len(batch[1]), "examples_seen": examples, "adaptation": adaptation}
            for counter, key in (("flipped_entries", "committed"), ("reversals", "reversals"),
                                 ("consecutive_reversals", "consecutive_reversals")):
                row[counter] = sum(adaptation[f][key] for f in families)
            if sampled:
                assay = process_time()
                row["observations"] = observe(trainer, before, update, batch)
                if batch_diagnostic is not None:
                    row["observations"].update(batch_diagnostic(trainer, update))
                diagnostic_cpu += process_time() - assay
            batches.append(row)
            if number in quarter:
                record_checkpoint()

        final_train = evaluate(trainer, evaluation_batches)
        final_validation = checkpoints[-1]["validation"]
        fitted_snapshot = snapshot(trainer, training_probe[0], initial_banks)
        record = {
            "epoch": epoch + 1, "checkpoints": checkpoints, "batches": batches, "examples_seen": examples,
            "optimizer_updates": len(batches), "training_cpu_seconds": epoch_cpu, "training_wall_seconds": epoch_wall,
            "training_cpu_by_stage": dict(stage), "study_cpu_seconds": diagnostic_cpu,
            "evaluation_cpu_seconds": final_train["cpu_seconds"] + sum(
                c["validation"]["cpu_seconds"] + c["training_probe"]["cpu_seconds"] for c in checkpoints),
            "evaluation_wall_seconds": final_train["wall_seconds"] + sum(c["evaluation_wall_seconds"] for c in checkpoints),
            "epoch_wall_seconds": perf_counter() - started_epoch, "snapshot": fitted_snapshot,
            "flip_history": turnover.history(), "final_train": final_train, "final_validation": final_validation,
        }
        history.append(record)
        io = process_time()
        model, state = trainer.snapshot()
        save_training_checkpoint(checkpoint, model, state, configuration=configuration,
                                 dataset=data.metadata, history=history)
        stages["checkpoint_io"] += process_time() - io
        print(f"{condition.name} epoch {epoch + 1}: {final_validation['accuracy']:.2%} validation, "
              f"CE={final_validation['mean_cross_entropy']:.4f}, train CPU={epoch_cpu:.2f}s", flush=True)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    save_model(model, model_path)
    return {
        "configuration": configuration, "architecture": architecture_summary(initial),
        "final_architecture": architecture_summary(model), "history": history,
        "epochs": len(history), "optimizer_updates": sum(row["optimizer_updates"] for row in history),
        "snapshots": [{"epoch": 0, **initial_snapshot}, *[
            {"epoch": row["epoch"], **row["snapshot"]} for row in history]],
        "checkpoint_path": str(checkpoint), "model_path": str(model_path), "model_json_bytes": model_path.stat().st_size,
        "final_train": history[-1]["final_train"], "final_validation": history[-1]["final_validation"],
        "training_cpu_seconds": sum(row["training_cpu_seconds"] for row in history),
        "training_wall_seconds": sum(row["training_wall_seconds"] for row in history),
        "worker_cpu_seconds": process_time() - started_cpu, "worker_wall_seconds": perf_counter() - started_wall,
        "worker_peak_rss_kib": getrusage(RUSAGE_SELF).ru_maxrss, "worker_stage_cpu_seconds": dict(stages),
    }


def main():
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    choose = parser.add_mutually_exclusive_group(required=True)
    choose.add_argument("--stage", choices=STAGES)
    choose.add_argument("--condition", choices=catalog(), action="append")
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--epochs", type=int, choices=(1, 5), default=5)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--probes", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--validation-limit", type=int)
    parser.add_argument("--models-dir", required=True, type=Path)
    parser.add_argument("--checkpoints-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if (args.batch_size, args.split_seed, args.order_seed) != (512, 42, 4201):
        parser.error("use the fixed batch-512, split-42, order-4201 protocol")
    names, seeds = args.condition or STAGES[args.stage], args.seed or [42]
    if len(set(names)) != len(names) or len(set(seeds)) != len(seeds):
        parser.error("condition names and seeds must be distinct")
    options = catalog()
    conditions = tuple(replace(options[name], name=f"{name}-{seed}", seed=seed) for seed in seeds for name in names)
    data = prepare_epochs(args.data_dir, batch_size=512, split_seed=42, order_seed=4201, epochs=args.epochs,
                          download=args.download, train_limit=args.train_limit, validation_limit=args.validation_limit)
    work = partial(_run, checkpoint_dir=args.checkpoints_dir, resume=args.resume, probes=args.probes)
    result = run_sweep(conditions, data, args.workers, args.models_dir, run=work)
    cpu_model = next((line.partition(":")[2].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                      if line.startswith("model name")), "") if Path("/proc/cpuinfo").exists() else ""
    result["environment"].update(
        cpu_model=cpu_model, numpy=np.__version__, numpy_build=np.__config__.show(mode="dicts").get("Build Dependencies", {}),
        thread_limits={var: os.getenv(var) for var in _THREAD_LIMITS},
    )
    write_report(args.output, result)


if __name__ == "__main__":
    main()
