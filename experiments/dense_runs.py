"""Shared process-local training loop for the dense MNIST studies."""

from collections import Counter
from dataclasses import asdict
from resource import RUSAGE_SELF, getrusage
from time import perf_counter, process_time

from lrp.architecture import architecture_summary, save_model

from .step11_metrics import evaluate
from .training_checkpoint import load_training_checkpoint, save_training_checkpoint


def train(condition, data, model_path, *, build, make_trainer, summarize, observe, turnover_type,
          checkpoint_dir, resume, save_first=None, record_proposals=True,
          serialize_memory=None, historic_memory_key=None):
    from lrp.learner import prepare_batch

    started_cpu, started_wall = process_time(), perf_counter()
    conf = asdict(condition)
    initial = build(condition)
    checkpoint = checkpoint_dir / f"{condition.name}.json.gz"
    if resume and checkpoint.is_file():
        saved = load_training_checkpoint(checkpoint, configuration=conf, dataset=data.metadata)
        model, state, history = saved.model, saved.state, list(saved.history)
        extra = saved.optimizer_memory
        if historic_memory_key is not None and history:
            extra = history[-1].get(historic_memory_key)
    else:
        model, state, history, extra = initial, None, [], None
    trainer = make_trainer(condition, model, state, extra)
    untrained = make_trainer(condition, initial, None, None)
    initial_banks = untrained.banks
    validation = tuple(map(prepare_batch, data.validation))
    training_probe = tuple(map(prepare_batch, data.train[0][:4]))
    independent_probe = prepare_batch(data.train[0][4]) if len(data.train[0]) > 4 else None
    initial_snapshot = summarize(untrained, training_probe, initial_banks)
    stages = Counter()
    for epoch in range(len(history), len(data.train)):
        started_epoch = perf_counter()
        epoch_cpu = epoch_wall = diagnostic_cpu = 0.0
        examples = 0
        stage = Counter()
        turnover = turnover_type(trainer)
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
            epoch_cpu += process_time() - cpu
            epoch_wall += perf_counter() - wall
            assay = process_time()
            adaptation, consecutive = turnover.record(update)
            diagnostic_cpu += process_time() - assay
            examples += len(batch[1])
            row = {
                "examples": len(batch[1]), "examples_seen": examples, "adaptation": adaptation,
                "flipped_entries": sum(adaptation[family].get("committed", 0) for family in ("mixer", "activation", "head")),
                "consecutive_reversals": consecutive,
            }
            if sampled:
                assay = process_time()
                next_batch = independent_probe
                if next_batch is None:
                    next_batch = training_probe[1] if number == 1 and len(training_probe) > 1 else training_probe[0]
                row["observations"] = observe(trainer, before, update, batch, next_batch)
                diagnostic_cpu += process_time() - assay
            batches.append(row)
            if number in quarter:
                record_checkpoint()

        final_train = evaluate(trainer, evaluation_batches)
        final_validation = checkpoints[-1]["validation"]
        fitted_snapshot = summarize(trainer, training_probe, initial_banks)
        history.append({
            "epoch": epoch + 1, "checkpoints": checkpoints, "batches": batches, "examples_seen": examples,
            "optimizer_updates": len(batches), "training_cpu_seconds": epoch_cpu, "training_wall_seconds": epoch_wall,
            "training_cpu_by_stage": dict(stage), "study_cpu_seconds": diagnostic_cpu,
            "evaluation_cpu_seconds": final_train["cpu_seconds"] + sum(
                c["validation"]["cpu_seconds"] + c["training_probe"]["cpu_seconds"] for c in checkpoints),
            "epoch_wall_seconds": perf_counter() - started_epoch, "snapshot": fitted_snapshot,
            "final_train": final_train, "final_validation": final_validation,
        })
        if hasattr(turnover, "epoch_summary"):
            history[-1]["entry_observations"] = turnover.epoch_summary()
        optimizer_memory = serialize_memory(trainer) if serialize_memory is not None else None
        if optimizer_memory is not None and historic_memory_key is not None:
            history[-1][historic_memory_key] = optimizer_memory
            optimizer_memory = None
        io = process_time()
        model, state = trainer.snapshot()
        save_training_checkpoint(checkpoint, model, state, configuration=conf, dataset=data.metadata, history=history,
                                 optimizer_memory=optimizer_memory)
        if epoch == 0 and save_first is not None:
            save_training_checkpoint(save_first / checkpoint.name, model, state, configuration=conf,
                                     dataset=data.metadata, history=history, optimizer_memory=optimizer_memory)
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
