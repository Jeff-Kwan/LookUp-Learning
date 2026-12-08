"""Recover installed-batch perturbations for archived Step 10 runs."""

import argparse
from dataclasses import asdict, dataclass, replace
import gzip
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

from lrp.architecture import load_model
from lrp.diagnostics import update_loss_change
from lrp.optimization import initialize_state
from lrp.training import train_batch

from .epoch_data import ORDER_METADATA, prepare_epochs
from .mnist import write_report
from .run_sweep import run_sweep
from .step10_learning import StudyCondition, _build
from .training_checkpoint import load_training_checkpoint, save_training_checkpoint


UPDATES = (1, 27, 54, 81, 108)
LOSS_KEYS = ("examples", "before_loss", "after_loss", "delta")
DATA_KEYS = ("split_seed", "order_seed", "nominal_batch_size", "train_examples", "validation_examples", *ORDER_METADATA)


@dataclass(frozen=True)
class Replay:
    condition: StudyCondition
    executable: Path
    expected: tuple[dict[int, dict], ...]

    @property
    def name(self) -> str:
        return self.condition.name


def _replay(case, data, _model_path, *, cache_dir, source_digest):
    worker_started = process_time()
    path = cache_dir / f"{case.name}.json" if cache_dir is not None else None
    if path is not None and path.is_file():
        cached = json.loads(path.read_text())
        if (cached["source_digest"] == source_digest
                and cached["result"]["model_sha256"] == _digest(case.executable)):
            return cached["result"]
    c = case.condition
    model = _build(c, data.train[0][0])
    trainable = model.program.trainable_signals
    checkpoint = path.with_name(f"{case.name}-state.json.gz") if path is not None else None
    configuration = asdict(c) | {"archive_sha256": source_digest}
    history = []
    if checkpoint is not None and checkpoint.is_file():
        restored = load_training_checkpoint(checkpoint, configuration=configuration, dataset=data.metadata)
        state = restored.state
        history.extend(restored.history)
    else:
        state = initialize_state(model.program, trainable)
    for epoch in range(len(history), len(case.expected)):
        batches = data.train[epoch]
        state, samples, training_cpu = _replay_epoch(model, state, batches, c, trainable, case.expected[epoch], epoch)
        history.append({"samples": samples, "training_cpu_seconds": training_cpu})
        if checkpoint is not None:
            current = replace(model, program=state.program)
            save_training_checkpoint(checkpoint, current, state, configuration=configuration,
                                     dataset=data.metadata, history=history)
        print(f"Verified {case.name} epoch {epoch + 1} and {len(samples)} installed updates.", flush=True)
    samples = [sample for epoch in history for sample in epoch["samples"]]
    loaded = load_model(case.executable)
    if loaded != replace(model, program=state.program):
        raise ValueError(f"{case.name} final executable disagrees with the archived model")
    result = {
        "condition": c.name, "model_path": str(case.executable),
        "model_sha256": _digest(case.executable),
        "epochs": len(history), "optimizer_updates": sum(len(batches) for batches in data.train),
        "verified_loss_samples": len(samples), "verified_final_executable": True, "samples": samples,
        "training_cpu_seconds": sum(row["training_cpu_seconds"] for row in history),
        "worker_cpu_seconds": process_time() - worker_started,
    }
    if path is not None:
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps({"source_digest": source_digest, "result": result}))
        temporary.replace(path)
    print(f"Verified {case.name} and {len(samples)} installed updates.", flush=True)
    return result


def _replay_epoch(model, state, batches, condition, trainable, expected, epoch):
    training_cpu = 0.0
    samples = []
    for number, (inputs, labels) in enumerate(batches, 1):
        started = process_time()
        # The wishes at raw input signals are never used for any fitting.
        update = train_batch(model, state, inputs, labels, threshold=condition.threshold, margin=32,
                             credit_merge=condition.credit_merge, propagate_inputs=False)
        training_cpu += process_time() - started
        if number in expected:
            current = replace(model, program=update.state.program)
            observed = update_loss_change(model, current, update.trace, inputs, labels,
                                          "multiclass", 32, communication=True)
            archived = expected[number]
            if any(observed[key] != archived[key] for key in LOSS_KEYS):
                raise ValueError(f"{condition.name} epoch {epoch + 1}, update {number} disagrees with archived loss")
            start = model.program.n_inputs
            flipped = sum(
                (state.program.cells[signal - start].table
                 ^ update.state.program.cells[signal - start].table).bit_count()
                for signal in trainable
            )
            if flipped != archived["flipped_entries"]:
                raise ValueError(f"{condition.name} epoch {epoch + 1}, update {number} disagrees with archived table flips")
            fractions = observed["changed_signal_fractions"]
            changed = {
                stage: round(fractions[stage] * width * len(labels))
                for stage, width in zip(model.layer_names, model.layer_widths, strict=True)
            }
            samples.append({
                "epoch": epoch + 1, "update": number, "global_update": epoch * len(batches) + number,
                "flipped_entries": flipped, "changed_signal_positions": changed, **observed,
            })
        state = update.state
    return state, samples, training_cpu


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--cache-dir", type=Path, help="retain verified epochs and their optimizer state for continuation")
    args = parser.parse_args()
    with gzip.open(args.archive, "rt", encoding="utf-8") as stream:
        source = json.load(stream)
    if args.cache_dir is not None:
        args.cache_dir.mkdir(parents=True, exist_ok=True)
    source_digest = _digest(args.archive)
    d = source["dataset"]
    epoch_count = len(d["order_seeds"])
    data = prepare_epochs(args.data_dir, epochs=epoch_count, batch_size=d["nominal_batch_size"],
                          split_seed=d["split_seed"], order_seed=d["order_seed"],
                          train_limit=d["train_examples"], validation_limit=d["validation_examples"])
    if any(data.metadata[key] != d[key] for key in DATA_KEYS):
        raise ValueError("dataset order or partition does not match the archive")
    cases = []
    for run in source["runs"]:
        if run["epochs"] != epoch_count or run["optimizer_updates"] != 108 * epoch_count:
            raise ValueError("expected complete archived epochs with 108 updates each")
        expected = tuple({
            number: epoch["batches"][number - 1]["observations"] | {
                "flipped_entries": epoch["batches"][number - 1]["flipped_entries"],
            }
            for number in UPDATES
        } for epoch in run["history"])
        c = StudyCondition(**(run["configuration"] | {"hidden_widths": tuple(run["configuration"]["hidden_widths"])}))
        cases.append(Replay(c, Path(run["model_path"]), expected))
    run = partial(_replay, cache_dir=args.cache_dir, source_digest=source_digest)
    result = run_sweep(tuple(cases), data, args.workers, None, run=run)
    result["source_archive"] = str(args.archive)
    result["source_archive_sha256"] = source_digest
    result["sampled_updates"] = UPDATES
    write_report(args.output, result)
    print(f"Verified {len(cases)} executables and {len(cases) * len(UPDATES) * epoch_count} matched update losses and flip counts.")


if __name__ == "__main__":
    main()
