"""Measure the active learner and the frozen Step 10.7 NumPy reference."""

import argparse
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from time import process_time


def _digest_array(array):
    return sha256(array.tobytes(order="C")).hexdigest() if array is not None else None


def _digest_json(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return sha256(encoded).hexdigest()


def _trace_signature(update):
    bank_fields = ("mixer_edits", "activation_edits", "mixer_eligible", "activation_eligible",
                   "mixer_pressure", "activation_pressure")
    head_fields = ("accepted", "eligible", "pressure")
    return {
        "forward": _digest_json(update.forward.packed()),
        "credit": {field: [_digest_array(x) for x in getattr(update, field)]
                   for field in ("fitting", "numerators", "masses")},
        "evidence": [[_digest_array(x) for x in bank] for bank in update.evidence[:-1]]
                    + [_digest_array(update.evidence[-1])],
        "bank_choices": [[_digest_array(getattr(fit, field)) for field in bank_fields]
                         for fit in update.dense_results],
        "head_choices": [_digest_array(getattr(update.head_result, field)) for field in head_fields],
    }


def _worker(root, backend, repeat):
    from experiments.epoch_data import prepare_epochs
    from experiments.training_checkpoint import load_training_checkpoint
    from lrp.architecture import model_to_payload

    if backend == "reference":
        from lrp.composition107 import CompositionTrainer
        from lrp.learning106 import ArrayTrainer, prepare_batch
    else:
        from lrp.learner import ArrayTrainer, CompositionTrainer, prepare_batch
    data = prepare_epochs(root / "data/mnist", batch_size=512, split_seed=42, order_seed=4201,
                          epochs=1, train_limit=1240, validation_limit=1)
    batches = tuple(map(prepare_batch, data.train[0]))
    saved = root / "experiments/results/step107-checkpoints/epoch5"
    cases = {
        "shallow": ("f32-one-bounded-greedy-42", ArrayTrainer),
        "residual": ("f32-four-bounded-greedy-residual-zero-correction-42", CompositionTrainer),
    }

    def build(checkpoint, cls, state):
        semantic = dict(fixed=False, precision="float32", backward="bounded", allocation="greedy") if backend == "reference" else {}
        return cls(checkpoint.model, state=state, **semantic)

    result = {}
    for name, (stem, cls) in cases.items():
        cp = load_training_checkpoint(saved / f"{stem}.json.gz")
        timings = []
        for _ in range(repeat):
            trainer = build(cp, cls, cp.state)
            started = process_time()
            row = trainer.step(batches[0])
            timings.append(process_time() - started)
        resumed = build(cp, cls, cp.state)
        traced = [_trace_signature(resumed.step(batch)) for batch in batches]
        model, state = resumed.snapshot()
        result[name] = {
            "backend": backend, "timings_cpu": timings, "median_batch_cpu_seconds": statistics.median(timings),
            "steps": traced,
            "executable": _digest_json(model_to_payload(model)),
            "pressure": _digest_json(state.pressures),
            "resumed_batches": [len(labels) for _, labels in batches],
        }
    return result


def _endpoint_checks(root, active_dir):
    from experiments.training_checkpoint import load_training_checkpoint
    from lrp.architecture import model_to_payload

    older = root / "experiments/results/step107-checkpoints/epoch5"
    rows = []
    for seed in (42, 43, 44):
        ref = load_training_checkpoint(older / f"f32-one-bounded-greedy-{seed}.json.gz")
        act = load_training_checkpoint(active_dir / f"greedy-{seed}.json.gz", dataset=ref.dataset)
        if ref.model != act.model or ref.state != act.state or ref.completed_epochs != act.completed_epochs:
            raise AssertionError(f"endpoint mismatch at circuit seed {seed}")
        validation_correct = [epoch["final_validation"]["correct"] for epoch in act.history]
        if [epoch["final_validation"]["correct"] for epoch in ref.history] != validation_correct:
            raise AssertionError(f"validation trajectory mismatch at circuit seed {seed}")
        rows.append({
            "seed": seed, "epochs": act.completed_epochs, "validation_correct": validation_correct,
            "architecture": _digest_json(model_to_payload(act.model)), "pressure": _digest_json(act.state.pressures),
            "reference_training_cpu_seconds": sum(e["training_cpu_seconds"] for e in ref.history),
            "active_training_cpu_seconds": sum(e["training_cpu_seconds"] for e in act.history),
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--epoch5-dir", type=Path, default=Path("experiments/results/step11-checkpoints/epoch5"),
                        help="location of the three completed Step 11 baseline checkpoints")
    parser.add_argument("--worker", choices=("reference", "active"), help=argparse.SUPPRESS)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    root = args.root.resolve()
    if args.worker:
        print(json.dumps(_worker(root, args.worker, args.repeats)))
        return
    if args.output is None:
        parser.error("--output is required")
    source = Path(__file__).resolve()
    with TemporaryDirectory(prefix="lrp-step107-") as folder:
        files = subprocess.check_output(
            ["git", "archive", "step107-research", "lrp", "experiments/epoch_data.py", "experiments/training_checkpoint.py"],
            cwd=root,
        )
        with tarfile.open(fileobj=io.BytesIO(files), mode="r:") as tar:
            tar.extractall(folder, filter="data")
        backends = {}
        for name, imports in (("reference", folder), ("active", root)):
            environment = dict(os.environ, PYTHONPATH=str(imports))
            options = [sys.executable, str(source), "--worker", name, "--root", str(root), "--repeats", str(args.repeats)]
            backends[name] = json.loads(subprocess.check_output(options, env=environment, cwd=imports))
    checked = ("steps", "executable", "pressure")
    for case, ref in backends["reference"].items():
        act = backends["active"][case]
        for field in checked:
            if ref[field] != act[field]:
                raise AssertionError((case, field, ref[field], act[field]))
    from experiments.io import write_report

    write_report(args.output, {
        "archive": "step107-research", "matched_fields": checked, "cases": backends,
        "five_epoch_baseline": _endpoint_checks(root, args.epoch5_dir),
    })


if __name__ == "__main__":
    main()
