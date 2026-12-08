"""Verify the pre-numerical architecture refactor against tagged Step 12."""

import argparse
import gzip
from hashlib import sha256
from importlib import import_module
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import tarfile
from time import process_time

CASES = ("dense-lut-42", "dense-two-42", "dense-activation-42", "dense-fixed-42")


def _digest(value):
    return sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def _array(value):
    return None if value is None else sha256(value.tobytes(order="C")).hexdigest()


def _executable(model):
    program = model.program
    cells = []
    for cell in program.cells:
        if hasattr(cell, "mixer"):
            cells.append((cell.sources, cell.mixer, cell.activation, cell.train_mixer, cell.train_activation))
        else:
            cells.append((cell.sources, cell.table))
    return _digest((program.n_inputs, cells, program.outputs, model.classes, model.votes_per_class, model.hidden_widths))


def _updates(row):
    return {
        "packed_forward": _digest(row.forward.packed()),
        "count_arrays": [_array(bank.counts) for bank in row.forward.banks],
        "class_scores": _array(row.forward.head.scores),
        "fitting": [_array(x) for x in row.fitting[:-1]],
        "head_cases": [_array(row.fitting[-1].zero), _array(row.fitting[-1].one)],
        "body_evidence": [[_array(x) for x in layer] for layer in row.evidence[:-1]],
        "conditional_evidence": [_array(fit.activation_evidence) for fit in row.dense_results],
        "head_evidence": _array(row.evidence[-1]),
        "mixer_edits": [_array(x.mixer_edits) for x in row.dense_results],
        "receiving_edits": [_array(x.activation_edits) for x in row.dense_results],
        "head_edits": _array(row.head_result.accepted),
    }


def _worker(namespace, root):
    learner = import_module(f"{namespace}.learner")
    architecture = import_module(f"{namespace}.architecture")
    optimizer = import_module(f"{namespace}.inertia")
    dataset = import_module("experiments.epoch_data")
    batches = dataset.prepare_epochs(root / "data/mnist", batch_size=512, split_seed=42,
                                    order_seed=4201, epochs=1, train_limit=1240, validation_limit=1)
    train = tuple(map(learner.prepare_batch, batches.train[0]))
    output = {}
    for case in CASES:
        path = root / f"experiments/results/step12-checkpoints/epoch5/{case}.json.gz"
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            saved = json.load(stream)
        model = architecture.model_from_payload(saved["model"])
        state = optimizer.OptimizerState(model.program, tuple(tuple(x) for x in saved["pressures"]))
        config = saved["configuration"]
        warm = learner.build_programmable_classifier(
            784, (128,) * config["depth"], 10, config["seed"], train_mixer=config["train_mixer"],
            train_activation=config["train_activation"], initialization=config["initialization"],
        )
        controls = {"conditional": config["train_mixer"] and config["train_activation"]} if namespace == "lrp" else {}
        trainer = learner.ArrayTrainer(model, state=state, **controls)
        steps, timings = [], []
        for batch in train:
            started = process_time()
            update = trainer.step(batch)
            timings.append(process_time() - started)
            steps.append(_updates(update))
        fitted, memory = trainer.snapshot()
        output[case] = {
            "initialized": _executable(warm), "checkpoint": _executable(model),
            "batch_sizes": [len(labels) for _, labels in train], "steps": steps,
            "final_executable": _executable(fitted), "final_pressures": _digest(memory.pressures),
            "step_cpu_seconds": timings,
        }
    return output


def _import_tree(root, path, ref, namespace):
    payload = subprocess.check_output(["git", "archive", ref, namespace, "experiments/epoch_data.py"], cwd=root)
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:") as archive:
        archive.extractall(path, filter="data")


def _run(source, root, checkout, namespace):
    env = dict(os.environ, PYTHONPATH=str(checkout), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", BLIS_NUM_THREADS="1")
    command = [sys.executable, str(source), "--worker", namespace, "--root", str(root)]
    return json.loads(subprocess.check_output(command, cwd=checkout, env=env))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--active-tree", action="store_true", help="use the current pre-numerical working tree")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", choices=("lrp", "lcl"), help=argparse.SUPPRESS)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.worker:
        print(json.dumps(_worker(args.worker, root), separators=(",", ":")))
        return
    if args.output is None:
        parser.error("--output is required")
    source = Path(__file__).resolve()
    with TemporaryDirectory(prefix="lcl-archive-") as folder:
        base = Path(folder)
        prior = base / "step12"
        prior.mkdir()
        _import_tree(root, prior, "step12-research", "lrp")
        interim = root
        interim_ref = "working-tree"
        if not args.active_tree:
            interim_ref = "step121-architecture-reference"
            interim = base / "refactor"
            interim.mkdir()
            _import_tree(root, interim, interim_ref, "lcl")
        archived = _run(source, root, prior, "lrp")
        refactor = _run(source, root, interim, "lcl")
    for case in CASES:
        for key, value in archived[case].items():
            if key != "step_cpu_seconds" and refactor[case][key] != value:
                raise AssertionError(f"{case}: {key} differs")
    from experiments.io import write_report

    write_report(args.output, {
        "archive": "step12-research", "refactor": interim_ref,
        "matched_cases": list(CASES), "archive_signatures": archived, "refactor_signatures": refactor,
    })
    print(f"Exact architecture and continuation for {len(CASES)} cases and {3 * len(CASES)} updates.")


if __name__ == "__main__":
    main()
