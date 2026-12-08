"""Resolve static operands and compare the executable on held-out MNIST rows."""

import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter, process_time

from lrp.architecture import architecture_summary, load_model, save_model
from lrp.mnist import iter_batches, load_mnist, stratified_split
from lrp.objectives import classification_scores, predict_classes
from lrp.program import forward, resolve_routing

from .mnist import write_report


def _predict(model, batches):
    predictions = []
    for inputs, labels in batches:
        size = len(labels)
        trace = forward(model.program, inputs, size)
        predictions.extend(predict_classes(classification_scores(model, trace, size)))
    return predictions


def compare(full_path, resolved_path, data_dir, *, split_seed=42, batch_size=512):
    """Save a selected-route executable and verify both files on identical inputs."""
    if full_path.resolve() == resolved_path.resolve():
        raise ValueError("choose separate paths for the full and resolved executables")
    full = load_model(full_path)
    resolved_program = resolve_routing(full.program)
    metadata = dict(full.metadata or {}) | {"routing": "resolved"}
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    save_model(replace(full, program=resolved_program, metadata=metadata), resolved_path)
    resolved = load_model(resolved_path)
    dataset = load_mnist(data_dir, include_test=False)
    _, validation = stratified_split(dataset.train.labels, seed=split_seed)
    batches = tuple(iter_batches(dataset.train, validation, batch_size))

    for inputs, labels in batches:
        size = len(labels)
        if forward(full.program, inputs, size) != forward(resolved.program, inputs, size):
            raise RuntimeError("resolved executable changed a validation signal")

    models = {"full": full, "resolved": resolved}
    measured = {name: {"cpu_seconds": [], "wall_seconds": []} for name in models}
    predictions = {}
    for index in range(3):
        for name in (models if index % 2 == 0 else reversed(models)):
            cpu, wall = process_time(), perf_counter()
            predictions[name] = _predict(models[name], batches)
            measured[name]["cpu_seconds"].append(process_time() - cpu)
            measured[name]["wall_seconds"].append(perf_counter() - wall)
    if predictions["full"] != predictions["resolved"]:
        raise RuntimeError("resolved executable changed validation predictions")
    labels = tuple(label for _, values in batches for label in values)
    correct = sum(a == b for a, b in zip(predictions["full"], labels, strict=True))
    return {
        "split_seed": split_seed, "validation_examples": len(labels), "nominal_batch_size": batch_size,
        "exact_prediction_matches": len(labels), "exact_trace_matches": len(labels),
        "correct": correct, "accuracy": correct / len(labels),
        **{
            name: {
                "path": str(path), "json_bytes": path.stat().st_size,
                "sha256": sha256(path.read_bytes()).hexdigest(),
                "architecture": architecture_summary(models[name]),
                "median_cpu_seconds": median(measured[name]["cpu_seconds"]),
                "median_wall_seconds": median(measured[name]["wall_seconds"]),
            }
            for name, path in (("full", full_path), ("resolved", resolved_path))
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--resolved", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    args = parser.parse_args()
    result = compare(args.model, args.resolved, args.data_dir)
    write_report(args.output, result)
    print(f"Matched all {result['validation_examples']:,} validation traces and predictions.")


if __name__ == "__main__":
    main()
