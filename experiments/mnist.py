"""Prepare, train, and score executable LUT networks on canonical MNIST."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import gzip
import json
from pathlib import Path
import platform
from random import Random
from time import perf_counter, process_time

from lrp.architecture import architecture_summary, build_network, load_model, save_model
from lrp.mixing import build_direct_dense, build_hidden_dense
from lrp.mnist import iter_batches, load_mnist, stratified_split
from lrp.training import evaluate, train_one_epoch


@dataclass(frozen=True)
class Condition:
    """A fixed architecture, objective, and initialization for one run."""

    name: str
    objective: str = "multiclass"
    threshold: int | None = None
    hidden_widths: tuple[int, ...] = (512, 512)
    votes_per_class: int = 128
    model_seed: int = 42
    family: str = "sparse"
    arity: int = 3
    head_arity: int = 3
    thresholds: int = 1
    placement: str = "midpoint"
    study_diagnostics: bool = False
    encoding: str = "threshold"
    radices: tuple[int, ...] = ()
    stages: int = 1
    topology: str = "independent"
    reversible: bool = False
    initialization: str = "random"
    retain: bool = False
    shuffle_inputs: bool = False
    communication_diagnostics: bool = False
    credit_merge: str = "consensus"
    state_pool: str = "layered"
    routing: str = "off"
    composition_diagnostics: bool = False
    exact_interventions: bool = False
    operand_policy: str = "signals"
    route_ports: str = "all"
    instruction_update: str = "independent"
    coherence_diagnostics: bool = False


@dataclass(frozen=True)
class Prepared:
    """Read-only packed batches reusable across independent conditions."""

    train: tuple
    validation: tuple
    metadata: dict


def prepare(
    data_dir: Path,
    *,
    batch_size: int,
    split_seed: int,
    order_seed: int,
    download: bool = False,
    train_limit: int | None = None,
    validation_limit: int | None = None,
) -> Prepared:
    """Split once, shuffle the training partition once, and pack both partitions."""
    if batch_size < 1 or (train_limit is not None and train_limit < 1) or (
        validation_limit is not None and validation_limit < 1
    ):
        raise ValueError("batch size and subset limits must be positive")
    started, wall = process_time(), perf_counter()
    dataset = load_mnist(data_dir, download=download, include_test=False)
    train, validation = stratified_split(dataset.train.labels, seed=split_seed)
    shuffled = list(train)
    Random(order_seed).shuffle(shuffled)
    if train_limit is not None and train_limit > len(shuffled):
        raise ValueError("training subset limit exceeds the partition")
    if validation_limit is not None and validation_limit > len(validation):
        raise ValueError("validation subset limit exceeds the partition")
    shuffled = shuffled[:train_limit]
    validation = validation[:validation_limit]
    train_counts = Counter(dataset.train.labels[index] for index in shuffled)
    validation_counts = Counter(dataset.train.labels[index] for index in validation)
    majority = max(range(10), key=lambda label: (train_counts[label], -label))
    train_batches = tuple(iter_batches(dataset.train, shuffled, batch_size))
    validation_batches = tuple(iter_batches(dataset.train, validation, batch_size))
    return Prepared(train_batches, validation_batches, {
        "split_seed": split_seed,
        "order_seed": order_seed,
        "nominal_batch_size": batch_size,
        "train_examples": len(shuffled),
        "validation_examples": len(validation),
        "train_class_counts": [train_counts[i] for i in range(10)],
        "validation_class_counts": [validation_counts[i] for i in range(10)],
        "majority_baseline": {
            "class": majority,
            "train_accuracy": train_counts[majority] / len(shuffled),
            "validation_accuracy": validation_counts[majority] / len(validation),
        },
        "data_cpu_seconds": process_time() - started,
        "data_wall_seconds": perf_counter() - wall,
        "input_encoding": "row-major unsigned grayscale >= 128",
    })


def run_condition(condition: Condition, data: Prepared, model_path: Path | None = None) -> dict:
    """Train one independently initialized model and optionally save its executable state."""
    cpu, wall = process_time(), perf_counter()
    setup_started = process_time()
    if condition.family == "direct":
        model = build_direct_dense(784, 10, condition.arity, condition.model_seed)
    elif condition.family == "hidden":
        encoding = {"encoding": condition.encoding} if condition.encoding != "threshold" else {}
        model = build_hidden_dense(
            784, condition.hidden_widths, 10, condition.votes_per_class, condition.model_seed,
            arity=condition.arity, thresholds=condition.thresholds, placement=condition.placement,
            head_arity=condition.head_arity, **encoding,
        )
    elif condition.family == "communication":
        from lrp.communication import build_communication

        placement = {"shuffle_inputs": True} if condition.shuffle_inputs else {}
        model = build_communication(
            784, condition.radices, condition.stages, 10, condition.votes_per_class, condition.model_seed,
            topology=condition.topology, reversible=condition.reversible, initialization=condition.initialization,
            retain=condition.retain, head_arity=condition.head_arity, **placement,
        )
    elif condition.family == "composition":
        from lrp.composition import build_composition

        composition_options = {}
        if condition.operand_policy != "signals":
            composition_options["operand_policy"] = condition.operand_policy
        if condition.route_ports != "all":
            composition_options["route_ports"] = condition.route_ports
        model = build_composition(
            784, condition.hidden_widths, 10, condition.votes_per_class, condition.model_seed,
            state=condition.state_pool, routing=condition.routing, arity=condition.arity,
            head_arity=condition.head_arity, **composition_options,
        )
    elif condition.family == "sparse":
        model = build_network(
            784, condition.hidden_widths, 10, condition.votes_per_class, condition.model_seed,
            arity=condition.arity, head_arity=condition.head_arity,
        )
    else:
        raise ValueError(f"unknown architecture family {condition.family!r}")
    setup_cpu = process_time() - setup_started
    nominal = data.metadata["nominal_batch_size"]
    threshold = condition.threshold if condition.threshold is not None else max(1, (nominal + 15) // 16)
    trained, report = train_one_epoch(
        model, data.train, data.validation, threshold=threshold, objective=condition.objective,
        study_diagnostics=condition.study_diagnostics,
        communication_diagnostics=condition.communication_diagnostics,
        credit_merge=condition.credit_merge, composition_diagnostics=condition.composition_diagnostics,
        exact_interventions=condition.exact_interventions,
        instruction_update=condition.instruction_update, coherence_diagnostics=condition.coherence_diagnostics,
    )
    if model_path is not None:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        save_model(trained, model_path)
    architecture = architecture_summary(model)
    if condition.family == "communication":
        from lrp.communication import communication_summary

        architecture["communication"] = communication_summary(model)
    if condition.family == "composition":
        from lrp.composition import composition_summary

        architecture["composition"] = composition_summary(model)
    configuration = asdict(condition) | {"threshold": threshold, "votes_per_class": model.votes_per_class}
    memory = {}
    if condition.coherence_diagnostics and platform.system() == "Linux":
        from resource import RUSAGE_SELF, getrusage

        memory["worker_peak_rss_kib"] = getrusage(RUSAGE_SELF).ru_maxrss
    return {
        "configuration": configuration,
        **memory,
        "architecture": architecture,
        "model_path": str(model_path) if model_path is not None else None,
        "model_json_bytes": model_path.stat().st_size if model_path is not None else None,
        "configuration_cpu_seconds": setup_cpu,
        "worker_cpu_seconds": process_time() - cpu,
        "worker_wall_seconds": perf_counter() - wall,
        **report,
    }


def write_report(path: Path, data: dict) -> None:
    """Write a JSON report only after the run completes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".gz":
        with gzip.open(path, "wt", encoding="utf-8") as stream:
            json.dump(data, stream, separators=(",", ":"))
    else:
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def add_data_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the dataset controls shared by training and sweep commands."""
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--order-seed", type=int, default=4201)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    train_parser = modes.add_parser("train", help="Run one epoch and save its metrics")
    add_data_arguments(train_parser)
    train_parser.add_argument("--objective", choices=("multiclass", "one_vs_all"), default="multiclass")
    train_parser.add_argument("--threshold", type=int)
    train_parser.add_argument("--hidden-widths", type=int, nargs="+", default=[512, 512])
    train_parser.add_argument("--votes-per-class", type=int, default=128)
    train_parser.add_argument("--model-seed", type=int, default=42)
    train_parser.add_argument("--train-limit", type=int)
    train_parser.add_argument("--validation-limit", type=int)
    train_parser.add_argument("--save-model", type=Path)
    train_parser.add_argument("--output", type=Path, required=True)

    evaluate_parser = modes.add_parser("evaluate", help="Score a saved executable model without training")
    add_data_arguments(evaluate_parser)
    evaluate_parser.add_argument("--model", type=Path, required=True)
    evaluate_parser.add_argument("--split", choices=("validation", "official-test"), default="validation")
    evaluate_parser.add_argument("--objective", choices=("multiclass", "one_vs_all"), default="multiclass")
    evaluate_parser.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()
    if args.command == "train":
        prepared = prepare(
            args.data_dir, batch_size=args.batch_size, split_seed=args.split_seed, order_seed=args.order_seed,
            download=args.download, train_limit=args.train_limit, validation_limit=args.validation_limit,
        )
        condition = Condition("single", args.objective, args.threshold, tuple(args.hidden_widths),
                              args.votes_per_class, args.model_seed)
        run = run_condition(condition, prepared, args.save_model)
        write_report(args.output, {"dataset": prepared.metadata, "runs": [run]})
        print(f"Completed {run['optimizer_updates']} updates in {run['training_wall_seconds']:.2f}s training wall")
        print(f"Validation accuracy {run['final_validation']['accuracy']:.4f}")
    else:
        dataset = load_mnist(args.data_dir, download=args.download, include_test=args.split == "official-test")
        trained = load_model(args.model)
        if trained.pixel_threshold != 128 or trained.program.n_inputs != 784:
            raise ValueError("MNIST evaluation requires 784 row-major inputs thresholded at 128")
        if args.split == "validation":
            _, indices = stratified_split(dataset.train.labels, seed=args.split_seed)
            images = dataset.train
        else:
            images = dataset.test
            indices = range(len(images.labels))
        score = evaluate(trained, iter_batches(images, indices, args.batch_size), objective=args.objective)
        write_report(args.output, {"split": args.split, "model_path": str(args.model), "objective": args.objective,
                                   "split_seed": args.split_seed, "metrics": score})
        print(f"{args.split} accuracy {score['accuracy']:.4f}")


if __name__ == "__main__":
    main()
