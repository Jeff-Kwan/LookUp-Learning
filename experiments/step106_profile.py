"""Run matched frozen minibatch profiles against the Step 10.5 learner."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from statistics import median
from time import perf_counter, process_time

from lrp.optimization import initialize_state
from lrp.training import evaluate, train_batch

from .epoch_data import prepare_epochs
from .mnist import write_report
from .step105_learning import build_condition, catalog
from .training_checkpoint import load_training_checkpoint


_REFERENCE = Path("experiments/results/step105-checkpoints/epoch5")


@dataclass(frozen=True)
class Workload:
    name: str
    condition: str
    checkpoint: str | None = None
    tail: bool = False
    narrowed_inputs: int | None = None


WORKLOADS = (
    Workload("dense-full-initial", "dense-ce-full"),
    Workload("dense-bounded-initial", "dense-ce-full-bounded"),
    Workload("dense-bounded-tail", "dense-ce-full-bounded", tail=True),
    Workload("dense2-full-initial", "dense2-ce-full"),
    Workload("dense2-bounded-initial", "dense2-ce-full-bounded"),
    Workload("dense-narrow-bounded-initial", "dense-ce-full-bounded", narrowed_inputs=128),
    Workload("dense-greedy-early", "dense-ce-mixer-greedy"),
    Workload("dense-top-one-late", "dense-ce-mixer-top-one", "dense-ce-mixer-top-one-42"),
    Workload("dense-greedy-late", "dense-ce-mixer-greedy", "dense-ce-mixer-top-one-42"),
    Workload("dense-conditional-late", "dense-ce-full-greedy-conditional", "dense-ce-full-top-one-conditional-42"),
    Workload("sparse4-full-initial", "sparse4-ce-full"),
    Workload("sparse2-consensus-initial", "sparse2-hinge-consensus"),
)


def materialize(case, data):
    condition = catalog()[case.condition]
    if case.checkpoint:
        restored = load_training_checkpoint(_REFERENCE / f"{case.checkpoint}.json.gz")
        model, state = restored.model, restored.state
    elif case.narrowed_inputs:
        from lrp.dense_architecture import build_dense_classifier

        model = build_dense_classifier(case.narrowed_inputs, (16,), 10, 128, 42)
        state = initialize_state(model.program, model.program.trainable_signals)
    else:
        model = build_condition(condition)
        state = initialize_state(model.program, model.program.trainable_signals)
    inputs, labels = data.train[0][-1 if case.tail else 0]
    return condition, model, state, (inputs[:model.program.n_inputs], labels)


def packed_step(condition, model, state, batch):
    return train_batch(
        model, state, *batch, threshold=32, objective=condition.objective, margin=32,
        credit_merge=condition.credit_merge, instruction_update=condition.instruction_update,
        propagate_inputs=False,
    )


def _medians(rows):
    return {key: median(row[key] for row in rows) for key in rows[0]}


def measure_packed(condition, model, state, batch, repeats):
    timing, wall, stages = [], [], []
    for _ in range(repeats):
        start, start_wall = process_time(), perf_counter()
        result = packed_step(condition, model, state, batch)
        timing.append(process_time() - start)
        wall.append(perf_counter() - start_wall)
        stages.append(result.cpu_seconds)
    return {
        "median_batch_cpu_seconds": median(timing), "median_batch_wall_seconds": median(wall),
        "median_stage_cpu_seconds": _medians(stages),
        "adaptation": result.adaptation_profile.summary() if result.adaptation_profile else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    data = prepare_epochs(args.data_dir, batch_size=512, split_seed=42, order_seed=4201, epochs=1)
    workloads = {}
    for case in WORKLOADS:
        config, model, state, batch = materialize(case, data)
        workloads[case.name] = {
            "condition": case.condition, "checkpoint": case.checkpoint, "inputs": model.program.n_inputs,
            "hidden_widths": model.hidden_widths, "examples": len(batch[1]),
            "packed": measure_packed(config, model, state, batch, args.repeats),
        }
        print(f"{case.name}: {workloads[case.name]['packed']['median_batch_cpu_seconds']:.4f} CPU s", flush=True)
    reference = build_condition(catalog()["dense-ce-full"])
    validation = evaluate(reference, data.validation, objective="cross_entropy", margin=32,
                          class_diagnostics=True, common_metrics=True)
    write_report(args.output, {"dataset": data.metadata, "repeats": args.repeats, "workloads": workloads,
                              "validation": validation, "peak_rss_kib": getrusage(RUSAGE_SELF).ru_maxrss})


if __name__ == "__main__":
    main()
