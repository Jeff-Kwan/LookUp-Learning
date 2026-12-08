"""Compare the greedy and ranked-prefix neighborhoods on frozen dense states."""

import argparse
from dataclasses import dataclass, replace
import os
from pathlib import Path
from statistics import median
from time import perf_counter, process_time
import tracemalloc

import numpy as np

from lrp.credit106 import direct_ce
from lrp.kernels106 import mixer_evidence, trace_bank
from lrp.learning106 import ArrayTrainer, prepare_batch
from lrp.optimizer106 import _greedy_receiver
from lrp.prefix107 import ranked_prefix_receiver

from .epoch_data import prepare_epochs
from .mnist import write_report
from .step105_learning import build_condition, catalog
from .step106_metrics import loss_vector
from .training_checkpoint import load_training_checkpoint


EARLY = Path("experiments/results/step105-checkpoints/epoch1/dense-ce-mixer-top-one-42.json.gz")
LATE = Path("experiments/results/step106-checkpoints/epoch5/float64-mixer-greedy-42.json.gz")


@dataclass(frozen=True)
class FrozenMixer:
    inputs: np.ndarray
    mixer: np.ndarray
    activation: np.ndarray
    old: np.ndarray
    weights: np.ndarray


def _reference(model, state, batch, precision):
    trainer = ArrayTrainer(model, state=state, fixed=False, backward="bounded", precision=precision)
    inputs, labels = batch
    frozen = trainer.forward(inputs)
    direct = direct_ce(frozen.head.scores, labels, frozen.head.votes, fixed=False, dtype=precision)
    weights, _, _ = trainer.backward_credit(frozen, direct)
    bank = trainer.banks[0]
    return trainer, FrozenMixer(inputs, bank.mixer, bank.activation, bank.mixer_pressure, weights[0])


def _increase_fan_in(frozen, factor):
    """Append constant contributions to preserve the existing bank output."""
    original = frozen.inputs.shape[1]
    new_inputs = np.tile(frozen.inputs, (1, factor))
    rng = np.random.default_rng(107)
    added = rng.integers(0, 2, size=(len(frozen.mixer), original * (factor - 1)), dtype=np.uint8)
    mixer = np.concatenate((frozen.mixer, np.repeat(added[..., None], 2, axis=2)), axis=1)
    shift = added.sum(axis=1, dtype=np.int32)
    addresses = np.clip(np.arange(new_inputs.shape[1] + 1) - shift[:, None], 0, original)
    activation = np.take_along_axis(frozen.activation, addresses, axis=1)
    # The same mature pressure scale, with many additional nearly eligible
    # entries. These two larger problems are workloads, not trained models.
    added_pressure = np.full((*added.shape, 2), 31.875, dtype=frozen.old.dtype)
    old = np.concatenate((frozen.old, added_pressure), axis=1)
    return FrozenMixer(new_inputs, mixer, activation, old, frozen.weights)


def _prepare(frozen):
    trace = trace_bank(frozen.inputs, frozen.mixer, frozen.activation)
    evidence = mixer_evidence(trace.inputs, trace.u0, trace.u1, trace.d0, trace.d1, frozen.weights)
    opposing = np.where(frozen.mixer, -evidence, evidence)
    eligible = frozen.old + opposing >= 32
    problem = []
    for receiver in np.flatnonzero(eligible.any(axis=(1, 2))):
        problem.append((int(receiver), (
            frozen.inputs, trace.counts[:, receiver], frozen.activation[receiver], frozen.weights[:, receiver],
            frozen.mixer[receiver].ravel(), opposing[receiver].ravel(), frozen.old[receiver].ravel(),
            eligible[receiver].ravel(), 32,
        )))
    return trace, eligible, tuple(problem)


def _proposal(frozen, counts, problem, prefix):
    edits = np.zeros(frozen.mixer.shape, dtype=bool)
    after = counts.copy()
    evaluations, serial_depth, explicit_working_bytes = 0, 0, 0
    for receiver, arguments in problem:
        size = int(np.count_nonzero(arguments[-2]))
        if prefix:
            result = ranked_prefix_receiver(*arguments)
            selected, new_counts, work = result.indices, result.counts, result.evaluations
            explicit_working_bytes = max(explicit_working_bytes, result.peak_working_bytes)
            serial_depth = 1
        else:
            selected, new_counts, work = _greedy_receiver(*arguments)
            # Each additional choice depends on the preceding recomputation.
            serial_depth = max(serial_depth, len(selected) + (len(selected) < size))
        edits[receiver].ravel()[selected] = True
        after[:, receiver] = new_counts
        evaluations += work
    return edits, after, evaluations, serial_depth, explicit_working_bytes


def _timed(operation, repeats):
    operation()
    cpu, elapsed = [], []
    output = None
    for _ in range(repeats):
        start_cpu, start_elapsed = process_time(), perf_counter()
        output = operation()
        cpu.append(process_time() - start_cpu)
        elapsed.append(perf_counter() - start_elapsed)
    tracemalloc.start()
    try:
        operation()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return output, {"median_cpu_seconds": median(cpu), "median_wall_seconds": median(elapsed),
                    "peak_traced_allocations_bytes": peak}


def _compare(trainer, frozen, labels, repeats):
    trace, eligible, problem = _prepare(frozen)
    old_scores = trainer.head.trace(trace.outputs, trainer._head_words()).scores
    old_loss = loss_vector(old_scores, labels)
    stats, masks = {}, {}
    for name, prefix in (("greedy", False), ("ranked_prefix", True)):
        operation = lambda: _proposal(frozen, trace.counts, problem, prefix)
        (edits, counts, evaluated, serial, explicit_bytes), timing = _timed(operation, repeats)
        mixer = frozen.mixer ^ edits
        checked = trace_bank(frozen.inputs, mixer, frozen.activation)
        np.testing.assert_array_equal(counts, checked.counts)
        # These aggregate measurements use FP64 so proposal arithmetic and
        # agreement reporting need not share the same accumulation order.
        gains = (frozen.weights.astype(np.float64) * (checked.outputs - trace.outputs)).sum(axis=0)
        charges = ((32 - frozen.old.astype(np.float64)) * edits).sum(axis=(1, 2))
        improvement = gains - charges
        scores = trainer.head.trace(checked.outputs, trainer._head_words()).scores
        accepted = edits.sum(axis=(1, 2))
        masks[name] = edits
        stats[name] = {
            **timing, "candidate_evaluations": evaluated, "decision_dependent_rounds_max": serial,
            "explicit_receiver_scratch_bound_bytes": explicit_bytes if prefix else None,
            "accepted": int(accepted.sum()), "accepted_by_receiver": accepted.tolist(),
            "exact_count_displacements_verified": True,
            "local_gain": float(gains.sum()), "penalized_local_gain": float(improvement.sum()),
            "penalized_local_gain_by_receiver": improvement.tolist(),
            "negative_high_precision_objectives": int(np.count_nonzero(improvement < 0)),
            "global_fixed_head_ce_change_per_example": float((loss_vector(scores, labels) - old_loss).mean()),
            "receiver_output_bit_changes": int(np.count_nonzero(checked.outputs != trace.outputs)),
        }
    agreement = masks["greedy"] & masks["ranked_prefix"]
    return {
        "examples": len(labels), "fan_in": frozen.inputs.shape[1], "receivers": len(frozen.mixer),
        "fitting_dtype": frozen.weights.dtype.name, "eligible": int(eligible.sum()),
        "eligible_by_receiver": eligible.sum(axis=(1, 2)).tolist(),
        "selected_set_intersection": int(agreement.sum()),
        "selected_set_symmetric_difference": int(np.count_nonzero(masks["greedy"] ^ masks["ranked_prefix"])),
        "policies": stats,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    parser.add_argument("--early-checkpoint", type=Path, default=EARLY)
    parser.add_argument("--late-checkpoint", type=Path, default=LATE)
    parser.add_argument("--precision", action="append", choices=("float32", "float64"))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    data = prepare_epochs(args.data_dir, epochs=1, batch_size=512, split_seed=42, order_seed=4201,
                          train_limit=512, validation_limit=1)
    batch = prepare_batch(data.train[0][0])
    initial = build_condition(catalog()["dense-ce-mixer-greedy"])
    early, late = map(load_training_checkpoint, (args.early_checkpoint, args.late_checkpoint))
    scaled = tuple(tuple(value / 16 for value in row) for row in early.state.pressures)
    # Match the old physical pressure exactly before comparing representations.
    early_state = replace(early.state, pressures=scaled)
    result = {
        "dataset": data.metadata, "numpy": np.__version__, "repetitions": args.repeats,
        "thread_environment": {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                                                                 "MKL_NUM_THREADS", "BLIS_NUM_THREADS")},
        "early_checkpoint": str(args.early_checkpoint), "late_checkpoint": str(args.late_checkpoint),
        "cases": {},
    }
    for precision in args.precision or ("float32", "float64"):
        for name, model, state in (("initial", initial, None), ("early", early.model, early_state),
                                   ("mature", late.model, late.state)):
            trainer, frozen = _reference(model, state, batch, precision)
            for factor in (1, 2, 4) if name == "mature" else (1,):
                key = f"{precision}-{name}" + (f"-synthetic-{factor}x" if factor > 1 else "")
                inputs = _increase_fan_in(frozen, factor) if factor > 1 else frozen
                if factor > 1:
                    old = trace_bank(frozen.inputs, frozen.mixer, frozen.activation).outputs
                    np.testing.assert_array_equal(trace_bank(inputs.inputs, inputs.mixer, inputs.activation).outputs, old)
                row = _compare(trainer, inputs, batch[1], args.repeats)
                result["cases"][key] = row
                print(f"{key}: {row['eligible']} eligible", flush=True)
    write_report(args.output, result)


if __name__ == "__main__":
    main()
