"""Compare exact array execution and Q16 transitions with the packed learner."""

import argparse
from dataclasses import replace
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from statistics import median
from time import perf_counter, process_time

import numpy as np

from lrp.kernels106 import pack_columns
from lrp.learning106 import ArrayTrainer, prepare_batch
from lrp.optimization import initialize_state
from lrp.graded_credit import PackedWeight

from .epoch_data import prepare_epochs
from .mnist import write_report
from .step105_learning import build_condition, catalog
from .step106_profile import WORKLOADS, materialize, measure_packed, packed_step
from .training_checkpoint import load_training_checkpoint


def trainer_for(condition, model, *, state=None, fixed=True, pressure_policy="original"):
    instruction = condition.instruction_update
    return ArrayTrainer(
        model, state=state, fixed=fixed, backward=condition.credit_merge.removesuffix("-normalized"),
        allocation=instruction.split("-conditional")[0] if instruction != "conditional" else "independent",
        conditional=instruction.endswith("conditional"), pressure_policy=pressure_policy,
        threshold=condition.threshold,
    )


def _packed_weights(fitting):
    matrices = []
    for weights in fitting:
        signs = []
        for values in (np.maximum(-weights, 0), np.maximum(weights, 0)):
            signs.append(tuple(pack_columns((values >> i) & 1) for i in range(5)))
        for index in range(weights.shape[1]):
            neg, pos = (tuple(planes[i][index] for i in range(5)) for planes in signs)
            neg = neg[:max((i + 1 for i, mask in enumerate(neg) if mask), default=0)]
            pos = pos[:max((i + 1 for i, mask in enumerate(pos) if mask), default=0)]
            matrices.append(PackedWeight(neg, pos))
    return tuple(matrices)


def _evidence(update):
    rows = []
    for result in update.dense_results:
        shape = len(result.mixer)
        entries = [e.reshape(shape, -1) for e in (result.mixer_evidence, result.activation_evidence)
                   if e is not None]
        if entries:
            rows.extend(tuple(row) for row in np.concatenate(entries, axis=1).tolist())
    rows.extend(tuple(row) for row in update.evidence[-1].tolist())
    return tuple(rows)


def verify_update(trainer, array, packed):
    weights = _packed_weights(array.fitting)
    return {
        "forward": array.forward.packed() == packed.trace,
        "direct_weights": weights[-len(trainer.head_cells):] == packed.fitting_weights[-len(trainer.head_cells):],
        "hidden_weights": weights[:-len(trainer.head_cells)] == packed.fitting_weights[trainer.model.program.n_inputs:-len(trainer.head_cells)],
        "applied_entry_evidence": _evidence(array) == packed.evidence,
        "executable_and_pressure": trainer.snapshot()[1] == packed.state,
    }


def _paired_workload(case, data, repeats):
    condition, model, state, batch = materialize(case, data)
    measured = measure_packed(condition, model, state, batch, repeats)
    result = {"packed": measured, "examples": len(batch[1]), "inputs": model.program.n_inputs,
              "widths": model.hidden_widths}
    if not model.program.has_dense_receivers:
        return result
    cpu, wall, stages, conversion = [], [], [], []
    for _ in range(repeats):
        trainer = trainer_for(condition, model, state=state)
        prep = process_time()
        ready = prepare_batch(batch)
        conversion.append(process_time() - prep)
        started, wall_started = process_time(), perf_counter()
        update = trainer.step(ready)
        cpu.append(process_time() - started)
        wall.append(perf_counter() - wall_started)
        stages.append(update.timing)
    packed = packed_step(condition, model, state, batch)
    checks = verify_update(trainer, update, packed)
    if not all(checks.values()):
        raise AssertionError((case.name, checks))
    return {**result, "checks": checks, "array": {
        "batch_cpu_seconds": median(cpu), "batch_wall_seconds": median(wall),
        "conversion_cpu_seconds": median(conversion),
        "stages_cpu_seconds": {key: median(row[key] for row in stages) for key in stages[0]},
        "adaptation": [result.metrics for result in update.dense_results],
    }}


def _check_epoch(condition_name, data, archive):
    condition = replace(catalog()[condition_name], name=f"{condition_name}-42")
    model = build_condition(condition)
    trainer = trainer_for(condition, model)
    old_state = initialize_state(model.program, model.program.trainable_signals)
    cpu, wall = process_time(), perf_counter()
    for number, batch in enumerate(data.train[0], 1):
        update = trainer.step(prepare_batch(batch))
        if number in (1, 27, 54, 81, 108):
            # The independent archive holds endpoint executable and every old flip count.
            old = archive.history[0]["batches"][number - 1]
            actual = sum(bank.metrics[family]["committed"] for bank in update.dense_results
                         for family in ("mixer", "activation")) + update.head_result.metrics["committed"]
            if actual != old["flipped_entries"]:
                raise AssertionError((condition.name, number, actual, old["flipped_entries"]))
    actual_model, actual_state = trainer.snapshot()
    timings = {"array_replay_cpu_seconds": process_time() - cpu, "array_replay_wall_seconds": perf_counter() - wall}
    if actual_state != archive.state or actual_model != archive.model:
        raise AssertionError((condition.name, "epoch diverged"))
    restored = trainer_for(condition, actual_model, state=actual_state)
    packed = packed_step(condition, actual_model, actual_state, data.train[1][0])
    checks = verify_update(restored, restored.step(prepare_batch(data.train[1][0])), packed)
    if not all(checks.values()):
        raise AssertionError((condition.name, "resumed epoch diverged", checks))
    return {**timings, "packed_training_cpu_seconds": archive.history[0]["training_cpu_seconds"],
            "updates": len(data.train[0]), "identical_start": old_state.program == model.program,
            "exact_end": True, "exact_resumed_update": checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--baseline-checkpoints", type=Path, default=Path("experiments/results/step105-checkpoints/epoch1"))
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    data = prepare_epochs(args.data_dir, batch_size=512, split_seed=42, order_seed=4201, epochs=2)
    results = {"dataset": data.metadata, "workloads": {}, "epoch_replays": {}}
    for case in WORKLOADS:
        row = _paired_workload(case, data, args.repeats)
        results["workloads"][case.name] = row
        if "array" in row:
            ratio = row["packed"]["median_batch_cpu_seconds"] / row["array"]["batch_cpu_seconds"]
            print(f"{case.name}: {ratio:.2f}x CPU, exact", flush=True)
    for name in ("dense-ce-mixer-top-one", "dense2-ce-full-bounded"):
        archived = load_training_checkpoint(args.baseline_checkpoints / f"{name}-42.json.gz", dataset=data.metadata)
        results["epoch_replays"][name] = _check_epoch(name, data, archived)
        print(f"{name}: complete 108-update parity and resumed update exact", flush=True)
    results["peak_rss_kib"] = getrusage(RUSAGE_SELF).ru_maxrss
    write_report(args.output, results)


if __name__ == "__main__":
    main()
