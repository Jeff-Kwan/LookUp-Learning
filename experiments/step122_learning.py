"""Run the targeted Step 12.2 learning comparisons on matched MNIST orders."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
import multiprocessing
import os
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import perf_counter, process_time

_THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")
if __name__ == "__main__":
    for name in _THREADS:
        os.environ.setdefault(name, "1")

import numpy as np

from lcl.architecture import architecture_summary, build_programmable_classifier, save_model
from lcl.learner import ArrayTrainer, prepare_batch

from .epoch_data import prepare_epochs
from .io import add_data_arguments, write_report
from .step122_checkpoint import load_checkpoint, save_checkpoint


@dataclass(frozen=True)
class Condition:
    name: str
    objective: str = "count"
    backward: str = "fanout"
    policy: str = "statistical"
    threshold: float = 4.0
    eta: float = 1 / 64
    batch: int = 128
    depth: int = 1
    width: int = 128
    receiving: str = "threshold"
    match_opportunities: bool = False
    seed: int = 42

    @property
    def rng_seed(self):
        return 122_000 + self.seed


def catalog(calibrated_h=None):
    stat = Condition("stat")
    deterministic = replace(stat, name="stat-deterministic", eta=1.0)
    greedy = Condition("count-greedy", policy="greedy", backward="sensitive", threshold=32.0, eta=1.0)
    cases = [
        greedy, replace(greedy, name="raw-greedy", objective="raw"),
        replace(greedy, name="count-abs-prob", policy="ordinary", eta=1 / 64), stat,
        deterministic,
        replace(stat, name="stat-high-eta", eta=1 / 16),
        replace(stat, name="stat-two", depth=2),
        replace(stat, name="stat-two-sensitive", depth=2, backward="sensitive"),
        replace(deterministic, name="stat-deterministic-two", depth=2),
        replace(stat, name="stat-b64", batch=64),
        replace(stat, name="stat-b512", batch=512),
        replace(stat, name="stat-b512-matched", batch=512, match_opportunities=True),
    ]
    cases.extend(replace(deterministic, name=f"stat-deterministic-{family}", receiving=family)
                 for family in ("random", "parity", "runs"))
    if calibrated_h is not None:
        if not np.isfinite(calibrated_h) or calibrated_h <= 0:
            raise ValueError("calibrated ordinary threshold must be finite and positive")
        cases.extend((
            replace(greedy, name="count-greedy-cal", threshold=calibrated_h),
            replace(greedy, name="count-abs-prob-cal", policy="ordinary", eta=1 / 64, threshold=calibrated_h),
        ))
    return {case.name: case for case in cases}


def _prepared_window(batches, start, stop):
    x, y = [], []
    offset = 0
    for packed in batches:
        end = offset + len(packed[1])
        if end > start and offset < stop:
            values, labels = prepare_batch(packed)
            selection = slice(max(0, start - offset), max(0, stop - offset))
            x.append(values[selection])
            y.append(labels[selection])
        offset = end
        if offset >= stop:
            break
    if not x:
        return None
    return np.concatenate(x), np.concatenate(y)


def build_for(condition, initial_batch):
    arguments = (784, (condition.width,) * condition.depth, 10, condition.seed)
    composition = {"initialization": "identity" if condition.depth == 2 else "random"}
    if condition.receiving != "runs":
        return build_programmable_classifier(*arguments, **composition, receiving_init=condition.receiving), {}
    probe = ArrayTrainer(build_programmable_classifier(*arguments, **composition)).forward(initial_batch[0])
    sigma = float(np.median(probe.banks[0].counts.std(axis=0)))
    probability = 1 / max(1.0, 2 * sigma)
    return build_programmable_classifier(*arguments, **composition, receiving_init="runs",
                                         transition_probability=probability), {
        "within_receiver_count_sigma_median": sigma, "transition_probability": probability,
    }


def trainer_for(condition, model, *, state=None, adaptation=None):
    return ArrayTrainer(
        model, state=state, objective=condition.objective, backward=condition.backward,
        policy=condition.policy, threshold=condition.threshold, eta=condition.eta,
        seed=condition.rng_seed, optimizer_state=adaptation,
    )


def calibrate(data):
    """Use the 99.5th percentile of strictly positive entries after one frozen 512-example observation."""
    case = Condition("calibration", policy="greedy", backward="sensitive", threshold=10_000.0, eta=1)
    batch = _prepared_window(data.train[0], 0, 512)
    model, _ = build_for(case, batch)
    trainer = trainer_for(case, model)
    banks, head = trainer.banks, trainer.head_bits
    update = trainer.step(batch)
    groups = {}
    for i, (bank, (mixer, receiving)) in enumerate(zip(banks, update.evidence[:-1], strict=True)):
        groups[f"bank{i}.mixer"] = np.where(bank.mixer, -mixer, mixer).ravel()
        groups[f"bank{i}.receiving"] = np.where(bank.activation, -receiving, receiving).ravel()
    groups["head"] = np.where(head, -update.evidence[-1], update.evidence[-1]).ravel()
    all_entries = np.concatenate(tuple(groups.values()))
    positive = all_entries[all_entries > 0]
    if not len(positive):
        raise ValueError("calibration requires positive opposing evidence")
    threshold = float(np.quantile(positive, 0.995))
    return {
        "rule": "99.5th percentile of positive pooled opposing sums on the first 512 frozen examples",
        "threshold": threshold, "training_order_seed": data.metadata["order_seed"], "examples": len(batch[1]),
        "families": {
            family: {"entries": len(x), "positive": int(np.count_nonzero(x > 0)),
                     "eligible_H32": int(np.count_nonzero(x >= 32)),
                     "eligible_calibrated": int(np.count_nonzero(x >= threshold)),
                     "max_positive": float(x.max(initial=0))}
            for family, x in groups.items()
        },
    }


def _fits(update, *, sampled):
    if update.entries is not None:
        for name, fit in update.entries.items():
            yield name, fit.eligible, fit.accepted, fit.metrics, fit.support if sampled else None
        return
    for i, fit in enumerate(update.dense_results):
        yield f"bank{i}.mixer", fit.mixer_eligible, fit.mixer_edits, fit.metrics["mixer"], fit.mixer_pressure
        yield f"bank{i}.receiving", fit.activation_eligible, fit.activation_edits, fit.metrics["activation"], fit.activation_pressure
    head = update.head_result
    yield "head", head.eligible, head.accepted, head.metrics, head.pressure


class Turnover:
    """Track consecutive reversals and elapsed update count since first eligibility."""

    def __init__(self, saved=None):
        self.previous = {}
        self.wait = {}
        if saved is not None:
            for name, row in saved.items():
                self.previous[name] = np.asarray(row["previous"], dtype=np.bool_)
                self.wait[name] = np.asarray(row["first_eligible"], dtype=np.int32)

    def record(self, update, step, *, sampled):
        results = {}
        for name, eligible, accepted, metrics, support in _fits(update, sampled=sampled):
            if accepted is None:
                continue
            if name not in self.previous:
                self.previous[name] = np.zeros_like(accepted)
                self.wait[name] = np.full(accepted.shape, -1, dtype=np.int32)
            first = self.wait[name]
            newly = eligible & (first < 0)
            first[newly] = step
            ages = step - first[accepted]
            row = {key: value for key, value in metrics.items()
                   if type(value) in (int, float, bool) and not key.endswith("_seconds")}
            row.update(
                newly_eligible=int(np.count_nonzero(newly)),
                still_uncommitted=int(np.count_nonzero(eligible & ~accepted)),
                consecutive_reversals=int(np.count_nonzero(self.previous[name] & accepted)),
                commitment_age_sum=int(ages.sum()),
                commitment_age_max=int(ages.max(initial=0)),
                evidence_resets=int(np.count_nonzero(accepted)),
            )
            if sampled:
                finite = support[np.isfinite(support)]
                row["support_quantiles"] = np.quantile(finite, [0, .25, .5, .75, .9, .99, 1]).tolist()
            first[accepted] = -1
            self.previous[name] = accepted
            results[name] = row
        return results

    def snapshot(self):
        return {name: {"previous": self.previous[name], "first_eligible": wait} for name, wait in self.wait.items()}


def _stat_pack(tracker):
    """Encode optional turnover telemetry compactly in the epoch archive."""
    packed = {}
    for name, row in tracker.snapshot().items():
        shape = row["previous"].shape
        flat = row["first_eligible"].ravel()
        indices = np.flatnonzero(flat >= 0)
        # Preserve epoch-boundary instrumentation exactly without a dense JSON array.
        packed[name] = {"shape": shape, "previous": np.flatnonzero(row["previous"]).tolist(),
                        "pending_entries": indices.tolist(), "first_updates": flat[indices].tolist()}
    return packed


def _stat_restore(data):
    result = {}
    for name, row in data.items():
        mask = np.zeros(row["shape"], dtype=np.bool_)
        mask.ravel()[row["previous"]] = True
        wait = np.full(row["shape"], -1, dtype=np.int32)
        wait.ravel()[row["pending_entries"]] = row["first_updates"]
        result[name] = {"previous": mask, "first_eligible": wait}
    return result


def run(condition, data, *, checkpoints, models, early, resume, probes=True,
        builder=build_for, factory=trainer_for, objective_probe=None, restore=True,
        update_probe=None, representation_probe=None, epoch_probe=None, observer=None,
        update_metrics=None, separate_probe=None):
    from .step122_diagnostics import evaluate, probe_objectives, probe_update, representation, restore_identity

    objective_probe = objective_probe or probe_objectives
    update_probe = update_probe or probe_update
    representation_probe = representation_probe or representation
    start_wall = perf_counter()
    config = asdict(condition)
    train_probe = _prepared_window(data.train[0], 0, 2048)
    initial_batch = _prepared_window(data.train[0], 0, 512)
    separate = _prepared_window(data.train[0], 2048, 2560) or _prepared_window(data.train[0], 512, 1024)
    initial_model, init_geometry = builder(condition, initial_batch)
    reference_banks = ArrayTrainer(initial_model).banks
    checkpoint = checkpoints / f"{condition.name}.npz"
    validation = tuple(map(prepare_batch, data.validation))
    if resume and checkpoint.is_file():
        saved = load_checkpoint(checkpoint, configuration=config, dataset=data.metadata)
        trainer = factory(condition, saved.model, state=saved.state, adaptation=saved.adaptation)
        history, initial = list(saved.history), saved.initial
        tracker = Turnover(_stat_restore(history[-1]["turnover_state"])) if history else Turnover()
    else:
        trainer = factory(condition, initial_model)
        history, tracker = [], Turnover()
        initial = {
            "construction": init_geometry,
            "representation": representation_probe(trainer, train_probe, reference_banks=reference_banks),
            "frozen_objectives": objective_probe(trainer, initial_batch),
        }
    if len(history) > len(data.train):
        raise ValueError("the requested schedule is shorter than the checkpoint history")
    cumulative_examples = sum(row["examples"] for row in history)
    cumulative_updates = sum(row["updates"] for row in history)
    cumulative_cpu = sum(row["training_cpu_seconds"] for row in history)
    if observer is not None and not history:
        observer(trainer, config, data.metadata, initial, history, 1, 1, 0, 0, None)
    for epoch in range(len(history), len(data.train)):
        timing = Counter()
        observations = []
        curves = []
        packed_batches = data.train[epoch]
        quarters = {(len(packed_batches) * fraction + 3) // 4 for fraction in (1, 2, 3, 4)}
        train_cpu = train_wall = diagnosis = 0.0
        examples = 0

        def record_curve(number):
            curves.append({
                "updates": cumulative_updates + number, "examples": cumulative_examples + examples,
                "training_cpu_seconds": cumulative_cpu + train_cpu,
                "training_probe": evaluate(trainer, (train_probe,)), "validation": evaluate(trainer, validation),
            })

        if not history:
            record_curve(0)
        for number, packed in enumerate(packed_batches, 1):
            start_cpu, start = process_time(), perf_counter()
            batch = prepare_batch(packed)
            examples += len(batch[1])
            sample = probes and separate is not None and (number == 1 or number in quarters)
            before = (tuple(trainer.banks), trainer.head_bits) if sample else None
            override = None
            if condition.match_opportunities:
                override = 1 - (1 - condition.eta)**(len(batch[1]) / 128)
            update = trainer.step(batch) if override is None else trainer.step(batch, eta=override)
            timing.update(update.timing)
            train_cpu += process_time() - start_cpu
            train_wall += perf_counter() - start

            assay = process_time()
            step = cumulative_updates + number
            if observer is not None:
                observer(trainer, config, data.metadata, initial, history, epoch + 1, number + 1,
                         step, cumulative_examples + examples, update)
            row = {"updates": step, "batch": len(batch[1]), "families": tracker.record(update, step, sampled=sample)}
            if update_metrics is not None:
                row.update(update_metrics(update))
            if override is not None:
                row["eta"] = override
            if sample:
                holdout = separate if separate_probe is None else separate_probe(packed_batches, number)
                row["functional"] = update_probe(trainer, before, update, batch, holdout, objective=condition.objective)
            diagnosis += process_time() - assay
            observations.append(row)
            if number in quarters:
                record_curve(number)

        full_training = evaluate(trainer, map(prepare_batch, packed_batches))
        cumulative_examples += examples
        cumulative_updates += len(packed_batches)
        cumulative_cpu += train_cpu
        if history:
            history[-1].pop("turnover_state", None)
        history.append({
            "epoch": epoch + 1, "examples": examples, "updates": len(packed_batches), "checkpoints": curves,
            "training_cpu_seconds": train_cpu, "training_wall_seconds": train_wall, "diagnostic_cpu_seconds": diagnosis,
            "training_cpu_by_stage": dict(timing), "batches": observations, "turnover_state": _stat_pack(tracker),
            "training": full_training, "validation": curves[-1]["validation"],
            "representation": representation_probe(trainer, train_probe, reference_banks=reference_banks),
        })
        if epoch_probe is not None:
            history[-1]["frozen_computation"] = epoch_probe(trainer, initial_batch)
        save_checkpoint(checkpoint, trainer, config, data.metadata, initial, history)
        if observer is not None:
            observer(trainer, config, data.metadata, initial, history, epoch + 2, 1,
                     cumulative_updates, cumulative_examples, None)
        if early is not None and epoch == 0:
            save_checkpoint(early / checkpoint.name, trainer, config, data.metadata, initial, history)
        outcome = history[-1]["validation"]
        print(f"{condition.name} epoch {epoch + 1}  accuracy {outcome['accuracy']:.2%}  "
              f"count CE {outcome['count_ce']:.5f}  train CPU {train_cpu:.2f}s", flush=True)

    model, _ = trainer.snapshot()
    model_path = models / f"{condition.name}.json"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    save_model(model, model_path)
    final = {
        "frozen_objectives": objective_probe(trainer, initial_batch),
    }
    if restore and condition.depth == 2:
        final["identity_restoration"] = restore_identity(trainer, initial_model, validation)
    return {
        "configuration": config, "stochastic_seed": condition.rng_seed, "initial": initial, "history": history,
        "architecture": architecture_summary(model), "final": final, "updates": cumulative_updates,
        "examples": cumulative_examples, "training_cpu_seconds": cumulative_cpu,
        "training_wall_seconds": sum(row["training_wall_seconds"] for row in history),
        "worker_peak_rss_kib": getrusage(RUSAGE_SELF).ru_maxrss, "worker_wall_seconds": perf_counter() - start_wall,
        "checkpoint_path": str(checkpoint), "model_path": str(model_path),
    }


def _setup_worker(schedules, kwargs):
    global _SCHEDULES, _RUN_OPTIONS
    _SCHEDULES, _RUN_OPTIONS = schedules, kwargs


def _work(condition):
    return run(condition, _SCHEDULES[condition.batch], **_RUN_OPTIONS)


def main():
    import platform

    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--condition", action="append")
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--epochs", type=int, default=5, choices=(1, 5, 15))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--validation-limit", type=int)
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--calibrated-h", type=float)
    parser.add_argument("--checkpoints-dir", type=Path)
    parser.add_argument("--models-dir", type=Path)
    parser.add_argument("--early-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-probes", action="store_true")
    args = parser.parse_args()
    names, seeds = args.condition or [], args.seed or [42]
    options = catalog(args.calibrated_h)
    if args.calibrate:
        if names:
            parser.error("the frozen calibration is a separate read-only command")
    elif not names or args.checkpoints_dir is None or args.models_dir is None:
        parser.error("specify conditions and checkpoint/model directories")
    if set(names) - options.keys() or len(set(names)) != len(names) or len(set(seeds)) != len(seeds):
        parser.error(f"specify distinct seeds and named conditions from {', '.join(options)}")
    if args.workers < 1:
        parser.error("worker count must be positive")

    def prepare(size, epochs):
        return prepare_epochs(args.data_dir, batch_size=size, split_seed=42, order_seed=4201, epochs=epochs,
                              download=args.download, train_limit=args.train_limit, validation_limit=args.validation_limit)

    if args.calibrate:
        write_report(args.output, calibrate(prepare(512, 1)))
        return

    cases = tuple(replace(options[name], seed=seed, name=f"{name}-{seed}") for seed in seeds for name in names)
    schedules = {size: prepare(size, args.epochs) for size in sorted({case.batch for case in cases})}
    kwargs = dict(checkpoints=args.checkpoints_dir, models=args.models_dir, early=args.early_dir,
                  resume=args.resume, probes=not args.no_probes)
    workers = min(len(cases), args.workers)
    started = perf_counter()
    if workers == 1:
        runs = [run(case, schedules[case.batch], **kwargs) for case in cases]
    else:
        method = "fork" if "fork" in multiprocessing.get_all_start_methods() else "spawn"
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context(method),
                                 initializer=_setup_worker, initargs=(schedules, kwargs)) as pool:
            runs = list(pool.map(_work, cases))
    write_report(args.output, {
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "host": platform.platform(), "thread_limits": {name: os.environ.get(name) for name in _THREADS}},
        "workers": workers, "sweep_wall_seconds": perf_counter() - started,
        "datasets": {size: data.metadata for size, data in schedules.items()}, "runs": runs,
    })


if __name__ == "__main__":
    main()
