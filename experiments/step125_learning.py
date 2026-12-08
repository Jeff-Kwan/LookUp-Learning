"""Train the measured Step 12.5 controls and fork saved LCL programs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, is_dataclass, replace
from hashlib import file_digest, sha256
import multiprocessing
import os
from pathlib import Path
import platform
from time import perf_counter

_THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")
if __name__ == "__main__":
    for name in _THREADS:
        os.environ.setdefault(name, "1")

import numpy as np

from lcl.learner import prepare_batch
from lcl.stability import count_gain

from .epoch_data import prepare_epochs
from .io import add_data_arguments, write_report
from .step122_checkpoint import load_checkpoint, save_checkpoint
from .step122_diagnostics import _apply, _edit, _motion, _oracle_loss
from .step122_learning import run
from .step124_composition import probe_composition
from .step124_learning import Condition as ReferenceCondition, build_for, catalog as reference_catalog
from .step124_learning import trainer_for as reference_trainer
from .step124_shallow import probe_update


@dataclass(frozen=True)
class Condition(ReferenceCondition):
    mode: str = "ordinary"
    source_sha256: str = ""


def catalog():
    inherited = reference_catalog()
    base = Condition(**asdict(inherited["coupling4"]))
    xor = Condition(**asdict(inherited["xor4"]))
    cases = [
        replace(base, name="coupling-h4-b512", threshold=4),
        replace(base, name="coupling-h8-b512", threshold=8),
        replace(base, name="coupling-h2-b128", batch=128),
        replace(base, name="coupling-h4-b128", threshold=4, batch=128),
        replace(xor, name="xor-h4-b512", threshold=4),
    ]
    for mode in ("acceptance", "alternating", "substeps", "synchronous_half", "frozen"):
        cases.append(replace(base, name=f"warm-{mode.replace('_', '-')}", mode=mode))
        if mode != "frozen":
            cases.append(replace(base, name=f"cold-{mode.replace('_', '-')}", mode=mode))
    for support in (4, 8):
        cases.append(replace(base, name=f"warm-h{support}", threshold=support))
    return {case.name: case for case in cases}


def trainer_for(case, model, *, state=None, adaptation=None, completed_updates=None):
    if case.mode == "ordinary":
        return reference_trainer(case, model, state=state, adaptation=adaptation)
    from lcl.stability import StabilityTrainer

    return StabilityTrainer(
        model, state=state, objective=case.objective, backward=case.backward,
        policy=case.policy, threshold=case.threshold, eta=case.eta, seed=case.rng_seed,
        optimizer_state=adaptation, mode=case.mode, completed_updates=completed_updates,
    )


def _study_metrics(update):
    info = getattr(update, "collective", None)
    if info is None:
        return {}
    info = asdict(info) if is_dataclass(info) else dict(info)
    if info.get("accepted_proposal") is False and info.get("rejected", 0) > 0:
        digest = sha256()
        for family, fit in sorted(update.entries.items()):
            digest.update(family.encode())
            digest.update(np.packbits(fit.eligible, axis=None, bitorder="little").tobytes())
        info["rejected_mask_sha256"] = digest.hexdigest()
    return {"collective_policy": info}


def _sample_probe(trainer, before, update, batch, holdout, *, objective):
    result = probe_update(trainer, before, update, batch, holdout, objective=objective)
    substeps = update.transitions
    transitions = [{"accepted": {name: int(fit.accepted.sum()) for name, fit in transition.entries.items()}}
                   for transition in substeps]
    acceptance = update.collective is not None and update.collective["mode"] == "acceptance"
    provisional = None
    if acceptance and update.collective["rejected"]:
        provisional = _edit(before, {name: fit.eligible for name, fit in update.entries.items()})

    def measure(start, end, labels):
        a, b = start.head.scores, end.head.scores
        gain = (count_gain(a, b, labels) if objective == "count" else
                float((_oracle_loss(a, labels, objective) - _oracle_loss(b, labels, objective)).mean()))
        return {"gain": gain, "movement": _motion(start, end)}

    # The inherited diagnostics use a 64-example slice. Record transitions
    # on the complete fitting minibatch and its complete separate batch too.
    result["full_batch"] = {}
    for label, (inputs, targets) in (("fitting", batch), ("separate", holdout)):
        start = update.forward if label == "fitting" else _apply(trainer, inputs, before)
        end = trainer.forward(inputs)
        actual = measure(start, end, targets)
        row = {"examples": len(targets), "actual": actual}
        if acceptance:
            row["provisional"] = (actual if provisional is None else
                                  measure(start, _apply(trainer, inputs, provisional), targets))
        result["full_batch"][label] = row
        contexts = [start, *(_apply(trainer, inputs, step.after) for step in substeps[:-1]), end]
        for index, transition in enumerate(transitions):
            transition[label] = measure(contexts[index], contexts[index + 1], targets)
    if transitions:
        result["actual_substeps"] = transitions
    return result


def _same_epoch_holdout(batches, number):
    size = max(len(labels) for _, labels in batches)
    for offset in range(1, len(batches)):
        index = (number - 1 + offset) % len(batches)
        if len(batches[index][1]) == size:
            return prepare_batch(batches[index])
    if len(batches) > 1:
        return prepare_batch(batches[number % len(batches)])
    raise ValueError("A held-out replay requires at least two minibatches in this epoch.")


def _read_fork(case, path, schedule, destination, resume):
    saved = load_checkpoint(path, dataset=schedule.metadata)
    cursor = saved.initial.get("step125_cursor")
    if cursor is None or cursor["batch"] != 1 or cursor["epoch"] != len(saved.history) + 1 or not saved.history:
        raise ValueError("Warm starts require a completed-epoch reference checkpoint.")
    if (saved.configuration["connectivity"], saved.configuration["batch"], saved.configuration["seed"]) != (
            case.connectivity, case.batch, case.seed):
        raise ValueError("The warm start does not match the condition's architecture, batch size, and seed.")
    if not resume or not destination.is_file():
        adaptation = {**saved.adaptation, "threshold": float(case.threshold)}
        learner = trainer_for(case, saved.model, state=saved.state, adaptation=adaptation,
                              completed_updates=cursor["updates"])
        metadata = {key: value for key, value in saved.initial.items() if not key.startswith("step125_")}
        metadata["step125_fork"] = {"source_checkpoint": str(path), "source_sha256": case.source_sha256,
                                    "next_epoch": cursor["epoch"], "prior_updates": cursor["updates"],
                                    "prior_examples": cursor["examples"], "preserved_moments": True}
        save_checkpoint(destination, learner, asdict(case), schedule.metadata, metadata, saved.history)
        stored = load_checkpoint(destination, configuration=asdict(case), dataset=schedule.metadata)
        for family, prior in saved.adaptation["families"].items():
            latter = stored.adaptation["families"][family]
            if any(value.tobytes() != latter[key].tobytes() for key, value in prior.items()):
                raise AssertionError("Warm-starting changed the recorded moment arrays.")
        if stored.model != saved.model or stored.state != saved.state or stored.adaptation["rng"] != saved.adaptation["rng"]:
            raise AssertionError("Warm-starting changed the executable or RNG.")


def _configure(schedules, options, source):
    global _SCHEDULES, _OPTIONS, _SOURCE
    _SCHEDULES, _OPTIONS, _SOURCE = schedules, options, source


def _work(case):
    data = _SCHEDULES[case.batch]
    opts = dict(_OPTIONS)
    if _SOURCE is not None:
        _read_fork(case, _SOURCE, data, opts["checkpoints"] / f"{case.name}.npz", opts["resume"])
        opts["resume"] = True
    return run(case, data, **opts, builder=build_for, factory=trainer_for, restore=False,
               objective_probe=probe_composition, epoch_probe=probe_composition,
               separate_probe=_same_epoch_holdout, update_probe=_sample_probe, update_metrics=_study_metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    presets = catalog()
    parser.add_argument("--condition", choices=presets, action="append", required=True)
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--fork", type=Path)
    parser.add_argument("--epochs", type=int, choices=(1, 5, 10, 15), default=5)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--checkpoints-dir", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--validation-limit", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or len(set(args.condition)) != len(args.condition):
        parser.error("provide distinct conditions and at least one worker")
    if any(name.startswith("warm-") != (args.fork is not None) for name in args.condition):
        parser.error("warm conditions require a fork checkpoint, cold conditions start from initialization")
    seeds, source_digest = args.seed or [42], ""
    if args.fork is not None:
        saved = load_checkpoint(args.fork)
        seeds = [saved.configuration["seed"]]
        if args.seed is not None and args.seed != seeds:
            parser.error("the requested seed differs from the fork")
        with args.fork.open("rb") as stream:
            source_digest = file_digest(stream, "sha256").hexdigest()
    cases = tuple(replace(presets[name], name=f"{name}-{seed}", seed=seed, source_sha256=source_digest)
                  for seed in seeds for name in args.condition)
    schedules = {
        size: prepare_epochs(args.data_dir, batch_size=size, split_seed=42, order_seed=4201, epochs=args.epochs,
                             train_limit=args.train_limit, validation_limit=args.validation_limit, download=args.download)
        for size in sorted({case.batch for case in cases})
    }
    options = {"checkpoints": args.checkpoints_dir, "models": args.models_dir, "early": None, "resume": args.resume}
    workers, started = min(args.workers, len(cases)), perf_counter()
    if workers == 1:
        _configure(schedules, options, args.fork)
        outcomes = [_work(case) for case in cases]
    else:
        method = "fork" if "fork" in multiprocessing.get_all_start_methods() else "spawn"
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context(method),
                                 initializer=_configure, initargs=(schedules, options, args.fork)) as pool:
            outcomes = list(pool.map(_work, cases))
    write_report(args.output, {"datasets": {size: data.metadata for size, data in schedules.items()},
                               "environment": {"python": platform.python_version(), "numpy": np.__version__,
                                               "host": platform.platform()},
                               "workers": workers, "sweep_wall_seconds": perf_counter() - started, "runs": outcomes})


if __name__ == "__main__":
    main()
