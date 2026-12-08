"""Compare commitment and exposure weighting on the selected healthy shallow model."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from hashlib import file_digest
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

from lcl.adaptation import GlobalAdaptation, evidence_priority_probability
from lcl.learner import prepare_batch

from .epoch_data import prepare_epochs
from .io import add_data_arguments, write_report
from .step122_checkpoint import load_checkpoint, save_checkpoint
from .step122_learning import _prepared_window
from .step123_forgetting import HALF_LIFE_EXAMPLES, ExposureAdaptation, ForgettingTrainer, frozen_forecast
from .step123_interference import _functional, _summarize
from .step123_priority import _factory as priority_trainer, calibrate, validate_deterministic_reference
from .step124_learning import Condition, run_case, trainer_for


class TrackedCommitment(GlobalAdaptation):
    """Measure conditional expected commits on the actual stochastic trajectory."""

    def _propose(self, bits, batch, previous, probability):
        fit, retained = super()._propose(bits, batch, previous, probability)
        expected = probability * fit.metrics["eligible"]
        if self.commitment == "evidence":
            expected = evidence_priority_probability(fit.support[fit.eligible], self.threshold).sum(dtype=np.float64)
        fit.metrics["expected_commits_given_current_trace"] = float(expected)
        return fit, retained


@dataclass(frozen=True)
class PriorityCondition(Condition):
    commitment: str = "fixed"
    calibration_sha256: str = ""


@dataclass(frozen=True)
class ForgettingCondition(Condition):
    half_life_examples: int = HALF_LIFE_EXAMPLES
    reference_sha256: str = ""


def _digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _case_name(reference, mechanism):
    prefix, seed = reference.name.rsplit("-", 1)
    return f"{prefix}-{mechanism}-{seed}"


def _reference(path, epochs, required_epochs, args, *, targeted_basis=False):
    saved = load_checkpoint(path)
    condition = Condition(**saved.configuration)
    if (condition.depth, condition.connectivity, condition.objective, condition.policy,
            condition.eta, condition.match_opportunities) != (1, "sequential", "count", "statistical", 1, False):
        raise ValueError("the reference must be a deterministic one-bank count learner")
    if targeted_basis:
        if condition.basis == "point":
            raise ValueError("the targeted control requires an alternative receiving basis")
    elif condition.basis != "point":
        raise ValueError("the healthy reference must use the point basis")
    data = prepare_epochs(args.data_dir, batch_size=condition.batch, split_seed=42, order_seed=4201,
                          epochs=epochs, download=args.download)
    saved = load_checkpoint(path, configuration=asdict(condition), dataset=data.metadata)
    if len(saved.history) != required_epochs or not saved.adaptation["families"]:
        raise ValueError(f"the reference must contain statistical state after exactly {required_epochs} epochs")
    return condition, saved, data


def _priority_factory(case, model, *, state=None, adaptation=None):
    factory = priority_trainer if case.basis == "point" else trainer_for
    learner = factory(case, model, state=state, adaptation=adaptation)
    learner.adaptation = TrackedCommitment.from_payload(learner.adaptation.to_payload(arrays=True))
    return learner


def _forgetting_factory(case, model, *, state=None, adaptation=None):
    if case.half_life_examples != HALF_LIFE_EXAMPLES or case.eta != 1:
        raise ValueError("the forgetting comparison uses deterministic adaptation and one epoch of exposure")
    learner = ForgettingTrainer(model, state=state, objective=case.objective, backward=case.backward,
                                policy=case.policy, threshold=case.threshold, eta=case.eta, seed=case.rng_seed)
    learner.adaptation = (ExposureAdaptation(threshold=case.threshold, seed=case.rng_seed) if adaptation is None
                          else ExposureAdaptation.from_payload(adaptation))
    if learner.adaptation.threshold != learner.threshold:
        raise ValueError("the restored exposure state uses a different support threshold")
    return learner


def _stage_fork(case, saved, data, path, *, resume):
    """Persist a continuation prefix before switching to exposure-weighted future observations."""
    if resume and path.is_file():
        return
    examples = sum(row["examples"] for row in saved.history)
    adapted = ExposureAdaptation.from_reference(saved.adaptation, examples).to_payload(arrays=True)
    learner = _forgetting_factory(case, saved.model, state=saved.state, adaptation=adapted)
    save_checkpoint(path, learner, asdict(case), data.metadata, saved.initial, saved.history)
    fork = load_checkpoint(path, configuration=asdict(case), dataset=data.metadata)
    if (fork.model != saved.model or fork.state != saved.state or fork.history != saved.history
            or fork.adaptation["rng"] != saved.adaptation["rng"]
            or fork.adaptation["examples_processed"] != examples):
        raise AssertionError("an exposure branch must start from the exact shared checkpoint")
    for name, family in saved.adaptation["families"].items():
        for field, value in family.items():
            if fork.adaptation["families"][name][field].tobytes() != value.tobytes():
                raise AssertionError(f"forking changed the recorded {name} {field}")


def _epoch_summary(run_result):
    records = []
    keys = ("eligible", "committed", "consecutive_reversals", "positive_evidence", "historical_negative",
            "negative_history_with_positive_current", "committed_below_current_only_threshold",
            "expected_commits_given_current_trace")
    for epoch in run_result["history"]:
        family_tallies = {}
        for step in epoch["batches"]:
            for name, stats in step["families"].items():
                family_tallies.setdefault(name, Counter()).update({key: stats[key] for key in keys if key in stats})
        totals = sum(family_tallies.values(), Counter())
        records.append({"epoch": epoch["epoch"], "families": family_tallies, "totals": totals,
                        "functional_replay": _functional(epoch["batches"], run_result["configuration"]["objective"])})
    return records


def _setup_priority(data, options):
    global _DATA, _OPTIONS
    _DATA, _OPTIONS = data, options


def _train_priority(case):
    result = run_case(case, _DATA, **_OPTIONS, factory=_priority_factory)
    return {**result, "epoch_dynamics": _epoch_summary(result)}


def _run_priority(args, options):
    control, saved, data = _reference(args.reference_checkpoint, 5, 1, args, targeted_basis=args.targeted_basis)
    baseline = validate_deterministic_reference(args.deterministic_archive, saved, data.metadata)
    checkpoint_sha = _digest(args.reference_checkpoint)
    learner = trainer_for(control, saved.model, state=saved.state, adaptation=saved.adaptation)
    batches = tuple(map(prepare_batch, data.train[1][:32]))
    calibration = calibrate(learner, batches)
    print(f"Matched {calibration['expected_commits_per_arm']:.3f} expected commits on the frozen stream "
          f"with fixed probability {calibration['fixed_probability']:.9f}", flush=True)
    template = PriorityCondition(**asdict(control), calibration_sha256=checkpoint_sha)
    cases = (replace(template, name=_case_name(control, "priority"), commitment="evidence"),
             replace(template, name=_case_name(control, "fixed"), eta=calibration["fixed_probability"]))
    if args.workers == 1:
        _setup_priority(data, options)
        runs = [_train_priority(case) for case in cases]
    else:
        method = "fork" if "fork" in multiprocessing.get_all_start_methods() else "spawn"
        with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context(method),
                                 initializer=_setup_priority, initargs=(data, options)) as pool:
            runs = list(pool.map(_train_priority, cases))
    if _digest(args.reference_checkpoint) != checkpoint_sha:
        raise AssertionError("priority changed its frozen calibration checkpoint")
    return {"datasets": {control.batch: data.metadata}, "runs": runs, "targeted_basis": args.targeted_basis,
            "deterministic_reference": {"archive": str(args.deterministic_archive), **baseline},
            "calibration": {"checkpoint": str(args.reference_checkpoint), "sha256": checkpoint_sha,
                            "through_epoch": 1, "training_order_seed": data.metadata["order_seeds"][1],
                            "start_offset": 0, "examples": sum(len(labels) for _, labels in batches), **calibration}}


def _run_forgetting(args, options):
    control, saved, data = _reference(args.reference_checkpoint, 15, 5, args)
    checkpoint_sha = _digest(args.reference_checkpoint)
    case = ForgettingCondition(**{**asdict(control), "name": _case_name(control, "forgetting")},
                               reference_sha256=checkpoint_sha)
    destination = args.checkpoints_dir / f"{case.name}.npz"
    _stage_fork(case, saved, data, destination, resume=args.resume)
    result = run_case(case, data, **{**options, "resume": True}, factory=_forgetting_factory)
    endpoint = load_checkpoint(destination, configuration=asdict(case), dataset=data.metadata)
    if endpoint.adaptation["examples_processed"] != result["examples"]:
        raise AssertionError("the restored exposure clock diverged from observed training examples")

    frozen_trainer = trainer_for(control, saved.model, state=saved.state, adaptation=saved.adaptation)
    batches = data.train[5][:max(1, 8192 // control.batch)]
    offset = sum(len(labels) for _, labels in batches)
    holdout = _prepared_window(data.train[5], offset, offset + 512)
    forecast = frozen_forecast(frozen_trainer, tuple(map(prepare_batch, batches)), holdout, detailed=True)
    transfer = {}
    for category in ("gained", "lost"):
        values = {(row["family"], row["index"]): row["gains"]["holdout_batch"]
                  for row in forecast["isolated_loss_changes"] if row["group"] == category}
        transfer[category] = _summarize(list(values.values()))
    if _digest(args.reference_checkpoint) != checkpoint_sha:
        raise AssertionError("forgetting changed the shared branch-point checkpoint")
    return {"datasets": {control.batch: data.metadata}, "runs": [{**result, "epoch_dynamics": _epoch_summary(result)}],
            "deterministic_reference": {"checkpoint": str(args.reference_checkpoint), "sha256": checkpoint_sha,
                                        "configuration": saved.configuration, "reference_through_epoch": 5,
                                        "branch_preserved": True},
            "half_life_examples": HALF_LIFE_EXAMPLES, "exposure_clock_at_endpoint": endpoint.adaptation["examples_processed"],
            "frozen_forecast": {**forecast, "training_order_seed": data.metadata["order_seeds"][5],
                                "independent_training_start_offset": offset, "independent_training_examples": len(holdout[1]),
                                "independent_gain_deduplicated_by_entry": transfer}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    studies = parser.add_subparsers(dest="study", required=True)
    priority = studies.add_parser("priority", help="compare rate-one priority with calibrated fixed commitment")
    priority.add_argument("--deterministic-archive", required=True, type=Path)
    priority.add_argument("--workers", type=int, choices=(1, 2), default=2)
    priority.add_argument("--targeted-basis", action="store_true", help="apply the same controls to a selected overlapping basis")
    forgetting = studies.add_parser("forgetting", help="continue healthy epoch-five evidence with exposure weighting")
    for study in (priority, forgetting):
        add_data_arguments(study)
        study.add_argument("--reference-checkpoint", required=True, type=Path)
        study.add_argument("--checkpoints-dir", required=True, type=Path)
        study.add_argument("--models-dir", required=True, type=Path)
        study.add_argument("--output", required=True, type=Path)
        study.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    options = {"checkpoints": args.checkpoints_dir, "models": args.models_dir, "early": None, "resume": args.resume}
    started = perf_counter()
    result = (_run_priority if args.study == "priority" else _run_forgetting)(args, options)
    write_report(args.output, {"study": args.study, "wall_seconds": perf_counter() - started,
                              "environment": {"python": platform.python_version(), "numpy": np.__version__,
                                              "thread_limits": {key: os.environ.get(key) for key in _THREADS}}, **result})


if __name__ == "__main__":
    main()
