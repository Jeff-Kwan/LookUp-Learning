"""Compare evidence-priority and rate-matched uniform commitment."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
import gzip
from hashlib import file_digest
import json
import multiprocessing
import os
from pathlib import Path
from time import perf_counter

if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ.setdefault(name, "1")

import numpy as np

from lcl.adaptation import ScaledMoments, evidence_priority_probability
from lcl.learner import ArrayTrainer, prepare_batch

from .epoch_data import prepare_epochs
from .io import add_data_arguments, write_report
from .step122_checkpoint import load_checkpoint
from .step122_learning import run, trainer_for
from .step123_diagnostics import _adaptation_fingerprint
from .step123_interference import _frozen_families
from .step123_learning import Condition, build_for
from .training_checkpoint import _data_identity


@dataclass(frozen=True)
class PriorityCondition(Condition):
    commitment: str = "fixed"
    calibration_sha256: str = ""


def calibrate(trainer, batches):
    """Estimate both policies' counts on identical frozen eligibility populations."""
    before = trainer.snapshot(), _adaptation_fingerprint(trainer)
    states = trainer.adaptation.states
    threshold = trainer.adaptation.threshold
    rows = []
    for batch in batches:
        eligible_count, expected = 0, 0.0
        by_family = {}
        for family, bits, moment in _frozen_families(trainer, batch):
            opposing = moment.signed * (1 - 2 * bits.astype(np.int8, copy=False))
            current = ScaledMoments(opposing, moment.squared, moment.exponent)
            support = states[family].merged(current).support()
            eligible = (support >= threshold) & (opposing > 0)
            count = int(np.count_nonzero(eligible))
            family_expected = float(evidence_priority_probability(support[eligible], threshold).sum(dtype=np.float64))
            eligible_count += count
            expected += family_expected
            by_family[family] = {"eligible": count, "evidence_expected_commits": family_expected}
        rows.append({"eligible": eligible_count, "evidence_expected_commits": expected, "families": by_family})
    if (trainer.snapshot(), _adaptation_fingerprint(trainer)) != before:
        raise AssertionError("Priority calibration changed the archived executable or history.")
    eligible = sum(row["eligible"] for row in rows)
    expected = sum(row["evidence_expected_commits"] for row in rows)
    if not 0 < expected < eligible:
        raise ValueError("The frozen calibration must produce a nontrivial matched commitment probability.")
    fixed_probability = expected / eligible
    for row in rows:
        row["fixed_expected_commits"] = fixed_probability * row["eligible"]
        for item in row["families"].values():
            item["fixed_expected_commits"] = fixed_probability * item["eligible"]
    return {"evidence_rate": 1.0, "fixed_probability": fixed_probability, "eligible": eligible,
            "expected_commits_per_arm": expected, "batches": rows, "checkpoint_unchanged": True}


def validate_deterministic_reference(path, calibration, dataset):
    """Bind the comparison to the archived deterministic run and exact prefix."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        reference = json.load(stream)
    matched = [row for row in reference["runs"] if row["configuration"] == calibration.configuration]
    if len(matched) != 1 or len(matched[0]["history"]) != 5:
        raise ValueError("The deterministic reference must contain the matching five-epoch condition.")
    archived_data = reference["datasets"][str(calibration.configuration["batch"])]
    if _data_identity(archived_data, 5) != _data_identity(dataset, 5):
        raise ValueError("The deterministic reference has a different data schedule.")
    prefix = matched[0]["history"][0]
    for key in ("validation", "training", "representation", "batches"):
        if prefix[key] != calibration.history[0][key]:
            raise ValueError(f"The deterministic calibration epoch does not replay the archived {key}.")
    return {"condition": calibration.configuration["name"], "epochs": 5,
            "order_seeds": archived_data["order_seeds"], "train_order_sha256": archived_data["train_order_sha256"],
            "first_epoch_replay_exact": True}


def _factory(condition, model, *, state=None, adaptation=None):
    return ArrayTrainer(
        model, state=state, objective=condition.objective, backward=condition.backward, policy=condition.policy,
        threshold=condition.threshold, eta=condition.eta, seed=condition.rng_seed, optimizer_state=adaptation,
        commitment=condition.commitment,
    )


def _configure(schedules, args):
    global _SCHEDULES, _OPTIONS
    _SCHEDULES, _OPTIONS = schedules, args


def _work(condition):
    trained = run(condition, _SCHEDULES, **_OPTIONS, builder=build_for, factory=_factory, restore=False)
    turnover = []
    for epoch in trained["history"]:
        families = {}
        for row in epoch["batches"]:
            for name, family in row["families"].items():
                tallies = families.setdefault(name, Counter())
                for key in ("eligible", "committed", "consecutive_reversals"):
                    tallies[key] += family[key]
        turnover.append({"epoch": epoch["epoch"], "families": families,
                         "committed": sum(row["committed"] for row in families.values()),
                         "eligible": sum(row["eligible"] for row in families.values())})
    return {**trained, "realized_turnover": turnover}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--calibration-checkpoint", type=Path, required=True)
    parser.add_argument("--deterministic-reference", type=Path, required=True)
    parser.add_argument("--checkpoints-dir", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    started = perf_counter()
    with args.calibration_checkpoint.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    saved = load_checkpoint(args.calibration_checkpoint)
    condition = PriorityCondition(**saved.configuration, calibration_sha256=digest)
    if (len(saved.history) != 1 or condition.policy != "statistical" or condition.eta != 1
            or condition.match_opportunities):
        parser.error("Calibration needs a deterministic statistical checkpoint after exactly one epoch.")
    data = prepare_epochs(args.data_dir, batch_size=condition.batch, split_seed=42, order_seed=4201, epochs=5,
                          download=args.download)
    load_checkpoint(args.calibration_checkpoint, dataset=data.metadata)
    reference = validate_deterministic_reference(args.deterministic_reference, saved, data.metadata)
    frozen = trainer_for(condition, saved.model, state=saved.state, adaptation=saved.adaptation)
    calibration = calibrate(frozen, [prepare_batch(batch) for batch in data.train[1][:32]])
    probability = calibration["fixed_probability"]
    print(f"Frozen calibration matched {calibration['expected_commits_per_arm']:.2f} expected commitments "
          f"across {calibration['eligible']} eligible entries; fixed probability {probability:.9f}", flush=True)
    stem, seed = condition.name.rsplit("-", 1)
    cases = (replace(condition, name=f"{stem}-evidence-{seed}", commitment="evidence"),
             replace(condition, name=f"{stem}-fixed-matched-{seed}", eta=probability))
    options = {"checkpoints": args.checkpoints_dir, "models": args.models_dir, "early": None, "resume": args.resume}
    if args.workers == 1:
        _configure(data, options)
        runs = [_work(case) for case in cases]
    else:
        method = "fork" if "fork" in multiprocessing.get_all_start_methods() else "spawn"
        with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context(method),
                                 initializer=_configure, initargs=(data, options)) as pool:
            runs = list(pool.map(_work, cases))
    write_report(args.output, {
        "deterministic_reference": str(args.deterministic_reference), "deterministic_reference_validation": reference,
        "dataset": data.metadata,
        "calibration": {"checkpoint": str(args.calibration_checkpoint), "file_sha256": digest,
                        "order_seed": data.metadata["order_seeds"][1], "order_offset": 0,
                        "examples": 32 * condition.batch, **calibration},
        "runs": runs, "workers": args.workers, "sweep_wall_seconds": perf_counter() - started,
    })


if __name__ == "__main__":
    main()
