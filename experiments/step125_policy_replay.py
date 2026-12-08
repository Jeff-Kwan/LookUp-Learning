"""Replay committed family masks from the Step 12.5 warm policy comparison."""

import argparse
from copy import copy
import gzip
import json
from math import isclose
from pathlib import Path

from lcl.learner import prepare_batch

from .epoch_data import prepare_epochs
from .io import add_data_arguments, write_report
from .step122_checkpoint import load_checkpoint
from .step123_equivalence import _same
from .step125_learning import Condition, trainer_for
from .step125_replay import ReplayPair, _collective, paired_batches


_PARTITIONS = ("fitting", "separate")
_WARM_MODES = ("alternating", "synchronous_half", "substeps")
_METRICS = ("eligible", "committed")


def _summarize(trainer, before, fitting, separate, masks):
    frozen = copy(trainer)
    frozen.banks, frozen.head_bits = before
    result = _collective(ReplayPair(frozen, fitting, separate), masks)
    families = result["families"]
    result["head_body_interaction"] = {
        split: families["UTO"][split]["gain"] - families["UT"][split]["gain"] - families["O"][split]["gain"]
        for split in _PARTITIONS
    }
    return result


def _verify_gain(actual, expected):
    for split in _PARTITIONS:
        if not isclose(actual[split]["gain"], expected[split]["gain"], rel_tol=0, abs_tol=1e-14):
            raise AssertionError(f"Replayed {split} count gain does not match the archived transition.")


def _probe(trainer, before, update, fitting, separate, logged):
    committed = {name: fit.accepted for name, fit in update.entries.items()}
    result = {"committed": _summarize(trainer, before, fitting, separate, committed)}
    if any(fit.accepted.sum() != fit.eligible.sum() for fit in update.entries.values()):
        eligible = {name: fit.eligible for name, fit in update.entries.items()}
        result["all_eligible"] = _summarize(trainer, before, fitting, separate, eligible)
    archived = logged.get("full_batch")
    actual = result["committed"]["families"]["UTO"]
    if archived:
        _verify_gain(actual, {split: archived[split]["actual"] for split in _PARTITIONS})
    if update.transitions:
        parts = []
        for step, expected in zip(update.transitions, logged["actual_substeps"], strict=True):
            masks = {name: fit.accepted for name, fit in step.entries.items()}
            part = _summarize(trainer, step.before, fitting, separate, masks)
            _verify_gain(part["families"]["UTO"], expected)
            parts.append(part)
        result["actual_substeps"] = parts
    result["matched_archived_full_batch_gains"] = archived is not None
    return result


def _replay(run, fork, data, epoch):
    case = Condition(**run["configuration"])
    endpoint = load_checkpoint(run["checkpoint_path"], configuration=run["configuration"], dataset=data.metadata)
    trainer = trainer_for(case, fork.model, state=fork.state, adaptation=fork.adaptation,
                          completed_updates=fork.initial["step125_cursor"]["updates"])
    samples = []
    for batch, (packed, logged) in enumerate(zip(data.train[epoch - 1], endpoint.history[epoch - 1]["batches"],
                                                 strict=True), 1):
        before = tuple(trainer.banks), trainer.head_bits
        update = trainer.step(prepare_batch(packed))
        for name, fit in update.entries.items():
            if any(fit.metrics[key] != logged["families"][name][key] for key in _METRICS):
                raise AssertionError(f"{case.name} batch {batch} {name} counts differ from archive.")
        if "functional" in logged:
            fit, separate, separate_index = paired_batches(data, epoch, batch)
            record = _probe(trainer, before, update, fit, separate, logged["functional"])
            samples.append({"fitting_batch": batch, "separate_batch": separate_index, **record})

    model, state = trainer.snapshot()
    if (model != endpoint.model or state != endpoint.state
            or not _same(trainer.adaptation.to_payload(arrays=True), endpoint.adaptation)):
        raise AssertionError(f"{case.name} endpoint program or optimizer state differs from archive.")
    print(f"{case.name}: matched all minibatch counts and endpoint state with {len(samples)} exact replays.",
          flush=True)
    return {"configuration": run["configuration"], "checkpoint": run["checkpoint_path"], "samples": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    results = Path("experiments/results")
    parser.add_argument("--fork", type=Path, default=results / "step125-checkpoints/collapse/epoch4.npz")
    parser.add_argument("--original", type=Path, default=results / "step125-collapse.json.gz")
    parser.add_argument("--warm", type=Path, default=results / "step125-warm-controls.json.gz")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with gzip.open(args.original, "rt") as stream:
        original, = json.load(stream)["runs"]
    with gzip.open(args.warm, "rt") as stream:
        warm = [run for run in json.load(stream)["runs"] if run["configuration"].get("mode") in _WARM_MODES]
    if {run["configuration"]["mode"] for run in warm} != set(_WARM_MODES):
        parser.error("The warm archive must contain alternating, matched opportunities and two substeps.")
    dataset = original["configuration"]
    fork = load_checkpoint(args.fork)
    cursor = fork.initial["step125_cursor"]
    epoch = cursor["epoch"]
    if cursor["batch"] != 1 or len(fork.history) != epoch - 1:
        parser.error("The fork must be an end-of-epoch reference checkpoint.")
    data = prepare_epochs(args.data_dir, batch_size=dataset["batch"], split_seed=42, order_seed=4201,
                          epochs=epoch, download=args.download)
    runs = [_replay(run, fork, data, epoch) for run in (original, *warm)]
    write_report(args.output, {"fork": str(args.fork), "epoch": epoch, "original_archive": str(args.original),
                               "warm_archive": str(args.warm), "data": data.metadata, "runs": runs})


if __name__ == "__main__":
    main()
