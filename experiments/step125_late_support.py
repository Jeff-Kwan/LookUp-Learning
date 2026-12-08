"""Reconstruct and replay matched late support-four coupling states."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from math import isclose
import multiprocessing
import os
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ.setdefault(name, "1")

import numpy as np

from .epoch_data import prepare_epochs
from .io import add_data_arguments, write_report
from .step122_checkpoint import load_checkpoint, save_checkpoint
from .step122_learning import run
from .step124_composition import probe_composition
from .step125_learning import Condition, _same_epoch_holdout, _sample_probe, build_for, trainer_for
from .step125_replay import _trainer, paired_batches, replay


# First batches give matching state controls. The later batches are the
# high-turnover points in the quarters containing the two warm declines.
_WINDOWS = ((8, 1), (8, 91), (9, 1), (9, 94))


def _rebuild(arm, name, results, checkpoints, data):
    reference_path = results / f"step125-{arm}-continuation.json.gz"
    with gzip.open(reference_path, "rt", encoding="utf-8") as stream:
        reference = next(row for row in json.load(stream)["runs"] if row["configuration"]["name"] == name)
    source = results / "step125-checkpoints" / "epoch5" / f"{name}.npz"
    case = Condition(**reference["configuration"])
    windows = {}
    last_recent = {}

    def observe(trainer, config, dataset, initial, history, epoch, batch, updates, examples, update):
        is_window = (epoch, batch) in _WINDOWS
        ends_epoch = update is not None and batch == len(data.train[epoch - 1]) + 1
        if not is_window and not ends_epoch:
            return
        if update is not None:
            last_recent.clear()
            last_recent.update({key: np.flatnonzero(fit.accepted).tolist()
                                for key, fit in update.entries.items() if fit.accepted.any()})
        if not is_window:
            return
        path = checkpoints / f"{arm}-e{epoch}-b{batch:03}.npz"
        cursor = {"epoch": epoch, "batch": batch, "updates": updates, "examples": examples}
        metadata = {**initial, "step125_cursor": cursor, "step125_recent": last_recent}
        save_checkpoint(path, trainer, config, dataset, metadata, history)
        windows[epoch, batch] = path

    with TemporaryDirectory(prefix=f"lcl-support-{arm}-") as directory:
        work = Path(directory)
        copyfile(source, work / source.name)
        rebuilt = run(
            case, data, checkpoints=work, models=work, early=None, resume=True,
            builder=build_for, factory=trainer_for, restore=False, objective_probe=probe_composition,
            epoch_probe=probe_composition, separate_probe=_same_epoch_holdout, update_probe=_sample_probe,
            observer=observe,
        )

    if tuple(sorted(windows)) != _WINDOWS:
        raise AssertionError("The intended replay checkpoints were not captured.")
    first = len(load_checkpoint(source).history)
    for index, actual in enumerate(rebuilt["history"][first:], first):
        expected = reference["history"][index]
        for key in ("epoch", "examples", "updates", "training", "validation", "representation",
                    "frozen_computation"):
            if actual[key] != expected[key]:
                raise AssertionError((name, index + 1, key))
        for x, y in zip(actual["batches"], expected["batches"], strict=True):
            if x["families"] != y["families"]:
                raise AssertionError((name, index + 1, x["updates"], "families"))
        for x, y in zip(actual["checkpoints"], expected["checkpoints"], strict=True):
            for key in ("examples", "updates", "training_probe", "validation"):
                if x[key] != y[key]:
                    raise AssertionError((name, index + 1, x["updates"], key))
    records = []
    for (epoch, batch), path in windows.items():
        saved = load_checkpoint(path, dataset=data.metadata)
        fitting, separate, number = paired_batches(data, epoch, batch)
        record = replay(_trainer(saved), fitting, separate, recent=saved.initial["step125_recent"])
        expected = reference["history"][epoch - 1]["batches"][batch - 1]
        for family, evidence in record["evidence"].items():
            if evidence["eligible"] != expected["families"][family]["committed"]:
                raise AssertionError((arm, epoch, batch, family, "mask count mismatch"))
        for split, row in expected.get("functional", {}).get("full_batch", {}).items():
            cited = record["collective"]["families"]["UTO"][split]["gain"]
            if not isclose(cited, row["actual"]["gain"], rel_tol=0, abs_tol=1e-12):
                raise AssertionError((arm, epoch, batch, split, "gain mismatch"))
        records.append({
            "label": f"{arm}-e{epoch}-b{batch:03}", "checkpoint": str(path),
            "configuration": saved.configuration, "epoch": epoch, "fitting_batch": batch,
            "separate_batch": number, "order_seed": data.metadata["order_seeds"][epoch - 1],
            "train_order_sha256": data.metadata["train_order_sha256"][epoch - 1], **record,
        })
    return {"reference_archive": str(reference_path), "source": str(source),
            "reconstructed_updates": sum(e["updates"] for e in rebuilt["history"][first:]),
            "matches_reference": True}, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--results", type=Path, default=Path("experiments/results"))
    parser.add_argument("--checkpoints-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = prepare_epochs(args.data_dir, batch_size=512, split_seed=42, order_seed=4201, epochs=9,
                          download=args.download)
    method = "fork" if "fork" in multiprocessing.get_all_start_methods() else "spawn"
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context(method)) as workers:
        jobs = [workers.submit(_rebuild, arm, name, args.results, args.checkpoints_dir, data)
                for arm, name in (("warm", "warm-h4-42"), ("cold", "coupling-h4-b512-42"))]
        receipts, records = zip(*(job.result() for job in jobs), strict=True)
    write_report(args.output, {"reconstruction": receipts, "cases": [row for group in records for row in group]})


if __name__ == "__main__":
    main()
