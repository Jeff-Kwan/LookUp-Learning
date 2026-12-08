"""Reconstruct the deterministic coupling trajectory and capture collapse checkpoints."""

import argparse
import gzip
import json
import os
from pathlib import Path
from dataclasses import replace

if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ.setdefault(name, "1")

import numpy as np

from .epoch_data import prepare_epochs
from .io import add_data_arguments, write_report
from .step122_checkpoint import load_checkpoint, save_checkpoint
from .step123_equivalence import _same
from .step124_learning import catalog, run_case


class Capture:
    """Save read-only probes and the last accepted exposure per entry."""

    def __init__(self, directory, *, dense=True):
        self.directory = directory
        self.dense = dense
        self.last_changes = {}
        self.previous = {}
        self.records = []

    def __call__(self, trainer, config, dataset, initial, history, epoch, batch, updates, examples, update):
        if update is not None:
            self.previous = {}
            for name, proposal in update.entries.items():
                accepted = proposal.accepted
                if name not in self.last_changes:
                    self.last_changes[name] = np.zeros(accepted.shape, dtype=np.int32)
                self.last_changes[name][accepted] = examples
                if accepted.any():
                    self.previous[name] = np.flatnonzero(accepted).tolist()
        if batch == 1:
            name = "initial" if epoch == 1 else f"epoch{epoch - 1}"
        elif self.dense and (
            (epoch in (3, 4) and batch - 1 in (27, 54, 81))
            or (epoch == 5 and batch - 1 in (1, 4, 8, 14, 27, 41, 54, 67, 81, 94))
        ):
            name = f"e{epoch}-b{batch - 1:03}"
        else:
            return
        path = self.directory / f"{name}.npz"
        age_path = path.with_suffix(".ages.npz")
        cursor = {"epoch": epoch, "batch": batch, "updates": updates, "examples": examples}
        metadata = {**initial, "step125_cursor": cursor, "step125_recent": self.previous}
        save_checkpoint(path, trainer, config, dataset, metadata, history)
        np.savez_compressed(age_path, **self.last_changes)
        self.records.append({"label": name, "checkpoint": str(path), "last_commit_exposure": str(age_path), **cursor})


def verify(run, reference):
    if run["configuration"] != reference["configuration"]:
        raise ValueError("Archived and reconstructed coupling configurations differ.")
    if len(run["history"]) != 5 or len(reference["history"]) != 5:
        raise ValueError("The Step 12.4 reconstruction compares five complete epochs.")
    for actual, expected in zip(run["history"], reference["history"], strict=True):
        for key in ("epoch", "examples", "updates", "training", "validation", "representation"):
            if actual[key] != expected[key]:
                raise AssertionError((actual["epoch"], key))
        for a, b in zip(actual["batches"], expected["batches"], strict=True):
            if a["families"] != b["families"]:
                raise AssertionError((actual["epoch"], a["updates"], "families"))
    a, b = (load_checkpoint(item["checkpoint_path"]) for item in (run, reference))
    if a.model != b.model or a.state != b.state or not _same(a.adaptation, b.adaptation):
        raise AssertionError("Endpoint model or statistical state differs from Step 12.4.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--snapshots", type=Path, required=True)
    parser.add_argument("--checkpoints-dir", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = prepare_epochs(args.data_dir, batch_size=512, split_seed=42, order_seed=4201, epochs=5,
                          download=args.download)
    case = replace(catalog()["coupling4"], name=f"coupling4-{args.seed}", seed=args.seed)
    capture = Capture(args.snapshots, dense=args.seed == 42)
    result = run_case(case, data, checkpoints=args.checkpoints_dir, models=args.models_dir,
                      early=None, resume=False, observer=capture)
    path = ("step124-reversible.json.gz" if args.seed == 42 else "step124-confirmation-composition.json.gz")
    archive = Path("experiments/results") / path
    with gzip.open(archive, "rt", encoding="utf-8") as stream:
        ref = next(run for run in json.load(stream)["runs"] if run["configuration"]["name"] == case.name)
    verify(result, ref)
    write_report(args.output, {"datasets": {case.batch: data.metadata}, "runs": [result], "snapshots": capture.records,
                               "reference_archive": str(archive), "matches_reference": True})
    print(f"Matched {result['updates']} updates, all epoch metrics, and final packed bits and optimizer arrays.",
          flush=True)


if __name__ == "__main__":
    main()
