"""Fingerprint accepted and eligible entries at every update of the exact reference."""

import argparse
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

import numpy as np

from lcl.learner import prepare_batch

from experiments.epoch_data import prepare_epochs
from experiments.io import add_data_arguments, write_report
from experiments.step122_learning import _prepared_window, build_for, catalog, trainer_for


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = prepare_epochs(args.data_dir, batch_size=128, split_seed=42, order_seed=4201, epochs=5,
                          download=args.download)
    case = replace(catalog()["stat-deterministic"], name="stat-deterministic-42")
    initial, _ = build_for(case, _prepared_window(data.train[0], 0, 512))
    trainer = trainer_for(case, initial)
    decisions = []
    for epoch in data.train:
        for packed in epoch:
            update = trainer.step(prepare_batch(packed))
            digest = sha256()
            for name, fit in sorted(update.entries.items()):
                digest.update(name.encode())
                for mask in (fit.eligible, fit.accepted):
                    digest.update(np.packbits(mask, axis=None, bitorder="little").tobytes())
            decisions.append(digest.hexdigest())
    write_report(args.output, {"dataset": data.metadata, "configuration": asdict(case),
                               "decision_sha256_by_update": decisions})


if __name__ == "__main__":
    main()
