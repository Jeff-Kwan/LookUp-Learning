"""Measure the captured coupling executable through the collapse window."""

import argparse
import gzip
import json
from pathlib import Path

from lcl.learner import prepare_batch

from .epoch_data import prepare_epochs
from .io import add_data_arguments, write_report
from .step122_checkpoint import load_checkpoint
from .step122_diagnostics import evaluate
from .step122_learning import _prepared_window
from .step123_diagnostics import _adaptation_fingerprint
from .step124_composition import probe_composition
from .step124_learning import Condition, trainer_for


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with gzip.open(args.manifest, "rt", encoding="utf-8") as stream:
        snapshots = json.load(stream)["snapshots"]
    data = prepare_epochs(args.data_dir, batch_size=512, split_seed=42, order_seed=4201,
                          epochs=1, download=args.download)
    training = tuple(map(prepare_batch, data.train[0]))
    validation = tuple(map(prepare_batch, data.validation))
    fixed = _prepared_window(data.train[0], 0, 512)
    rows = []
    for item in snapshots:
        stored = load_checkpoint(item["checkpoint"])
        case = Condition(**stored.configuration)
        trainer = trainer_for(case, stored.model, state=stored.state, adaptation=stored.adaptation)
        before = _adaptation_fingerprint(trainer)
        rows.append({**item, "training": evaluate(trainer, training),
                     "validation": evaluate(trainer, validation), "source_probe": probe_composition(trainer, fixed)})
        if before != _adaptation_fingerprint(trainer) or trainer.snapshot() != (stored.model, stored.state):
            raise AssertionError("The collapse chronology mutated a captured checkpoint.")
    write_report(args.output, {"manifest": str(args.manifest), "snapshots": rows})


if __name__ == "__main__":
    main()
