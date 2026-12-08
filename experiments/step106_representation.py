"""Restore learned Boolean parameters inside frozen Step 10.6 executables."""

import argparse
from pathlib import Path

from lrp.architecture import load_model
from lrp.learning106 import ArrayTrainer, prepare_batch

from .epoch_data import prepare_epochs
from .mnist import write_report
from .step105_representation_probe import _variants
from .step106_learning import catalog
from .step106_metrics import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    parser.add_argument("--models", type=Path, default=Path("experiments/results/step106-models/epoch5"))
    parser.add_argument("--condition", choices=catalog(), action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from .step105_learning import build_condition

    data = prepare_epochs(args.data_dir, batch_size=512, split_seed=42, order_seed=4201, epochs=1, train_limit=512)
    validation = tuple(map(prepare_batch, data.validation))
    rows = []
    for name in args.condition:
        initial = build_condition(catalog()[name])
        trained = load_model(args.models / f"{name}-42.json")
        counts, active_entries, variants = _variants(initial, trained)
        rows.append({"condition": name, "changed_connections": counts, "changed_activation_entries": active_entries,
                     "evaluations": {label: evaluate(ArrayTrainer(model), validation)
                                     for label, model in {"trained": trained, **variants}.items()}})
    write_report(args.output, {"dataset": data.metadata, "runs": rows})


if __name__ == "__main__":
    main()
