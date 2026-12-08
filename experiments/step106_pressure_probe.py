"""Reconcile the same frozen pressure and wishes under all four policies."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from lrp.learning106 import prepare_batch

from .epoch_data import prepare_epochs
from .mnist import write_report
from .step106_equivalence import trainer_for
from .step106_learning import catalog
from .step106_metrics import loss_vector
from .training_checkpoint import load_training_checkpoint


_CASES = {
    "early": (Path("experiments/results/step105-checkpoints/epoch1/dense-ce-mixer-top-one-42.json.gz"), 16),
    "late": (Path("experiments/results/step106-checkpoints/epoch5/float64-mixer-greedy-42.json.gz"), 1),
}


def examine(stored, scale, batch):
    configuration = catalog()["float64-mixer-greedy"]
    old = replace(stored.state, pressures=tuple(tuple(x / scale for x in row) for row in stored.state.pressures))
    inputs, labels = batch
    trials = {}
    baseline_edits = None
    for policy in ("original", "residual", "invalidation", "decay"):
        mode = trainer_for(configuration, stored.model, state=old, fixed=False, pressure_policy=policy)
        update = mode.step(batch, audit=True)
        outcome = update.dense_results[0]
        if policy == "original":
            baseline_edits = outcome.mixer_edits
        elif policy != "decay" and not np.array_equal(baseline_edits, outcome.mixer_edits):
            raise RuntimeError("post-proposal reconciliation changed the proposal on a matched state")
        after = mode.forward(inputs)
        delta = loss_vector(after.head.scores, labels) - loss_vector(update.forward.head.scores, labels)
        trials[policy] = {
            "mixer_metrics": outcome.metrics["mixer"],
            "other_optimizer_metrics": {k:v for k,v in outcome.metrics.items() if k not in ("mixer", "activation")},
            "head_metrics": update.head_result.metrics,
            "mixer_edit_hamming_from_original": int(np.count_nonzero(outcome.mixer_edits ^ baseline_edits)),
            "ordinary_ce_change_per_example": delta.mean().item(),
        }
    return trials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    parser.add_argument("--early", type=Path, default=_CASES["early"][0])
    parser.add_argument("--late", type=Path, default=_CASES["late"][0])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = prepare_epochs(args.data_dir, epochs=1, batch_size=512, split_seed=42, order_seed=4201,
                          train_limit=512, validation_limit=1)
    batch = prepare_batch(data.train[0][0])
    rows = {}
    for name, (_, scale) in _CASES.items():
        source = getattr(args, name)
        stored = load_training_checkpoint(source)
        rows[name] = {"checkpoint": str(source), "policies": examine(stored, scale, batch)}
    write_report(args.output, {"dataset": data.metadata, "cases": rows})


if __name__ == "__main__":
    main()
