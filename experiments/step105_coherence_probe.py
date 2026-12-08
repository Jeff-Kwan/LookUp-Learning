"""Replay the first matched joint mixer and activation update with four fit rules."""

import argparse
from pathlib import Path

from lrp.dense_diagnostics import dense_update_probe
from lrp.optimization import initialize_state
from lrp.training import train_batch

from .epoch_data import prepare_epochs
from .mnist import write_report
from .step105_learning import build_condition, catalog


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    variant_names = ("independent", "conditional", "top-one", "top-one-conditional")
    condition = catalog()["dense-ce-full"]
    update_index = 38
    data = prepare_epochs(
        args.data_dir, batch_size=512, split_seed=42, order_seed=4201,
        epochs=1, train_limit=update_index * 512, validation_limit=1,
    )
    model = build_condition(condition)
    state = initialize_state(model.program, model.program.trainable_signals)
    arguments = {
        "threshold": condition.threshold, "objective": condition.objective, "margin": 32,
        "credit_merge": condition.credit_merge, "propagate_inputs": False,
    }
    batches = data.train[0]
    for inputs, labels in batches[:-2]:
        update = train_batch(model, state, inputs, labels, **arguments)
        if update.adaptation_profile.mixer.committed:
            raise ValueError("the shared prefix includes an executable mixer update")
        state = update.state
    result = {
        "split_seed": 42, "order_seed": 4201, "circuit_seed": 42, "threshold": 32,
        "training_prefix_order_sha256": data.metadata["train_order_sha256"][0],
        "shared_updates": update_index - 2, "inspected_update": update_index, "runs": {},
    }
    old_inputs, old_labels = batches[-2]
    inputs, labels = batches[-1]
    for variant in variant_names:
        prior = train_batch(model, state, old_inputs, old_labels, instruction_update=variant, **arguments).state
        update = train_batch(model, prior, inputs, labels, instruction_update=variant, **arguments)
        replay = dense_update_probe(
            model, prior, update.state, inputs, labels, weights=update.fitting_weights,
            preferences=update.preferences, credit_merge=condition.credit_merge,
            threshold=condition.threshold, sample_limit=4, objective=condition.objective, compare_metrics=True,
        )
        result["runs"][variant] = {"adaptation": update.adaptation_profile.summary(), "replay": replay}
    write_report(args.output, result)


if __name__ == "__main__":
    main()
