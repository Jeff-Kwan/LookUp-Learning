"""Replay selected updates of the ordinary and centered fixed-threshold controls."""

import argparse
from pathlib import Path

from lrp.diagnostics105 import mixer_probe, score_update
from lrp.optimization import initialize_state
from lrp.program import forward
from lrp.training import train_batch

from .epoch_data import prepare_epochs
from .mnist import write_report
from .step105_learning import build_condition, catalog


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checkpoints = (4, 5, 54)
    data = prepare_epochs(
        args.data_dir, batch_size=512, split_seed=42, order_seed=4201,
        epochs=1, train_limit=checkpoints[-1] * 512, validation_limit=1,
    )
    names = ("dense-hinge-mixer", "dense-hinge-mixer-centered")
    conditions = [catalog()[name] for name in names]
    models = [build_condition(condition) for condition in conditions]
    inputs, labels = data.train[0][0]
    traces = [forward(model.program, inputs, len(labels)) for model in models]
    if traces[0] != traces[1]:
        raise ValueError("the matched initial Boolean traces diverged")
    result = {
        "split_seed": 42, "order_seed": 4201, "circuit_seed": 42, "threshold": 32,
        "training_prefix_order_sha256": data.metadata["train_order_sha256"][0],
        "equal_initial_trace_examples": len(labels), "runs": {},
    }
    for condition, model in zip(conditions, models, strict=True):
        state = initialize_state(model.program, model.program.trainable_signals)
        updates = []
        first_active = None
        for number, (inputs, labels) in enumerate(data.train[0], 1):
            update = train_batch(
                model, state, inputs, labels, threshold=condition.threshold, objective=condition.objective,
                margin=32, credit_merge=condition.credit_merge, propagate_inputs=False,
            )
            flips = update.adaptation_profile.mixer.committed
            if first_active is None and flips:
                first_active = number
            if number in checkpoints or number == first_active:
                score = score_update(model, update, inputs, labels, objective=condition.objective)
                updates.append({
                    "update": number, "mixer_edits": flips,
                    "mixer_evidence_entries": update.adaptation_profile.mixer.nonzero_evidence,
                    "mean_hinge_delta": score["delta"] / len(labels),
                    "changed_hidden_signal_fraction": score["changed_signal_fractions"]["dense_1"],
                    "receiver": mixer_probe(state, update, len(labels), threshold=condition.threshold, max_receivers=1)[0],
                })
            state = update.state
        result["runs"][condition.name] = {"first_mixer_update": first_active, "observations": updates}
    write_report(args.output, result)


if __name__ == "__main__":
    main()
