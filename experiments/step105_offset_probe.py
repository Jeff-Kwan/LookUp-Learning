"""Decompose the first large ordinary unary proposal on a fixed training prefix."""

import argparse
from pathlib import Path

from lrp.diagnostics105 import mixer_probe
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
    data = prepare_epochs(
        args.data_dir, batch_size=512, split_seed=42, order_seed=4201,
        epochs=1, train_limit=10240, validation_limit=1,
    )
    result = {"training_prefix_examples": 10240, "receiver_edit_trigger": 10, "runs": {}}
    for name in ("dense-hinge-full", "dense-ce-full"):
        condition = catalog()[name]
        model = build_condition(condition)
        state = initialize_state(model.program, model.program.trainable_signals)
        result["runs"][name] = None
        for number, (inputs, labels) in enumerate(data.train[0], 1):
            update = train_batch(
                model, state, inputs, labels, threshold=32, objective=condition.objective,
                margin=32, credit_merge=condition.credit_merge, propagate_inputs=False,
            )
            if any(mixer.committed > 10 for mixer, _ in update.adaptation_profile.receivers.values()):
                result["runs"][name] = {
                    "update": number, "rows": len(labels),
                    **mixer_probe(state, update, len(labels), max_receivers=1)[0],
                }
                break
            state = update.state
    write_report(args.output, result)


if __name__ == "__main__":
    main()
