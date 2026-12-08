"""Compare frozen executions, local interventions, and latent initialization evidence."""

import argparse
from pathlib import Path

import numpy as np

from lcl.kernels import trace_bank

from .epoch_data import prepare_epochs
from .io import add_data_arguments, write_report
from .step122_learning import _prepared_window, trainer_for
from .step123_learning import build_for, catalog


def _compare(left, right):
    if left.shape != right.shape:
        raise AssertionError("shapes differ")
    changed = left != right
    return {"entries": left.size, "different": int(changed.sum()),
            "mean_absolute_difference": float(np.abs(left - right).mean())}


def _physical(moment, power):
    field = moment.signed if power == 1 else moment.squared
    return np.ldexp(field.astype(np.float64), power * moment.exponent)


def study(batch):
    options = catalog()
    names = ("two-identity", "latent-random", "latent-parity", "four-identity", "four-additive",
             "four-accumulating", "four-xor", "four-count-additive")
    trainers = {name: trainer_for(options[name], build_for(options[name], batch)[0]) for name in names}
    frozen = {name: trainer.forward(batch[0]) for name, trainer in trainers.items()}
    reference = frozen["two-identity"]
    rows = {}
    for name, trace in frozen.items():
        if not (np.array_equal(reference.head.votes, trace.head.votes)
                and np.array_equal(reference.head.scores, trace.head.scores)
                and all(np.array_equal(reference.banks[0].outputs, bank.outputs) for bank in trace.banks)):
            raise AssertionError(f"initial identity execution differs for {name}")
        trainer = trainers[name]
        if len(trace.banks) == 2:
            baseline = trainers["two-identity"]
            mixer = trainer.banks[1].mixer
            if not np.array_equal(mixer, baseline.banks[1].mixer):
                raise AssertionError("latent banks must share the same mixer")
            inputs = trace.banks[0].outputs[:8].copy()
            for feature in range(inputs.shape[1]):
                for value in (False, True):
                    forced = inputs.copy()
                    forced[:, feature] = value
                    if not np.array_equal(trace_bank(forced, mixer, trainer.banks[1].activation).outputs, forced):
                        raise AssertionError("forcing a latent identity source must preserve identity")
            row = {"source_interventions_checked": inputs.shape[0] * inputs.shape[1] * 2,
                   "receiving_background_cells_different": int(np.count_nonzero(
                       trainer.banks[1].activation != baseline.banks[1].activation)),
                   "occupied_addresses_per_receiver": np.count_nonzero(
                       np.any(trace.banks[1].counts[..., None] == np.arange(trainer.banks[1].activation.shape[1]),
                              axis=0), axis=1).tolist()}
        else:
            row = {}
        rows[name] = row
    updates = {name: trainers[name].step(batch) for name in names[:3]}
    baseline = updates["two-identity"]
    for name, update in updates.items():
        families = {}
        evidence = dict(zip(("bank0.mixer", "bank0.receiving", "bank1.mixer", "bank1.receiving", "head"),
                            (*update.evidence[0], *update.evidence[1], update.evidence[2]), strict=True))
        reference_evidence = (*baseline.evidence[0], *baseline.evidence[1], baseline.evidence[2])
        for (family, now), old in zip(evidence.items(), reference_evidence, strict=True):
            families[family] = {"M": _compare(_physical(old, 1), _physical(now, 1)),
                                "Q": _compare(_physical(old, 2), _physical(now, 2)),
                                "eligible": int(update.entries[family].eligible.sum())}
        rows[name]["initial_moments"] = families
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = prepare_epochs(args.data_dir, batch_size=128, split_seed=42, order_seed=4201, epochs=1,
                          train_limit=512, validation_limit=1, download=args.download)
    write_report(args.output, {"dataset": data.metadata, "first_batch": 128,
                               "conditions": study(_prepared_window(data.train[0], 0, 128))})


if __name__ == "__main__":
    main()
