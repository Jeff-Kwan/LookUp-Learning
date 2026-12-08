"""Read-only graph assays and restoration for the Step 12.3 panels."""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from lcl.learner import ArrayTrainer, prepare_batch

from .epoch_data import prepare_epochs
from .io import add_data_arguments, write_report
from .step122_checkpoint import load_checkpoint
from .step122_diagnostics import _by_correctness, evaluate, evaluate_scores, representation
from .step122_learning import _prepared_window, trainer_for


def probe_graph(trainer, batch):
    inputs, labels = batch
    frozen = trainer.forward(inputs)
    scores = frozen.head.scores
    correct = scores.argmax(axis=1) == labels
    votes = frozen.head.votes.reshape(len(inputs), scores.shape[1], -1)
    by_objective = {}
    for objective in ("count", "raw"):
        direct = trainer.head.direct(frozen.head, labels, objective=objective)
        terminal = trainer.head.backward(frozen.head, direct)
        contribution = np.where(votes, direct.one[..., None], direct.zero[..., None])
        backward = trainer.backward_credit(frozen, terminal)
        by_objective[objective] = {
            "terminal_features": _by_correctness(terminal, correct),
            "all_contributions": _by_correctness(contribution, correct),
            "banks": [_by_correctness(credit, correct) for credit in backward],
        }
    return {"score_metrics": evaluate_scores(scores, labels), "credit": by_objective}


def closest_threshold(counts, activation):
    """Fit binary agreement on occupied addresses without classifier labels."""
    width, addresses = activation.shape
    encoded = counts.astype(np.intp) + addresses * np.arange(width, dtype=np.intp)
    visits = np.bincount(encoded.ravel(), minlength=width * addresses).reshape(width, addresses)
    positive = visits * activation
    negative = visits - positive
    prefix = lambda values: np.pad(values.cumsum(axis=1), ((0, 0), (1, 0)))
    p, n = prefix(positive), prefix(negative)
    up = p + n[:, -1:] - n
    down = n + p[:, -1:] - p
    increasing = up.min(axis=1) <= down.min(axis=1)
    split = np.where(increasing, up.argmin(axis=1), down.argmin(axis=1))
    table = (np.arange(addresses) >= split[:, None]) == increasing[:, None]
    return table, {
        "changed_visited_entries": int(np.count_nonzero((visits > 0) & (table != activation))),
        "probe_disagreement": float(np.sum(visits * (table != activation)) / counts.size),
        "decreasing_receivers": int(np.count_nonzero(~increasing)),
        "changed_receivers": int(np.count_nonzero(((visits > 0) & (table != activation)).any(axis=1))),
    }


def _paired(trainer, base, validation, independent, *, replacement=None, disabled=()):
    results = {}
    for name, batches in (("validation", validation), ("separate_training", independent)):
        if disabled:
            scores = [trainer.forward(inputs, disabled_shortcuts=disabled).head.scores for inputs, _ in batches]
            now = evaluate_scores(np.concatenate(scores), np.concatenate([labels for _, labels in batches]))
        else:
            now = evaluate(trainer, batches, banks=replacement)
        results[name] = {
            "scores": now,
            "accuracy_drop": base[name]["accuracy"] - now["accuracy"],
            "count_ce_increase": now["count_ce"] - base[name]["count_ce"],
            "raw_ce_increase": now["raw_ce"] - base[name]["raw_ce"],
        }
    return results


def _adaptation_fingerprint(trainer):
    digest = sha256()

    def update(value):
        if isinstance(value, np.ndarray):
            digest.update(json.dumps((value.dtype.str, value.shape)).encode())
            digest.update(value.tobytes())
        elif isinstance(value, dict):
            for key, item in sorted(value.items()):
                digest.update(json.dumps(key).encode())
                update(item)
        else:
            digest.update(json.dumps(value, sort_keys=True).encode())

    if trainer.adaptation is not None:
        update(trainer.adaptation.to_payload(arrays=True))
    return digest.hexdigest()


def restorations(trainer, initial_model, fitting, independent, validation):
    """Restore banks or mixer/receiving families and replace tables by fitted steps."""
    initial = ArrayTrainer(initial_model)
    base = {"validation": evaluate(trainer, validation), "separate_training": evaluate(trainer, independent)}
    frozen = trainer.forward(fitting[0])
    before = trainer.snapshot(), _adaptation_fingerprint(trainer)
    effects, fitted_tables, shortcuts = [], [], []
    for i, (trained, prior, trace) in enumerate(zip(trainer.banks, initial.banks, frozen.banks, strict=True)):
        table, metrics = closest_threshold(trace.counts, trained.activation)
        state = list(trainer.banks)
        state[i] = replace(trained, activation=table)
        fitted_tables.append({
            "bank": i + 1, "fit": metrics,
            "effect": _paired(trainer, base, validation, independent, replacement=state),
        })
        variants = {"whole": prior, "mixer": replace(trained, mixer=prior.mixer),
                    "receiving": replace(trained, activation=prior.activation)}
        row = {"bank": i + 1}
        for name, bank in variants.items():
            state[i] = bank
            row[name] = _paired(trainer, base, validation, independent, replacement=state)
        effects.append(row)
        if i and trainer.model.connectivity in ("xor", "count_additive", "coupling"):
            shortcuts.append({"bank": i + 1,
                              "effect": _paired(trainer, base, validation, independent, disabled=(i,))})
    if (trainer.snapshot(), _adaptation_fingerprint(trainer)) != before:
        raise AssertionError("restoration diagnostics changed the fitted executable or optimizer state")
    return {
        "fitted": base, "restored_banks": effects, "closest_thresholds": fitted_tables, "fixed_shortcuts": shortcuts,
        "structure": representation(trainer, independent[0], reference_banks=initial.banks),
    }


def main():
    from .step123_learning import Condition, build_for

    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--checkpoint", action="append", type=Path, required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    data = prepare_epochs(args.data_dir, batch_size=128, split_seed=42, order_seed=4201,
                          epochs=1, train_limit=2560, download=args.download)
    initial_batch = _prepared_window(data.train[0], 0, 512)
    fitting = _prepared_window(data.train[0], 0, 2048)
    separate = _prepared_window(data.train[0], 2048, 2560)
    validation = tuple(map(prepare_batch, data.validation))
    output = []
    for path in args.checkpoint:
        checkpoint = load_checkpoint(path)
        config = Condition(**checkpoint.configuration)
        initial, _ = build_for(config, initial_batch)
        fitted = trainer_for(config, checkpoint.model, state=checkpoint.state, adaptation=checkpoint.adaptation)
        output.append({
            "checkpoint": str(path), "configuration": checkpoint.configuration, "epochs": len(checkpoint.history),
            **restorations(fitted, initial, fitting, (separate,), validation),
        })
    write_report(args.output, {"dataset": data.metadata, "runs": output})


if __name__ == "__main__":
    main()
