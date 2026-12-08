"""Read-only replay of mixer edits deferred by the Step 10.5 top-one rule."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from math import fsum
from pathlib import Path
from statistics import median

from lrp.adaptation105 import mixer_pending
from lrp.bitvectors import batch_mask
from lrp.dense import DenseReceiver, dense_trace
from lrp.graded_credit import AGREEMENT_SCALE, PackedWeight, weight_difference
from lrp.objectives import classification_scores
from lrp.objectives105 import BETA, objective_losses
from lrp.program import forward, replace_tables
from lrp.training import train_batch

from .epoch_data import prepare_epochs
from .training_checkpoint import load_training_checkpoint

_RUN = "dense-ce-mixer-top-one-42"
_CHECKPOINTS = Path("experiments/results/step105-checkpoints")
_HISTORY_METRICS = ("eligible", "committed", "deferred", "pressure_sum", "positive_pressure_entries")


@dataclass(frozen=True, slots=True)
class FrozenCandidate:
    """Evidence and packed rows held fixed for an isolated one-bit replay."""

    update: int
    cell: DenseReceiver
    trace: tuple[int, ...]
    weights: PackedWeight
    mask: int
    opposing: int

    def exact_gain(self, signal, entry):
        altered = self.cell.with_table(self.cell.table ^ (1 << entry))
        new = dense_trace(altered, self.trace, self.mask).output
        gain = weight_difference(self.trace[signal], new, self.weights, self.mask)
        if gain != self.opposing:
            raise ValueError("re-executed frozen gain does not match entry evidence")
        return gain


def _stats(values):
    if not values:
        return None
    return {
        "min": min(values), "median": median(values), "mean": fsum(values) / len(values),
        "max": max(values), "sum": sum(values),
    }


def _ce(model, trace, labels):
    scores = classification_scores(model, trace, len(labels))
    return BETA * fsum(objective_losses(scores, labels, objective="cross_entropy"))


def _delta_summary(deltas, examples):
    return {
        "mean_per_example": fsum(deltas) / examples,
        "sum": fsum(deltas),
        "improved_updates": sum(value < -1e-10 for value in deltas),
        "equal_updates": sum(abs(value) <= 1e-10 for value in deltas),
        "worsened_updates": sum(value > 1e-10 for value in deltas),
    }


def probe(data_dir, checkpoint, comparison, max_updates):
    initial = load_training_checkpoint(checkpoint)
    config, dataset = initial.configuration, initial.dataset
    if config["name"] != _RUN or initial.completed_epochs != 1:
        raise ValueError("replay requires the archived seed-42 epoch-one mixer-only top-one run")
    data = prepare_epochs(
        data_dir, batch_size=dataset["nominal_batch_size"], split_seed=dataset["split_seed"],
        order_seed=dataset["order_seed"], epochs=2,
    )
    initial = load_training_checkpoint(checkpoint, configuration=config, dataset=data.metadata)
    model, state = initial.model, initial.state
    threshold = config["threshold"] * AGREEMENT_SCALE
    batches = data.train[1] if max_updates is None else data.train[1][:max_updates]
    first_deferral = {}
    pending = set()
    reconsidered, reconsidered_next, committed = set(), set(), set()
    counts = Counter()
    delays, deferral_gains, commit_gains, commit_penalized = [], [], [], []
    actual_delta, previously_deferred_delta = [], []
    history_metrics = []
    examples = 0
    for number, (inputs, labels) in enumerate(batches, 1):
        update = train_batch(
            model, state, inputs, labels, threshold=config["threshold"], objective=config["objective"],
            margin=initial.history[-1]["margin"], credit_merge=config["credit_merge"],
            instruction_update=config["instruction_update"], propagate_inputs=False,
        )
        program = state.program
        changed = {}
        batch_counts = Counter()
        full = batch_mask(len(labels))
        for signal, votes, pressures, new_pressures in zip(
            program.trainable_signals, update.evidence, state.pressures, update.state.pressures, strict=True,
        ):
            index = signal - program.n_inputs
            cell = program.cells[index]
            if not isinstance(cell, DenseReceiver):
                continue
            if not cell.train_mixer or cell.train_activation:
                raise ValueError("expected a mixer-only receiver")
            new = update.state.program.cells[index]
            flip = cell.mixer ^ new.mixer
            _, eligible = mixer_pending(cell, votes, pressures, threshold)
            batch_counts["eligible"] += len(eligible)
            batch_counts["committed"] += flip.bit_count()
            if flip.bit_count() > 1:
                raise ValueError("top-one changed more than one bit in a receiver")
            for entry, opposing, pressure in (
                (candidate.entry, candidate.opposing, candidate.pressure) for candidate in eligible
            ):
                bit = (cell.mixer >> entry) & 1
                key = (signal, entry, bit)
                frozen = FrozenCandidate(
                    number, cell, update.trace, update.fitting_weights[signal], full, opposing,
                )
                first = first_deferral.get(key)
                if first is not None:
                    reconsidered.add(key)
                    batch_counts["repeat_eligible"] += 1
                    if number == first.update + 1:
                        reconsidered_next.add(key)
                if flip & (1 << entry):
                    if new_pressures[entry] != 0:
                        raise ValueError("accepted mixer edit kept pressure")
                    if key in pending:
                        pending.remove(key)
                        changed[signal] = new.table
                        batch_counts["previously_deferred_commits"] += 1
                    if first is not None and key not in committed:
                        committed.add(key)
                        delays.append(number - first.update)
                        deferral_gains.append(first.exact_gain(signal, entry))
                        gain = frozen.exact_gain(signal, entry)
                        commit_gains.append(gain)
                        commit_penalized.append(gain - (threshold - pressure))
                else:
                    if new_pressures[entry] != threshold - 1:
                        raise ValueError("unselected eligible mixer edit lost capped pressure")
                    batch_counts["deferred"] += 1
                    first_deferral.setdefault(key, frozen)
                    pending.add(key)
        measured = update.adaptation_profile.summary()["mixer"]
        for metric in ("eligible", "committed", "deferred"):
            if measured[metric] != batch_counts[metric]:
                raise ValueError(f"replay batch {number} disagrees with optimizer {metric}")
        history_metrics.append(tuple(measured[metric] for metric in _HISTORY_METRICS))
        counts.update(batch_counts)
        before = _ce(model, update.trace, labels)
        current = forward(update.state.program, inputs, len(labels))
        actual_delta.append(_ce(model, current, labels) - before)
        changed_program = replace_tables(program, changed)
        changed_trace = forward(changed_program, inputs, len(labels)) if changed else update.trace
        previously_deferred_delta.append(_ce(model, changed_trace, labels) - before if changed else 0.0)
        examples += len(labels)
        state = update.state
        model = replace(model, program=state.program)
        if number % 27 == 0 or number == len(batches):
            print(f"Replayed {number}/{len(batches)} updates, saw {len(first_deferral)} deferred IDs", flush=True)

    outstanding_pressures, all_pressures = [], []
    for signal, pressures in zip(state.program.trainable_signals, state.pressures, strict=True):
        cell = state.program.cells[signal - state.program.n_inputs]
        if isinstance(cell, DenseReceiver):
            all_pressures.extend(pressures)
            outstanding_pressures.extend(
                pressure for entry, pressure in enumerate(pressures)
                if (signal, entry, (cell.mixer >> entry) & 1) in pending
            )
    if len(outstanding_pressures) != len(pending):
        raise ValueError("outstanding candidates do not match the current mixer directions")

    confirmed = 0
    if comparison.is_file():
        final = load_training_checkpoint(comparison, configuration=config)
        if final.completed_epochs >= 2:
            if (final.dataset["train_order_sha256"][:2] != data.metadata["train_order_sha256"]
                    or final.dataset["validation_order_sha256"] != data.metadata["validation_order_sha256"]):
                raise ValueError("comparison checkpoint has different completed data orders")
            recorded = final.history[1]["batches"][:len(batches)]
            for number, (row, metrics) in enumerate(zip(recorded, history_metrics, strict=True), 1):
                if any(row["adaptation"]["mixer"][metric] != value
                       for metric, value in zip(_HISTORY_METRICS, metrics, strict=True)):
                    raise ValueError(f"replay batch {number} disagrees with recorded optimizer history")
            confirmed = len(batches)

    return {
        "configuration": config,
        "initial_checkpoint": checkpoint.as_posix(),
        "initial_checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
        "epoch": 2, "updates": len(batches), "examples": examples,
        "order_seed": data.metadata["order_seeds"][1],
        "order_sha256": data.metadata["train_order_sha256"][1],
        "confirmed_epoch_history_updates": confirmed,
        "mixer_history_metrics": list(_HISTORY_METRICS),
        "mixer_history_sha256": sha256(json.dumps(history_metrics, separators=(",", ":")).encode()).hexdigest(),
        "encoded_threshold": threshold,
        "candidate_identity": ["receiver signal", "mixer entry index", "pre-edit bit"],
        "occurrences": dict(sorted(counts.items())),
        "unique_ids": {
            "deferred": len(first_deferral),
            "deferred_ignoring_direction": len({key[:2] for key in first_deferral}),
            "reconsidered_in_a_later_update": len(reconsidered),
            "reconsidered_immediately_after_first_deferral": len(reconsidered_next),
            "committed_in_a_later_update": len(committed),
            "never_committed_by_end": len(first_deferral) - len(committed),
            "zero_followup_first_deferred_in_final_update": sum(
                first.update == len(batches) for first in first_deferral.values()
            ),
        },
        "end_pressure": {
            "outstanding_deferred_since_most_recent_commit": len(pending),
            "outstanding_with_positive_pressure": sum(value > 0 for value in outstanding_pressures),
            "outstanding_capped": outstanding_pressures.count(threshold - 1),
            "outstanding_pressure_sum": sum(outstanding_pressures),
            "mixer_entries": len(all_pressures),
            "mixer_positive": sum(value > 0 for value in all_pressures),
            "mixer_capped": all_pressures.count(threshold - 1),
        },
        "eventual_commits": {
            "updates_from_first_deferral": _stats(delays),
            "q16_gain_at_first_deferral": _stats(deferral_gains),
            "q16_gain_at_first_later_commit": _stats(commit_gains),
            "q16_gain_less_remaining_inertia_at_first_later_commit": _stats(commit_penalized),
            "q16_gain_cleared_exactly_at_first_later_commit": commit_penalized.count(0),
        },
        "actual_cross_entropy_after_minus_before": {
            "all_accepted_parameters": _delta_summary(actual_delta, examples),
            "only_previously_deferred_mixer_commits": _delta_summary(previously_deferred_delta, examples),
        },
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/mnist"))
    parser.add_argument("--checkpoint", type=Path, default=_CHECKPOINTS / "epoch1" / f"{_RUN}.json.gz")
    parser.add_argument("--compare-with", type=Path, default=_CHECKPOINTS / "epoch5" / f"{_RUN}.json.gz")
    parser.add_argument("--updates", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.updates is not None and args.updates <= 0:
        parser.error("--updates must be positive")
    result = probe(args.data, args.checkpoint, args.compare_with, args.updates)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
