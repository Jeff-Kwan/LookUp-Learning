"""Summarize exact collective replays and assay current evidence against frozen history."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

import numpy as np

from lcl.adaptation import ScaledMoments, deterministic_eligibility, mixer_moments, output_moments, receiving_moments
from lcl.behavior import cross_entropy
from lcl.learner import prepare_batch

from .epoch_data import prepare_epochs
from .io import add_data_arguments, write_report
from .step122_checkpoint import load_checkpoint
from .step122_diagnostics import _apply, _edit, _sample_masks
from .step122_learning import trainer_for
from .step123_diagnostics import _adaptation_fingerprint
from .step123_learning import Condition


_TOLERANCE = 1e-7


def _summarize(values):
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return {"observations": 0}
    return {
        "observations": len(values), "mean": float(values.mean()), "median": float(np.median(values)),
        "min": float(values.min()), "max": float(values.max()),
        "positive": int(np.count_nonzero(values > _TOLERANCE)),
        "negative": int(np.count_nonzero(values < -_TOLERANCE)),
        "near_zero": int(np.count_nonzero(np.abs(values) <= _TOLERANCE)),
    }


def _functional(observations, objective):
    probes = [row["functional"] for row in observations if "functional" in row]
    by_split = {}
    for split in ("update_batch", "holdout_batch"):
        all_rows = [probe[split] for probe in probes]
        sampled = [(probe[split], probe[split]["interaction"]) for probe in probes
                   if probe["sampled_isolated_kind"] == "committed" and probe[split]["interaction"] is not None]
        isolated = [interaction["sampled_isolated_gain_sum"][objective] for _, interaction in sampled]
        joint = [interaction["sampled_joint_gain"][objective] for _, interaction in sampled]
        for a, b, (_, interaction) in zip(isolated, joint, sampled, strict=True):
            if abs(b - a - interaction["sampled_interaction"][objective]) > _TOLERANCE:
                raise ValueError("The archived same-mask replay is internally inconsistent.")
        by_split[split] = {
            "all_accepted_changes_gain": _summarize([row["actual_gain"][objective] for row in all_rows]),
            "all_eligible_changes_gain": _summarize([row["all_eligible_gain"][objective] for row in all_rows]),
            "prediction_change_fraction": _summarize([row["actual_movement"]["prediction_change_fraction"]
                                                       for row in all_rows]),
            "sampled_isolated_gain_sum": _summarize(isolated),
            "sampled_joint_gain": _summarize(joint),
            "same_mask_interaction": _summarize([b - a for a, b in zip(isolated, joint, strict=True)]),
            "sampled_positive_isolated_sum_reversed": sum(a > _TOLERANCE and b < -_TOLERANCE
                                                         for a, b in zip(isolated, joint, strict=True)),
            "all_accepted_harm_after_positive_sampled_isolated_sum": sum(
                gain > _TOLERANCE and row["actual_gain"][objective] < -_TOLERANCE
                for gain, (row, _) in zip(isolated, sampled, strict=True)
            ),
        }
    transfers = [(probe["update_batch"]["actual_gain"][objective], probe["holdout_batch"]["actual_gain"][objective])
                 for probe in probes]
    return {
        **by_split, "updates_with_probe": len(probes),
        "all_accepted_fitting_gain_positive_holdout_gain_negative": sum(
            fit > _TOLERANCE and holdout < -_TOLERANCE for fit, holdout in transfers
        ),
        "actual_commitment_count": _summarize([sum(family["committed"] for family in probe["families"].values())
                                               for probe in probes]),
    }


def summarize_archive(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        archive = json.load(stream)
    runs = {}
    for run in archive["runs"]:
        condition = run["configuration"]
        history = run["history"]
        objective = condition["objective"]
        runs[condition["name"]] = {
            "configuration": condition,
            "final_validation_accuracy": history[-1]["validation"]["accuracy"],
            "all_epochs": _functional([row for epoch in history for row in epoch["batches"]], objective),
            "by_epoch": {row["epoch"]: _functional(row["batches"], objective) for row in history},
        }
    return runs


def _frozen_families(trainer, batch):
    inputs, labels = batch
    frozen = trainer.forward(inputs)
    direct = trainer.head.direct(frozen.head, labels, trainer.objective)
    terminal = trainer.head.backward(frozen.head, direct)
    wishes = trainer.backward_credit(frozen, terminal)
    for index, (bits, trace, fitted) in enumerate(zip(trainer.banks, frozen.banks, wishes, strict=True)):
        if bits.mixer_pressure is not None:
            yield f"bank{index}.mixer", bits.mixer, mixer_moments(trace, fitted)
        if bits.activation_pressure is not None:
            receiving_direction = getattr(trace, "receiving_direction", None)
            receiving = fitted if receiving_direction is None else fitted * receiving_direction
            entries, moments = trainer._receiving_family(trace, receiving, bits.activation, receiving_moments)
            yield f"bank{index}.receiving", entries, moments
    yield "head", trainer.head_bits, output_moments(frozen.head, direct)


def _probe_edits(trainer, fit, holdout, groups, limit):
    baseline = (tuple(trainer.banks), trainer.head_bits)
    tests = {"update_batch": fit, "holdout_batch": holdout}
    initial_loss = {name: cross_entropy(_apply(trainer, x, baseline).head.scores, y, trainer.objective)
                    for name, (x, y) in tests.items()}
    for group, masks in groups.items():
        for family, mask in _sample_masks(masks, limit):
            edited = _edit(baseline, {family: mask})
            yield group, family, int(np.flatnonzero(mask)[0]), {name: float((initial_loss[name] - cross_entropy(
                _apply(trainer, x, edited).head.scores, y, trainer.objective)).mean())
                for name, (x, y) in tests.items()}


def assay_history(trainer, batches, holdout, *, limit=6):
    """Compare fresh and retained magnitude histories on identical frozen evidence."""
    before = trainer.snapshot(), _adaptation_fingerprint(trainer)
    archived = trainer.adaptation.states
    fresh, retained = {}, dict(archived)
    tallies = defaultdict(Counter)
    sampled = defaultdict(lambda: defaultdict(list))
    holdout_by_entry = defaultdict(dict)
    threshold = trainer.adaptation.threshold
    for batch in batches:
        groups = {"blocked_by_initial_negative_history": {}, "enabled_by_history": {}}
        for key, bits, batch_moments in _frozen_families(trainer, batch):
            opposing = np.where(bits, -batch_moments.signed, batch_moments.signed)
            current = ScaledMoments(opposing, batch_moments.squared, batch_moments.exponent)
            fresh[key] = fresh[key].merged(current) if key in fresh else current
            retained[key] = retained[key].merged(current)
            gate = opposing > 0
            now = deterministic_eligibility(current, threshold, gate)
            clean = deterministic_eligibility(fresh[key], threshold, gate)
            history = deterministic_eligibility(retained[key], threshold, gate)
            blocked = clean & ~history
            negative = blocked & (archived[key].signed < 0)
            enabled = history & ~clean
            groups["blocked_by_initial_negative_history"][key] = negative
            groups["enabled_by_history"][key] = enabled
            tallies[key].update({
                "entries": bits.size, "positive_current_gate": int(np.count_nonzero(gate)),
                "eligible_current_batch_only": int(np.count_nonzero(now)),
                "fresh_stream_eligible": int(np.count_nonzero(clean)),
                "archived_history_eligible": int(np.count_nonzero(history)),
                "fresh_persistence_eligible_over_current_only": int(np.count_nonzero(clean & ~now)),
                "archived_history_blocked_fresh_eligible": int(np.count_nonzero(blocked)),
                "blocked_with_initial_negative_history": int(np.count_nonzero(negative)),
                "blocked_with_still_negative_history": int(np.count_nonzero(negative & (retained[key].signed < 0))),
                "enabled_only_with_archived_history": int(np.count_nonzero(enabled)),
            })
        # Probe separate examples as well as the update examples. Score one
        # actual entry at a time so concurrent interference cannot mask it.
        for group, family, index, gains in _probe_edits(trainer, batch, holdout, groups, limit):
            holdout_by_entry[group][(family, index)] = gains["holdout_batch"]
            for split, gain in gains.items():
                for label in (family, "all_families"):
                    sampled[group][(label, split)].append(gain)
    if (trainer.snapshot(), _adaptation_fingerprint(trainer)) != before:
        raise AssertionError("Historical opposition assay modified the frozen checkpoint.")
    return {
        "entry_batches_by_family": tallies,
        "isolated_gain": {category: {f"{family}/{split}": _summarize(values)
                                     for (family, split), values in assays.items()}
                          for category, assays in sampled.items()},
        "holdout_gain_deduplicated_by_entry": {category: _summarize(list(gains.values()))
                                                for category, gains in holdout_by_entry.items()},
        "checkpoint_unchanged": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, action="append", default=[])
    parser.add_argument("--checkpoint", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--history-batches", type=int, default=8)
    add_data_arguments(parser)
    args = parser.parse_args()
    if not (args.archive or args.checkpoint) or not 1 <= args.history_batches <= 16:
        parser.error("Choose an archive or checkpoint and between 1 and 16 frozen history batches.")
    history = {}
    if args.checkpoint:
        batch_size, first_fit, first_holdout, holdout_batches = 128, 32, 48, 4
        data = prepare_epochs(args.data_dir, batch_size=batch_size, split_seed=42, order_seed=4201, epochs=1,
                              train_limit=(first_holdout + holdout_batches) * batch_size, validation_limit=1,
                              download=args.download)
        stream = data.train[0]
        fit = tuple(prepare_batch(batch) for batch in stream[first_fit:first_fit + args.history_batches])
        prepared = tuple(prepare_batch(batch) for batch in stream[first_holdout:first_holdout + holdout_batches])
        holdout = tuple(np.concatenate(values) for values in zip(*prepared, strict=True))
        for path in args.checkpoint:
            saved = load_checkpoint(path)
            condition = Condition(**saved.configuration)
            if condition.policy != "statistical" or not saved.adaptation["families"]:
                parser.error(f"Checkpoint {path} needs nonempty magnitude history.")
            trainer = trainer_for(condition, saved.model, state=saved.state, adaptation=saved.adaptation)
            history[str(path)] = {
                "configuration": saved.configuration, "epochs": len(saved.history), "order_seed": 4201,
                "fit_offset": first_fit * batch_size, "fit_batches": len(fit), "examples_per_batch": batch_size,
                "holdout_offset": first_holdout * batch_size, "holdout_examples": len(holdout[1]),
                "max_isolated_per_category_and_batch": 6,
                **assay_history(trainer, fit, holdout),
            }
    write_report(args.output, {
        "gain_tolerance": _TOLERANCE,
        "archives": {str(path): summarize_archive(path) for path in args.archive},
        "frozen_history": history,
    })


if __name__ == "__main__":
    main()
