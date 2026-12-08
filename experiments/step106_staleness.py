"""Matched frozen proposals and a short prospective replay of deferred mixer edits."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import process_time

import numpy as np

from lrp.adaptation105 import propose_dense_update
from lrp.bitvectors import batch_mask
from lrp.credit105 import propagate_graded
from lrp.dense import dense_trace
from lrp.dense_diagnostics import dense_update_probe
from lrp.graded_credit import AGREEMENT_SCALE, weight_at, weight_difference, weighted_entry_evidence
from lrp.kernels106 import dense_bank, trace_bank, unpack_columns, unpack_words
from lrp.objectives import classification_scores
from lrp.objectives105 import common_scores, direct_supervision
from lrp.optimization import initialize_state
from lrp.optimizer106 import fit_dense
from lrp.program import forward, replace_parameters
from lrp.training import train_batch

from .epoch_data import prepare_epochs
from .step105_learning import build_condition, catalog
from .training_checkpoint import load_training_checkpoint

_BASE = Path("experiments/results/step105-checkpoints")
_MIXER = "dense-ce-mixer-top-one-42"
_FULL = "dense-ce-full-top-one-conditional-42"
_SCALE, _THRESHOLD = AGREEMENT_SCALE, 32 * AGREEMENT_SCALE


def _train_reference(model, state, inputs, labels, instruction_update):
    return train_batch(
        model, state, inputs, labels, threshold=32, objective="cross_entropy", margin=32,
        credit_merge="full-normalized", instruction_update=instruction_update, propagate_inputs=False,
    )


def _frozen_fit(state, inputs, labels, reference, allocation, conditional):
    program = state.program
    width = len(program.cells) - len(program.outputs)
    cells = program.cells[:width]
    bank = dense_bank(cells, unpack_columns(inputs, len(labels)))
    mix = np.stack((bank.u0, bank.u1), axis=2)
    weights = reference.fitting_weights[program.n_inputs:program.n_inputs + width]
    fitting = np.array([[weight_at(weight, row) for weight in weights] for row in range(len(labels))])
    votes = np.asarray(reference.evidence[:width])
    pressure = np.asarray(state.pressures[:width])
    mixer_bits = 2 * len(bank.sources)
    fit = fit_dense(
        bank.inputs, bank.counts, mix, bank.tables, fitting, votes[:, :mixer_bits].reshape(mix.shape),
        votes[:, mixer_bits:] if cells[0].train_activation else None,
        pressure[:, :mixer_bits].reshape(mix.shape), pressure[:, mixer_bits:] if cells[0].train_activation else None,
        threshold=_THRESHOLD, allocation=allocation, conditional=conditional, audit=True,
    )
    packed = propose_dense_update(
        state, reference.trace, reference.evidence, len(labels), _THRESHOLD, weights=reference.fitting_weights,
        mode=allocation, conditional=conditional, aggregation_cache=reference.aggregation_cache,
    )
    for cursor, cell in enumerate(packed.program.cells[:width]):
        expected = unpack_words([cell.mixer], mixer_bits).reshape(mix[cursor].shape)
        if not np.array_equal(fit.mixer[cursor], expected):
            raise AssertionError("proposal differs from the packed mixer")
        if cell.train_activation:
            if not np.array_equal(fit.activation[cursor], unpack_words([cell.activation], cell.activation_bits)[0]):
                raise AssertionError("proposal differs from the packed activation")
            observed = np.concatenate((fit.mixer_pressure[cursor].ravel(), fit.activation_pressure[cursor]))
        else:
            observed = fit.mixer_pressure[cursor].ravel()
        if not np.array_equal(observed, packed.pressures[cursor]):
            raise AssertionError("vectorized pressure differs from the packed replay")
    return packed, fit, bank, fitting


def _global_mixer_opposition(model, state, inputs, labels, mix):
    """Recompute downstream wishes after the simultaneous global update."""
    program = state.program
    cache = {}
    trace = forward(program, inputs, len(labels), aggregation_cache=cache)
    scores = classification_scores(model, trace, len(labels))
    direct, support = direct_supervision(model, trace, labels, len(labels), objective="cross_entropy", scores=scores)
    propagated = propagate_graded(program, trace, direct, support, len(labels), mode="full",
                                 aggregation_cache=cache, propagate_inputs=False)
    votes = weighted_entry_evidence(program, trace, propagated.weights, program.trainable_signals, len(labels),
                                   aggregation_cache=cache)
    mixer_bits = 2 * mix.shape[1]
    mixer_gain = np.array([row[:mixer_bits] for row in votes[:len(mix)]]).reshape(mix.shape)
    return np.where(mix, -mixer_gain, mixer_gain)


def _select(mask, magnitude, limit):
    ranked = np.flatnonzero(mask)
    order = np.lexsort((ranked, -magnitude.ravel()[ranked]))
    return np.unravel_index(ranked[order[:limit]], mask.shape)


def _cohorts(audit):
    retained = ~audit.accepted
    changed = audit.receiver_changed[:, None, None]
    pre, residual = audit.pre_opposition, audit.residual_opposition
    high = retained & (audit.old_pressure >= 0.75 * _THRESHOLD)
    observed = high & changed & (pre > 0)
    return {
        "all_retained": retained,
        "high_pressure_retained": high,
        "positive_pre_in_changed_receiver": observed,
        "persistent_positive": observed & (residual > 0),
        "lost_marginal": observed & (residual == 0),
        "reversed_marginal": observed & (residual < 0),
        "inactive_pre": high & (pre == 0),
        "contradicted_pre": high & (pre < 0),
        "high_pressure_newly_positive": high & changed & (pre <= 0) & (residual > 0),
        "deferred": retained & audit.eligible,
        "deferred_stale": retained & audit.eligible & changed & (pre > 0) & (residual <= 0),
        "deferred_positive_residual": retained & audit.eligible & changed & (residual > 0),
    }


def _frozen_summary(model, state, inputs, labels, reference, allocation, conditional):
    packed, fit, bank, fitting = _frozen_fit(state, inputs, labels, reference, allocation, conditional)
    credit_started = process_time()
    global_fit = _global_mixer_opposition(model, packed, inputs, labels, fit.mixer)
    recredit_cpu = process_time() - credit_started
    audit = fit.audit
    stats = {}
    for cohort, mask in _cohorts(audit).items():
        stats[cohort] = {
            "directions": int(np.count_nonzero(mask)),
            "old_pressure": float(audit.old_pressure[mask].sum() / _SCALE),
            "retained_pressure": float(audit.reference_retained_pressure[mask].sum() / _SCALE),
            "global_positive": int(np.count_nonzero(mask & (global_fit > 0))),
            "local_global_sign_changes": int(np.count_nonzero(
                mask & (np.sign(audit.residual_opposition) != np.sign(global_fit)))),
            "eligible_on_same_batch_after_global_recredit": int(np.count_nonzero(
                mask & (audit.reference_retained_pressure + global_fit >= _THRESHOLD))),
        }

    retained_pressure = stats["all_retained"]["retained_pressure"]
    obsolete_pressure = sum(stats[name]["retained_pressure"] for name in ("lost_marginal", "reversed_marginal"))
    stale_fraction = obsolete_pressure / retained_pressure if retained_pressure else 0.0
    witnesses = []
    cohorts = _cohorts(audit)
    n = state.program.n_inputs
    full = batch_mask(len(labels))
    for cohort in ("lost_marginal", "reversed_marginal", "persistent_positive"):
        for r, source, bit in zip(*_select(cohorts[cohort], audit.old_pressure, 3), strict=True):
            entry = int(2 * source + bit)
            receiver = n + int(r)
            proposed_cell = packed.program.cells[r]
            old_trace = dense_trace(proposed_cell, reference.trace, full)
            alternative = proposed_cell.with_table(proposed_cell.table ^ (1 << entry))
            new_trace = dense_trace(alternative, reference.trace, full)
            measured = weight_difference(old_trace.output, new_trace.output, reference.fitting_weights[receiver], full)
            if measured != audit.residual_opposition[r, source, bit]:
                raise AssertionError("residual marginal differs from isolated packed intervention")
            witnesses.append({
                "cohort": cohort, "receiver": receiver, "entry": entry,
                "old_pressure": float(audit.old_pressure[r, source, bit] / _SCALE),
                "pre_gain": float(audit.pre_opposition[r, source, bit] / _SCALE),
                "local_residual": measured / _SCALE,
                "post_update_global_gain": float(global_fit[r, source, bit] / _SCALE),
                "deferred": bool(audit.eligible[r, source, bit]),
            })

    changed_mix = trace_bank(bank.inputs, fit.mixer, bank.tables)
    changed_body = trace_bank(bank.inputs, fit.mixer, fit.activation, counts=changed_mix.counts)
    isolated = np.sum(audit.pre_opposition * audit.accepted, axis=(1, 2))
    joint = np.sum(fitting * (changed_mix.outputs - bank.outputs), axis=0)
    joint_body = np.sum(fitting * (changed_body.outputs - bank.outputs), axis=0)
    replay = dense_update_probe(
        model, state, packed, inputs, labels, weights=reference.fitting_weights,
        credit_merge="full-normalized", threshold=32, sample_limit=3, objective="cross_entropy", compare_metrics=True,
    )
    delta = changed_mix.counts - bank.counts
    return {
        "allocation": allocation, "conditional": conditional, "mixer": fit.metrics["mixer"],
        "activation": fit.metrics["activation"], "matched_pressure_cohorts": stats,
        "obsolete_high_pressure_fraction_of_total_retained": stale_fraction,
        "sampled_isolated_counterfactuals": witnesses, "ce_global_replays": replay["global_replays"],
        "mixer_activation_interaction_scaled_ce": replay["mixer_activation_interaction"],
        "body_head_interaction_scaled_ce": replay["body_head_interaction"],
        "sampled_between_receivers_scaled_ce": replay["sampled_between_receivers"],
        "global_recredit_cpu_seconds": recredit_cpu,
        "local": {
            "sum_of_isolated_gains": float(isolated.sum() / _SCALE),
            "joint_mixer_gain": float(joint.sum() / _SCALE),
            "mixer_redundancy": float((isolated - joint).sum() / _SCALE),
            "joint_with_activation_gain": float(joint_body.sum() / _SCALE),
            "receivers_with_negative_joint_mixer_gain": int(np.count_nonzero(joint < 0)),
            "mean_absolute_count_displacement": float(np.abs(delta).mean()),
            "maximum_absolute_count_displacement": int(np.abs(delta).max()),
            "receiver_outputs_crossing_original_activation": int(np.count_nonzero(changed_mix.outputs != bank.outputs)),
        },
    }


def _ce(model, program, inputs, labels):
    return common_scores(classification_scores(model, forward(program, inputs, len(labels)), len(labels)),
                         labels)["cross_entropy"] / len(labels)


def _history_confirmed(actual, archived, batch_index):
    measured = actual.adaptation_profile.summary()["mixer"]
    expected = archived.history[1]["batches"][batch_index]["adaptation"]["mixer"]
    keys = ("entries", "eligible", "committed", "deferred", "pressure_sum", "positive_pressure_entries")
    if any(measured[key] != expected[key] for key in keys):
        raise AssertionError(f"historical pressure replay differs at epoch-two update {batch_index + 1}")


def _follow_cohort(checkpoint, archived, batches, horizon, sample_size):
    """Track a predeclared subset of deferred directions on the original trajectory."""
    base_model, state = checkpoint.model, checkpoint.state
    tracked = []
    tracked_ids = set()
    names = ("deferred_stale", "deferred_positive_residual")
    enrolled_per_group = dict.fromkeys(names, 0)
    enrollment_cutoff = max(1, horizon // 2)
    for number, (inputs, labels) in enumerate(batches[:horizon], 1):
        model = replace(base_model, program=state.program)
        actual = _train_reference(model, state, inputs, labels, "top-one")
        _history_confirmed(actual, archived, number - 1)
        baseline_ce = None
        for record in tracked:
            if record["committed_update"] is not None:
                continue
            r, entry = record["receiver"] - state.program.n_inputs, record["entry"]
            index = 1 << entry
            old_cell, new_cell = state.program.cells[r], actual.state.program.cells[r]
            if bool(old_cell.mixer & index) != record["old_bit"]:
                raise AssertionError("a tracked direction changed without a commit")
            gain = actual.evidence[r][entry] * (-1 if record["old_bit"] else 1)
            if gain + state.pressures[r][entry] >= _THRESHOLD and record["requalified_update"] is None:
                record["requalified_update"] = number
            if (old_cell.mixer ^ new_cell.mixer) & index:
                if baseline_ce is None:
                    baseline_ce = _ce(model, state.program, inputs, labels)
                varied = replace_parameters(state.program, {record["receiver"]: old_cell.table ^ index})
                record.update({
                    "committed_update": number, "local_gain_at_commit": gain / _SCALE,
                    "isolated_global_ce_per_example": _ce(model, varied, inputs, labels) - baseline_ce,
                })

        if number <= enrollment_cutoff and min(enrolled_per_group.values()) < sample_size:
            packed, fit, _, _ = _frozen_fit(state, inputs, labels, actual, "top-one", False)
            if packed != actual.state:
                raise AssertionError("cohort baseline differs from the original update")
            cohorts = _cohorts(fit.audit)
            for name in names:
                if enrolled_per_group[name] == sample_size:
                    continue
                for r, source, bit in zip(*_select(
                    cohorts[name], fit.audit.old_pressure, sample_size + len(tracked_ids),
                ), strict=True):
                    entry, receiver = int(2 * source + bit), int(r + state.program.n_inputs)
                    old_bit = bool(state.program.cells[r].mixer & (1 << entry))
                    identity = (receiver, entry, old_bit)
                    if identity in tracked_ids:
                        continue
                    tracked_ids.add(identity)
                    enrolled_per_group[name] += 1
                    tracked.append({
                        "cohort": name, "receiver": receiver, "entry": entry, "old_bit": old_bit,
                        "enrolled_update": number,
                        "first_pressure": float(fit.audit.old_pressure[r, source, bit] / _SCALE),
                        "first_local_residual": float(fit.audit.residual_opposition[r, source, bit] / _SCALE),
                        "requalified_update": None, "committed_update": None,
                    })
                    if enrolled_per_group[name] == sample_size:
                        break
        state = actual.state

    summary = {}
    for group in names:
        selected = tuple(item for item in tracked if item["cohort"] == group)
        committed = tuple(item for item in selected if item["committed_update"] is not None)
        summary[group] = {
            "sampled": len(selected), "requalified": sum(item["requalified_update"] is not None for item in selected),
            "committed": len(committed),
            "isolated_global_ce_decreases_at_commit": sum(item["isolated_global_ce_per_example"] < 0 for item in committed),
        }
    return {
        "reference_history_verified_updates": min(horizon, len(batches)),
        "cohort_epoch": 2, "first_enrollment_in_epoch": tracked[0]["enrolled_update"] if tracked else None,
        "last_enrollment_in_epoch": max((record["enrolled_update"] for record in tracked), default=None),
        "enrollment_cutoff_in_epoch": enrollment_cutoff, "stop_update_in_epoch": min(horizon, len(batches)),
        "sample_per_group": sample_size,
        "selection": "first qualifying updates; within an update highest old pressure then lowest flat bit index",
        "summary": summary, "directions": tracked,
    }


def probe(data_dir, checkpoint_dir, *, cohort_updates=54, per_cohort=24):
    data = prepare_epochs(data_dir, batch_size=512, split_seed=42, order_seed=4201, epochs=2)
    mixer_first = load_training_checkpoint(checkpoint_dir / "epoch1" / f"{_MIXER}.json.gz", dataset=data.metadata)
    # A five-epoch checkpoint includes orders beyond the two reused here.
    mixer_last = load_training_checkpoint(checkpoint_dir / "epoch5" / f"{_MIXER}.json.gz")
    full_last = load_training_checkpoint(checkpoint_dir / "epoch5" / f"{_FULL}.json.gz")
    for restored in (mixer_last, full_last):
        if (restored.dataset["train_order_sha256"][:2] != data.metadata["train_order_sha256"]
                or restored.dataset["validation_order_sha256"] != data.metadata["validation_order_sha256"]):
            raise ValueError("the archived frozen state uses a different dataset")

    early = build_condition(catalog()["dense-ce-mixer-top-one"])
    early_state = initialize_state(early.program, early.program.trainable_signals)
    early_index = 0
    for early_index, (x, y) in enumerate(data.train[0], 1):
        model = replace(early, program=early_state.program)
        updated = _train_reference(model, early_state, x, y, "top-one")
        if updated.adaptation_profile.mixer.committed:
            break
        early_state = updated.state
    samples = (
        ("first_mixer_commit", early, early_state, (x, y), early_index),
        ("completed_epoch_1", mixer_first.model, mixer_first.state, data.train[1][0], 109),
        ("completed_epoch_5", mixer_last.model, mixer_last.state, data.train[1][0], None),
        ("completed_epoch_5_full_conditional", full_last.model, full_last.state, data.train[1][0], None),
    )
    comparisons = []
    for sample, model, state, (inputs, labels), global_update in samples:
        model = replace(model, program=state.program)
        ref = _train_reference(model, state, inputs, labels, "independent")
        variants = [("independent", False), ("top-one", False), ("greedy", False)]
        if model.program.cells[0].train_activation:
            variants.append(("greedy", True))
        comparisons.append({
            "state": sample, "historical_update_if_on_policy": global_update, "examples": len(labels),
            "comparisons": [_frozen_summary(model, state, inputs, labels, ref, *variant) for variant in variants],
        })
    return {
        "configuration": {"seed": 42, "evidence_scale": _SCALE, "threshold": 32, "near_threshold_fraction": 0.75,
                          "objective": "cross_entropy", "credit_merge": "full-normalized"},
        "dataset": data.metadata, "frozen_comparisons": comparisons,
        "prospective_deferred_cohort": _follow_cohort(mixer_first, mixer_last, data.train[1], cohort_updates, per_cohort),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    parser.add_argument("--reference-checkpoints", type=Path, default=_BASE)
    parser.add_argument("--cohort-updates", type=int, default=54)
    parser.add_argument("--per-cohort", type=int, default=24)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.cohort_updates <= 108 or args.per_cohort < 1:
        parser.error("require 1–108 update observations and a positive cohort sample size")
    result = probe(args.data_dir, args.reference_checkpoints, cohort_updates=args.cohort_updates,
                   per_cohort=args.per_cohort)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
