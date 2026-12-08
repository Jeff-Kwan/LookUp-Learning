"""Read-only history cohorts and finite-step attribution of Step 12.5 proposals."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lcl.adaptation import ScaledMoments, deterministic_eligibility
from lcl.kernels import unary_counts
from lcl.learner import prepare_batch

from .epoch_data import prepare_epochs
from .io import add_data_arguments, write_report
from .step122_checkpoint import load_checkpoint
from .step122_diagnostics import _apply, _edit, _sample_masks
from .step123_diagnostics import _adaptation_fingerprint
from .step123_interference import _frozen_families, _summarize
from .step125_replay import ReplayPair, _agreement as _gain_agreement, _trainer, freeze_proposal, paired_batches
from .training_checkpoint import _data_identity


@dataclass(frozen=True)
class SecantTerms:
    """Count-first and table-first changes, in ordinary receiving branch units."""

    count_first_alpha: np.ndarray
    table_first_alpha: np.ndarray
    count_first_lut: np.ndarray
    table_first_lut: np.ndarray
    delta_count: np.ndarray
    delta_branch: np.ndarray


def decompose_counts(table, revised_table, counts, revised_counts):
    """Decompose a realized receiver change in the two possible orders."""
    receivers = np.arange(table.shape[0])
    original = table[receivers, counts].astype(np.int8)
    count_then = table[receivers, revised_counts].astype(np.int8)
    table_then = revised_table[receivers, counts].astype(np.int8)
    revised = revised_table[receivers, revised_counts].astype(np.int8)
    delta_count = revised_counts.astype(np.int32) - counts.astype(np.int32)
    alpha = np.zeros_like(delta_count, dtype=np.float64)
    count_first = np.divide(count_then - original, delta_count, out=alpha.copy(), where=delta_count != 0)
    table_first = np.divide(revised - table_then, delta_count, out=alpha, where=delta_count != 0)
    delta = revised - original
    if not (np.allclose(count_first * delta_count + revised - count_then, delta, atol=1e-12, rtol=0)
            and np.allclose(table_first * delta_count + table_then - original, delta, atol=1e-12, rtol=0)):
        raise AssertionError("Secant orders must reconstruct every realized receiving change.")
    return SecantTerms(count_first, table_first, revised - count_then, table_then - original, delta_count, delta)


def _base(trainer):
    return tuple(trainer.banks), trainer.head_bits


def _mean(value):
    return float(np.mean(value, dtype=np.float64))


def _slot(moment, index):
    if moment is None:
        return {"support": 0., "opposing_sum": 0., "square_sum": 0.}
    exponent = int(moment.exponent.flat[index])
    m, q = float(moment.signed.flat[index]), float(moment.squared.flat[index])
    return {"support": m / q**0.5 if q else 0., "opposing_sum": float(np.ldexp(m, exponent)),
            "square_sum": float(np.ldexp(q, 2 * exponent))}


def _agreement(samples, key, target):
    a, b = (np.array([x[item] for x in samples], dtype=np.float64) for item in (key, target))
    return {**_gain_agreement(a, b),
            "zero_estimate_with_nonzero_effect": int(((np.abs(a) <= 1e-12) & (np.abs(b) > 1e-12)).sum())}


def history_assay(trainer, families, prefix, pair, *, sample_limit=12, prior_pair=None, prior_trainer=None,
                  last_accepted=None, completed_examples=None):
    """Recompute short-window evidence on one frozen context for comparison to logged history."""
    if last_accepted is not None and completed_examples is None:
        raise ValueError("Last-commit ages require the checkpoint's cumulative example exposure.")
    before = trainer.snapshot(), _adaptation_fingerprint(trainer)
    recent = {}
    for batch in prefix:
        for name, bits, moment in _frozen_families(trainer, batch):
            signed = np.where(bits, -moment.signed, moment.signed)
            current = ScaledMoments(signed, moment.squared, moment.exponent, moment.broad_groups)
            recent[name] = recent[name].merged(current) if name in recent else current
    groups = {key: {} for key in (
        "retained_and_recent", "retained_only", "recent_only_negative_history",
        "recent_only_without_negative_history", "positive_current_neither",
        "historical_support_current_gate_closed",
    )}
    if last_accepted is not None:
        groups["committed_on_previous_update"] = {}
    counts = {}
    for name, family in families.items():
        gate = family.current.signed > 0
        short = recent[name].merged(family.current) if name in recent else family.current
        recent[name] = short
        recent_eligible = deterministic_eligibility(short, trainer.threshold, gate)
        original_negative = np.zeros_like(gate) if family.retained is None else family.retained.signed < 0
        passed = family.eligible
        groups["retained_and_recent"][name] = passed & recent_eligible
        groups["retained_only"][name] = passed & ~recent_eligible
        groups["recent_only_negative_history"][name] = recent_eligible & ~passed & original_negative
        groups["recent_only_without_negative_history"][name] = recent_eligible & ~passed & ~original_negative
        groups["positive_current_neither"][name] = gate & ~recent_eligible & ~passed
        groups["historical_support_current_gate_closed"][name] = (
            ~gate & deterministic_eligibility(family.retained, trainer.threshold, np.ones_like(gate))
            if family.retained is not None else np.zeros_like(gate)
        )
        if last_accepted is not None:
            accepted = last_accepted[name]
            if accepted.shape != gate.shape or np.any((accepted < 0) | (accepted > completed_examples)):
                raise ValueError("The last-commit sidecar does not match the checkpoint.")
            groups["committed_on_previous_update"][name] = (accepted == completed_examples) & (accepted > 0)
        counts[name] = {key: int(row[name].sum()) for key, row in groups.items()}
        counts[name].update({"entries": int(gate.size), "negative_retained": int(original_negative.sum()),
                             "positive_current": int(gate.sum())})

    old_masks = {}
    context = {}
    if prior_pair is not None:
        if prior_trainer is None:
            raise ValueError("Earlier scoring requires both the executable and prepared evaluator.")
        for name, family in families.items():
            if name == "head":
                bits = prior_trainer.head_bits
            else:
                bank, kind = name.split(".")
                previous = prior_trainer.banks[int(bank[4:])]
                bits = previous.mixer if kind == "mixer" else previous.activation
            old_masks[name] = bits == family.bits
        for label, batch in pair.splits.items():
            old = prior_trainer.forward(batch[0])
            new = trainer.forward(batch[0])
            context[label] = {
                "bank_state_changes": [_mean(a != b) for a, b in zip(old.states(), new.states(), strict=True)],
                "bank_count_changes": [_mean(a.counts != b.counts)
                                       for a, b in zip(old.banks, new.banks, strict=True)],
                "class_score_absolute_change": _mean(np.abs(old.head.scores - new.head.scores)),
            }

    samples = []
    for cohort, masks in groups.items():
        for name, mask in _sample_masks(masks, sample_limit):
            index = int(np.flatnonzero(mask).item())
            evaluated = pair.evaluate({name: mask}, details=False)
            row = {"cohort": cohort, "family": name, "flat_index": index,
                   "retained_before": _slot(families[name].retained, index), "current": _slot(families[name].current, index),
                   "retained_after_current": _slot(families[name].advanced, index), "recent": _slot(recent[name], index),
                   "fitting": evaluated["fitting"]["gain"], "separate": evaluated["separate"]["gain"]}
            if last_accepted is not None:
                last = int(last_accepted[name].flat[index])
                row["examples_since_last_commit"] = completed_examples - last if last > 0 else None
                row["never_committed"] = last <= 0
            if prior_pair is not None:
                row["same_edit_polarity_as_prior"] = bool(old_masks[name].flat[index])
                if row["same_edit_polarity_as_prior"]:
                    historical = prior_pair.evaluate({name: mask}, details=False)
                    row["prior_fitting"] = historical["fitting"]["gain"]
                    row["prior_separate"] = historical["separate"]["gain"]
            samples.append(row)

    categories = {}
    for group in groups:
        selected = [s for s in samples if s["cohort"] == group]
        categories[group] = {
            "family_counts": {name: row[group] for name, row in counts.items()},
            **{key: _summarize([s[key] for s in selected]) for key in ("fitting", "separate")},
            **{key + "_versus_gain": {split: _agreement(
                [{"support": s[key]["support"], "gain": s[split]} for s in selected], "support", "gain")
                for split in ("fitting", "separate")}
                for key in ("retained_before", "current", "recent")},
            "examples_since_last_commit": _summarize([s["examples_since_last_commit"] for s in selected
                                                      if s.get("examples_since_last_commit") is not None]),
            "never_committed": sum(s.get("never_committed", False) for s in selected),
            "prior_to_current_sign_changed": {
                key: int(sum(s["prior_" + key] * s[key] < 0
                             and min(abs(s["prior_" + key]), abs(s[key])) > 1e-12
                             for s in selected if "prior_" + key in s))
                for key in ("fitting", "separate")
            },
            "prior_comparisons": sum("prior_fitting" in s for s in selected),
        }
    if (trainer.snapshot(), _adaptation_fingerprint(trainer)) != before:
        raise AssertionError("History diagnostics changed the frozen executable or optimizer.")
    return {"counts_by_family": counts, "cohorts": categories, "sampled_entries": samples,
            "recent_context": "preceding selected training batches plus fitting, all replayed on current executable",
            "prior_context_given": prior_pair is not None, "context_displacement": context,
            "last_commit_age_available": last_accepted is not None, "immutable": True}


def _bank_secant(trainer, index, before, after, old_trace, new_trace, wish):
    old, new = old_trace.banks[index], new_trace.banks[index]
    terms = decompose_counts(before[0][index].activation, after[0][index].activation, old.counts, new.counts)
    same_mixer = unary_counts(new.inputs, old.u0, old.u1)
    if trainer.model.connectivity == "count_additive":
        same_mixer = same_mixer + new.counts - unary_counts(new.inputs, new.u0, new.u1)
    source_counts = same_mixer.astype(np.int32) - old.counts
    edit_counts = new.counts.astype(np.int32) - same_mixer
    if not np.array_equal(source_counts + edit_counts, terms.delta_count):
        raise AssertionError("Source context and direct mixer changes must reconstruct realized counts.")

    old_branch = np.asarray(getattr(old, "branch_outputs", old.outputs), dtype=np.int8)
    new_branch = np.asarray(getattr(new, "branch_outputs", new.outputs), dtype=np.int8)
    # Additive shortcuts are already included in counts and have no XOR output mask.
    old_shortcut = old_branch ^ old.outputs
    new_shortcut = new_branch ^ new.outputs
    polarity = 1 - 2 * old_shortcut
    shortcut = (1 - 2 * new_branch) * (new_shortcut - old_shortcut)
    full_change = new.outputs.astype(np.int8) - old.outputs.astype(np.int8)
    if (not np.array_equal(new_branch - old_branch, terms.delta_branch)
            or not np.array_equal(polarity * terms.delta_branch + shortcut, full_change)):
        raise AssertionError("Branch and shortcut attribution must reconstruct the full output transition.")

    result = {
        "sites": int(full_change.size), "branch_flip_fraction": _mean(terms.delta_branch != 0),
        "output_flip_fraction": _mean(full_change != 0),
        "count_change_fraction": _mean(terms.delta_count != 0),
        "source_context_count_abs_mean": _mean(np.abs(source_counts)),
        "mixer_edit_count_abs_mean": _mean(np.abs(edit_counts)),
        "changed_count_with_zero_count_first_secant": int(np.count_nonzero(
            (terms.delta_count != 0) & (terms.count_first_alpha == 0))),
        "order_disagreement": _mean(terms.count_first_lut != terms.table_first_lut),
        "shortcut_abs_mean": _mean(np.abs(shortcut)),
        "branch_and_residual_identity_exact": True,
    }
    factor = wish * polarity
    for name, alpha, table in (("count_first", terms.count_first_alpha, terms.count_first_lut),
                               ("table_first", terms.table_first_alpha, terms.table_first_lut)):
        source = alpha * source_counts
        direct_mixer = alpha * edit_counts
        result[name] = {
            "source_count_component_abs_mean": _mean(np.abs(source)),
            "mixer_edit_component_abs_mean": _mean(np.abs(direct_mixer)),
            "table_component_abs_mean": _mean(np.abs(table)),
            "source_count_wish_weighted": _mean((factor * source).sum(axis=1)),
            "direct_mixer_wish_weighted": _mean((factor * direct_mixer).sum(axis=1)),
            "all_count_wish_weighted": _mean((factor * (source + direct_mixer)).sum(axis=1)),
            "receiving_wish_weighted": _mean((factor * table).sum(axis=1)),
        }
    return terms, polarity, result


def _edit_attribution(family, index, before, after, old_trace, new_trace, terms, polarity, wish):
    bank_name, kind = family.split(".")
    bank = int(bank_name[4:])
    old, new = old_trace.banks[bank], new_trace.banks[bank]
    if kind == "mixer":
        receiver, source, entry = np.unravel_index(index, before[0][bank].mixer.shape)
        before_bit = before[0][bank].mixer.flat[index]
        after_bit = after[0][bank].mixer.flat[index]
        change = (new.inputs[:, source] == entry) * (int(after_bit) - int(before_bit))
        first = change * terms.count_first_alpha[:, receiver]
        second = change * terms.table_first_alpha[:, receiver]
    else:
        receiver, address = np.unravel_index(index, before[0][bank].activation.shape)
        first = terms.count_first_lut[:, receiver] * (new.counts[:, receiver] == address)
        second = terms.table_first_lut[:, receiver] * (old.counts[:, receiver] == address)
    factor = wish[:, receiver] * polarity[:, receiver]
    return _mean(factor * first), _mean(factor * second)


def finite_step_assay(trainer, pair, masks, *, sample_limit=16):
    """Explain realized output changes and compare sampled attribution to actual removals."""
    snapshot = trainer.snapshot(), _adaptation_fingerprint(trainer)
    before = _base(trainer)
    after = _edit(before, masks)
    metrics, contexts = {}, {}
    for split, batch in pair.splits.items():
        inputs, labels = batch
        old, new = pair.baseline[split], _apply(trainer, inputs, after)
        credit = trainer.head.direct(old.head, labels, trainer.objective)
        wish = trainer.backward_credit(old, trainer.head.backward(old.head, credit))
        banks = [_bank_secant(trainer, index, before, after, old, new, fitted)
                 for index, fitted in enumerate(wish)]
        metrics[split] = [row[2] for row in banks]
        contexts[split] = old, new, wish, banks

    whole = pair.evaluate(masks, details=False)
    effects = []
    families = {name: mask for name, mask in masks.items() if name != "head"}
    for name, edit in _sample_masks(families, sample_limit):
        index = int(np.flatnonzero(edit).item())
        removed = {**masks, name: masks[name] ^ edit}
        only = pair.evaluate({name: edit}, details=False)
        without = pair.evaluate(removed, details=False)
        bank = int(name.partition(".")[0][4:])
        row = {"family": name, "flat_index": index}
        for split, (old, new, wish, banks) in contexts.items():
            terms, polarity, _ = banks[bank]
            first, second = _edit_attribution(name, index, before, after, old, new, terms, polarity, wish[bank])
            joint = whole[split]["gain"]
            row[split] = {
                "count_first_attributed_gain": first, "table_first_attributed_gain": second,
                "isolated_gain": only[split]["gain"], "inclusion_gain_with_other_edits": joint - without[split]["gain"],
            }
        effects.append(row)
    agreement = {}
    for split in contexts:
        records = [row[split] for row in effects]
        agreement[split] = {
            f"{order}/{target}": _agreement(records, order + "_attributed_gain", target)
            for order in ("count_first", "table_first")
            for target in ("isolated_gain", "inclusion_gain_with_other_edits")
        }
    group_effects = {}
    for label in ("mixer", "receiving", "head"):
        group = {key: mask for key, mask in masks.items() if key.rsplit(".", 1)[-1] == label}
        group_effects[label] = pair.evaluate(group, details=False)
    if (trainer.snapshot(), _adaptation_fingerprint(trainer)) != snapshot:
        raise AssertionError("Finite attribution changed the frozen executable or optimizer.")
    return {"by_split_and_bank": metrics, "sampled_edits": effects, "agreements": agreement,
            "family_effects": group_effects, "full_effect": whole, "immutable": True,
            "attribution_units": "frozen local wishes times realized receiver-change components, mean per example"}


def fixtures():
    """Scalar parity cancellation and ordering examples."""
    parity = np.array([[False, True, False]])
    parity_terms = decompose_counts(parity, parity, np.array([[0]]), np.array([[2]]))
    original, isolated, joint = parity[0].astype(int)
    if not (parity_terms.count_first_alpha.item() == 0 and joint - original == 0
            and parity_terms.delta_branch.item() == 0 and isolated - original == 1 and joint - isolated == -1):
        raise AssertionError("Two parity increments must cancel, despite each isolated positive gain.")
    base = np.array([[False, False]])
    edited = np.array([[True, False]])
    terms = decompose_counts(base, edited, np.array([[0]]), np.array([[1]]))
    if not (terms.count_first_alpha.item() == terms.count_first_lut.item() == terms.delta_branch.item() == 0
            and terms.table_first_alpha.item() == -1 and terms.table_first_lut.item() == 1):
        raise AssertionError("Both exact orderings must assign the example differently.")
    return {
        "parity": {"isolated_output_change_each": int(isolated - original), "joint_output_change": int(joint - original),
                   "joint_secant": parity_terms.count_first_alpha.item(),
                   "inclusion_effect_each_with_other_edit": int(joint - isolated)},
        "order_sensitive": {"count_then_table": [0, 0], "table_then_count": [1, -1],
                            "actual_output_change": 0},
    }


def _verify_cursor(saved, epoch, batch):
    cursor = saved.initial.get("step125_cursor")
    if cursor is not None:
        if (cursor["epoch"], cursor["batch"]) != (epoch, batch):
            raise ValueError("Requested fitting batch does not follow the saved executable.")
        return cursor["updates"], cursor["examples"]
    if (epoch, batch) != (len(saved.history) + 1, 1):
        raise ValueError("An epoch-boundary archive must use the first minibatch of the next epoch.")
    return tuple(sum(row[key] for row in saved.history) for key in ("updates", "examples"))


def _recent_batches(data, epoch, batch, separate, window):
    history = [(i, j) for i in range(max(0, epoch - 2), epoch) for j in range(len(data.train[i]))
               if (i, j) < (epoch - 1, batch - 1) and (i, j) != (epoch - 1, separate - 1)]
    return [(i + 1, j + 1, prepare_batch(data.train[i][j])) for i, j in history[-window:]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--case", action="append", required=True, nargs=4, metavar=("LABEL", "CHECKPOINT", "EPOCH", "BATCH"))
    parser.add_argument("--age-sidecar", action="append", default=[], nargs=2, metavar=("LABEL", "NPZ"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--recent-batches", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--sample-limit", type=int, choices=range(1, 33), default=12)
    args = parser.parse_args()
    cases = [(label, Path(path), int(epoch), int(batch)) for label, path, epoch, batch in args.case]
    ages = dict(args.age_sidecar)
    saved_cases = [(label, path, epoch, batch, load_checkpoint(path)) for label, path, epoch, batch in cases]
    max_epochs = max(epoch for _, _, epoch, _, _ in saved_cases)
    sizes = sorted({saved.dataset["nominal_batch_size"] for *_, saved in saved_cases})
    datasets = {size: prepare_epochs(args.data_dir, batch_size=size, split_seed=42, order_seed=4201,
                                    epochs=max_epochs, download=args.download)
                for size in sizes}
    result = []
    priors = {}
    for label, path, epoch, batch, saved in saved_cases:
        cfg = saved.configuration
        if (cfg["objective"], cfg["policy"], cfg.get("basis", "point"), cfg["eta"]) != (
                "count", "statistical", "point", 1.):
            parser.error(f"Checkpoint {path} must use the deterministic point-basis count learner.")
        data = datasets[saved.dataset["nominal_batch_size"]]
        archive_epochs = min(len(saved.dataset["train_order_sha256"]), epoch)
        if _data_identity(saved.dataset, archive_epochs) != _data_identity(data.metadata, archive_epochs):
            parser.error(f"Checkpoint {path} has a different data schedule.")
        completed, exposure = _verify_cursor(saved, epoch, batch)
        fit, separate, separate_index = paired_batches(data, epoch, batch)
        prior_key = (saved.model.connectivity, saved.model.hidden_widths, cfg["seed"], cfg["batch"],
                     cfg["threshold"], cfg["backward"])
        earlier = priors.get(prior_key)
        prior_label, prior = None, None
        if earlier is not None:
            prior_label, prior_cursor, prior = earlier
            if prior_cursor >= (epoch, batch):
                parser.error("Give cases from each comparable training configuration in chronological order.")
        prior_pair = None if prior is None else ReplayPair(prior, fit, separate)
        recent = _recent_batches(data, epoch, batch, separate_index, args.recent_batches)
        trainer = _trainer(saved)
        pair = ReplayPair(trainer, fit, separate)
        families = freeze_proposal(trainer, fit)
        last = None
        sidecar = Path(ages.get(label, path.with_suffix(".ages.npz")))
        if sidecar.is_file():
            with np.load(sidecar, allow_pickle=False) as archive:
                last = {name: (np.zeros_like(family.bits, dtype=np.int32) if exposure == 0 else archive[name])
                        for name, family in families.items()}
        record = {
            "label": label, "checkpoint": str(path), "epoch": epoch, "batch": batch, "separate_batch": separate_index,
            "examples": [len(fit[1]), len(separate[1])], "completed_updates": completed,
            "completed_examples": exposure, "prior_context": prior_label,
            "train_order_sha256": data.metadata["train_order_sha256"][epoch - 1],
            "last_commit_sidecar": str(sidecar) if last is not None else None,
            "recent_batches": [[i, j] for i, j, _ in recent],
            "history": history_assay(trainer, families, [b for _, _, b in recent], pair, sample_limit=args.sample_limit,
                                     prior_pair=prior_pair, prior_trainer=prior,
                                     last_accepted=last, completed_examples=exposure),
            "finite_step": finite_step_assay(trainer, pair, {n: f.eligible for n, f in families.items()},
                                             sample_limit=args.sample_limit),
        }
        result.append(record)
        priors[prior_key] = label, (epoch, batch), trainer
    write_report(args.output, {"cases": result, "scalar_fixtures": fixtures(),
                               "sample_limit_per_cohort": args.sample_limit,
                               "prior_batches_per_recent_window": args.recent_batches,
                               "cohort_summary_tie_tolerance": 1e-7})


if __name__ == "__main__":
    main()
