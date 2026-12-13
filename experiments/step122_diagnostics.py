"""Shared support for constructive LCL experiments."""

from collections import Counter
from dataclasses import replace
import numpy as np
from lcl.behavior import cross_entropy

def _families(before, after, update):
    old_banks, old_head = before
    entries = getattr(update, "entries", None) or {}
    dense_results = getattr(update, "dense_results", None) or ()
    result = {}
    for i, (old, new) in enumerate(zip(old_banks, after.banks, strict=True)):
        dense = dense_results[i] if i < len(dense_results) else None
        for family, field, eligibility in (
            ("mixer", "mixer", "mixer_eligible"),
            ("receiving", "activation", "activation_eligible"),
        ):
            name = f"bank{i}.{family}"
            a, b = getattr(old, field), getattr(new, field)
            changed = a != b
            info = entries.get(name)
            proposed = getattr(info, "eligible", None) if info is not None else getattr(dense, eligibility, None)
            result[name] = (changed, changed if proposed is None else proposed)
    changed = old_head != after.head_bits
    eligibility = getattr(update.head_result, "eligible", None)
    result["head"] = (changed, changed if eligibility is None else eligibility)
    return result

def _edit(base, masks):
    banks, head = base
    replacements = list(banks)
    for key, mask in masks.items():
        if key == "head":
            head = np.logical_xor(head, mask)
        else:
            bank, kind = key.split(".")
            i = int(bank[4:])
            field = {"mixer": "mixer", "receiving": "activation"}[kind]
            replacement = replacements[i]
            replacements[i] = replace(replacement, **{field: np.logical_xor(getattr(replacement, field), mask)})
    return replacements, head

def _apply(trainer, inputs, executable):
    banks, head_bits = executable
    return trainer.forward(inputs, banks=banks, head_bits=head_bits)

def _motion(start, changed):
    return {
        "hidden_output_fractions": [float((a.outputs != b.outputs).mean()) for a, b in zip(
            start.banks, changed.banks, strict=True
        )],
        "head_contribution_fraction": float((start.head.votes != changed.head.votes).mean()),
        "mean_absolute_class_score_change": float(np.abs(start.head.scores - changed.head.scores).mean()),
        "prediction_change_fraction": float((start.head.scores.argmax(axis=1) != changed.head.scores.argmax(axis=1)).mean()),
    }

def _sample_masks(masks, max_isolated):
    choices = {family: np.flatnonzero(mask) for family, mask in masks.items() if mask.any()}
    if not choices:
        return []
    selection = {}
    share = max(1, max_isolated // len(choices))
    rng = np.random.default_rng(122)
    for family, indices in choices.items():
        selection[family] = iter(rng.choice(indices, min(share, len(indices)), replace=False))
    sample = []
    while len(sample) < max_isolated and selection:
        for family, positions in tuple(selection.items()):
            number = next(positions, None)
            if number is None:
                del selection[family]
                continue
            mask = np.zeros_like(masks[family], dtype=np.bool_)
            mask.ravel()[number] = True
            sample.append((family, mask))
            if len(sample) == max_isolated:
                break
    return sample

def probe_update(trainer, before, update, batch, holdout, *, objective, max_examples=64, max_isolated=12,
                 families=None, edit=_edit):
    """Replay exact hard commits, eligible edits, and isolated counterfactuals."""
    families = _families(before, trainer, update) if families is None else families
    committed = {key: pair[0] for key, pair in families.items()}
    eligible = {key: pair[1] for key, pair in families.items()}
    isolated = _sample_masks(committed if any(x.any() for x in committed.values()) else eligible, max_isolated)
    combined = {}
    for family, mask in isolated:
        if family not in combined:
            combined[family] = mask.copy()
        else:
            combined[family] |= mask
    counts = Counter(family for family, _ in isolated)

    def on(prepared):
        inputs, labels = prepared
        inputs = inputs[:max_examples]
        labels = np.asarray(labels[:max_examples], dtype=np.intp)
        baseline = _apply(trainer, inputs, before)
        actual = trainer.forward(inputs)
        all_eligible = _apply(trainer, inputs, edit(before, eligible)) if any(x.any() for x in eligible.values()) else baseline
        baselines = {kind: cross_entropy(baseline.head.scores, labels, kind) for kind in ("count", "raw")}
        def gains(changed):
            return {kind: float((base - cross_entropy(changed.head.scores, labels, kind)).mean())
                    for kind, base in baselines.items()}
        interactions = None
        if isolated:
            each = [gains(_apply(trainer, inputs, edit(before, {family: mask}))) for family, mask in isolated]
            total = gains(_apply(trainer, inputs, edit(before, combined)))
            sums = {kind: sum(value[kind] for value in each) for kind in baselines}
            interactions = {
                "sampled_joint_gain": total,
                "sampled_isolated_gain_sum": sums,
                "sampled_interaction": {kind: total[kind] - sums[kind] for kind in baselines},
                "fraction_isolated_helpful": float(np.mean([value[objective] > 0 for value in each])),
                "selected_isolated_gains": [value[objective] for value in each],
            }
        return {
            "examples": len(inputs),
            "actual_gain": gains(actual), "all_eligible_gain": gains(all_eligible),
            "actual_movement": _motion(baseline, actual), "all_eligible_movement": _motion(baseline, all_eligible),
            "interaction": interactions,
        }

    return {
        "families": {key: {"committed": int(pair[0].sum()), "eligible": int(pair[1].sum())}
                     for key, pair in families.items()},
        "sampled_isolated_by_family": dict(counts),
        "sampled_isolated_kind": "committed" if any(x.any() for x in committed.values()) else "eligible",
        "update_batch": on(batch),
        "holdout_batch": on(holdout),
    }
