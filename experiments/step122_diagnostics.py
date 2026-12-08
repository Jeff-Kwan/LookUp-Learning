"""Read-only frozen-trace and learning diagnostics for the Step 12.2 study."""

from collections import Counter
from dataclasses import replace

import numpy as np

from lcl.behavior import class_probabilities, cross_entropy, dense_backward, fit_credit


_PERCENTILES = (0, 10, 50, 90, 100)


def _statistics(values):
    values = np.asarray(values)
    return {
        "mean": float(values.mean()),
        "percentiles_0_10_50_90_100": [float(x) for x in np.percentile(values, _PERCENTILES)],
    }


def _calibration(probabilities, labels, predictions):
    confidence = probabilities[np.arange(len(labels)), predictions]
    correct = predictions == labels
    bins = np.minimum((confidence * 10).astype(np.intp), 9)
    error = 0.0
    table = []
    for i in range(10):
        selected = bins == i
        count = int(np.count_nonzero(selected))
        if not count:
            continue
        accuracy = float(correct[selected].mean())
        mean_confidence = float(confidence[selected].mean())
        error += abs(accuracy - mean_confidence) * count
        table.append({
            "bin": i, "examples": count,
            "confidence": mean_confidence, "accuracy": accuracy,
        })
    return {
        "confidence": _statistics(confidence),
        "correct_class_probability": _statistics(probabilities[np.arange(len(labels)), labels]),
        "expected_calibration_error": error / len(labels),
        "exact_zero_probabilities": int(np.count_nonzero(probabilities == 0)),
        "exact_one_confidences": int(np.count_nonzero(confidence == 1)),
        "class_probability_means": probabilities.mean(axis=0).tolist(),
        "confidence_bins": table,
    }


def evaluate_scores(scores, labels):
    """Evaluate both mappings on the same integer class scores."""
    scores = np.asarray(scores)
    labels = np.asarray(labels, dtype=np.intp)
    count = class_probabilities(scores, "count")
    raw = class_probabilities(scores, "raw")
    rows = np.arange(len(labels))
    predictions = scores.argmax(axis=1)
    top = scores[rows, predictions]
    with np.errstate(under="ignore"):
        exponents = np.exp((scores - top[:, None]).astype(np.float32))
    rivals = scores.copy()
    rivals[rows, labels] = -1
    correct = predictions == labels
    mass = scores.sum(axis=1)
    return {
        "examples": len(scores),
        "correct": int(np.count_nonzero(correct)),
        "accuracy": float(correct.mean()),
        "count_ce": float(cross_entropy(scores, labels, "count").mean()),
        "raw_ce": float(cross_entropy(scores, labels).mean()),
        "margin": _statistics(scores[rows, labels] - rivals.max(axis=1)),
        "mass": _statistics(mass),
        "scores": _statistics(scores.ravel()),
        "ties": int(np.count_nonzero((scores == top[:, None]).sum(axis=1) > 1)),
        "tie_rate": float(((scores == top[:, None]).sum(axis=1) > 1).mean()),
        "zero_scores": int(np.count_nonzero(scores == 0)),
        "near_zero_scores": int(np.count_nonzero(scores <= 1)),
        "all_zero_examples": int(np.count_nonzero(mass == 0)),
        "score_range_at_most_one_examples": int(np.count_nonzero(top - scores.min(axis=1) <= 1)),
        "score_entries": int(scores.size),
        "zero_shifted_exponents": int(np.count_nonzero(exponents == 0)),
        "largest_score_gap": int(np.max(top - scores.min(axis=1))),
        "predicted_class_histogram": np.bincount(predictions, minlength=scores.shape[1]).tolist(),
        "class_mean_scores": scores.mean(axis=0).tolist(),
        "true_class_mean_score": float(scores[rows, labels].mean()),
        "rival_class_mean_score": float(((mass - scores[rows, labels]) / (scores.shape[1] - 1)).mean()),
        "count_probability": _calibration(count, labels, predictions),
        "raw_probability": _calibration(raw, labels, predictions),
    }


def evaluate(trainer, batches, *, banks=None, head_bits=None):
    """Score prepared example-major batches without stepping the optimizer."""
    scores, labels = [], []
    for inputs, targets in batches:
        scores.append(trainer.forward(inputs, banks=banks, head_bits=head_bits).head.scores)
        labels.append(np.asarray(targets, dtype=np.intp))
    if not scores:
        raise ValueError("evaluation requires at least one batch")
    return evaluate_scores(np.concatenate(scores), np.concatenate(labels))


def _binary_entropy(values):
    probability = values.mean(axis=0)
    term = np.zeros_like(probability)
    mixed = (probability > 0) & (probability < 1)
    p = probability[mixed]
    term[mixed] = -p * np.log2(p) - (1 - p) * np.log2(1 - p)
    return float(term.mean())


def _unary_functions(bits):
    words = bits[..., 0].astype(np.uint8) + 2 * bits[..., 1].astype(np.uint8)
    frequencies = np.bincount(words.ravel(), minlength=4)
    return dict(zip(("constant_zero", "negation", "identity", "constant_one"), map(int, frequencies), strict=True))


def _unary_visitation(features, consumers):
    ones = features.sum(axis=0)
    addresses = np.concatenate((ones, len(features) - ones))
    occupied = addresses > 0
    return {
        "available_entries": int(consumers * len(addresses)),
        "observed_entries": int(consumers * np.count_nonzero(occupied)),
        "mean_visits_per_observed_entry": float(addresses[occupied].mean()),
        "total_entry_observations": int(consumers * addresses.sum()),
    }


def _table_metrics(bank, frozen, reference):
    table = bank.activation
    rows = table.shape[0]
    addresses = table.shape[1]
    indices = frozen.counts + addresses * np.arange(rows)
    occurrences = np.bincount(indices.ravel(), minlength=rows * addresses).reshape(rows, addresses)
    visited = occurrences > 0
    positive = occurrences * table
    negative = occurrences - positive
    prefix_positive = np.pad(np.cumsum(positive, axis=1), ((0, 0), (1, 0)))
    prefix_negative = np.pad(np.cumsum(negative, axis=1), ((0, 0), (1, 0)))
    upward_cost = prefix_positive + prefix_negative[:, -1:] - prefix_negative
    downward_cost = prefix_negative + prefix_positive[:, -1:] - prefix_positive
    closest_upward = upward_cost.min(axis=1)
    closest_either = np.minimum(closest_upward, downward_cost.min(axis=1))
    adjacent = (frozen.d0 != 0) | (frozen.d1 != 0)
    mixer_active = (bank.mixer[..., 0] != bank.mixer[..., 1])
    output_balance = frozen.outputs.mean(axis=0)
    results = {
        "width": rows,
        "within_receiver_count_sd": _statistics(frozen.counts.std(axis=0)),
        "count_range_observed": [int(frozen.counts.min()), int(frozen.counts.max())],
        "addresses_visited": int(visited.sum()),
        "available_addresses": int(visited.size),
        "mean_visited_addresses_per_receiver": float(visited.sum(axis=1).mean()),
        "address_visit_frequency": _statistics(occurrences[visited]),
        "upward_threshold_disagreement": float(closest_upward.sum() / frozen.outputs.size),
        "either_direction_threshold_disagreement": float(closest_either.sum() / frozen.outputs.size),
        "receivers_beyond_either_threshold_on_visited_addresses": int(np.count_nonzero(closest_either)),
        "transition_density": float((table[:, 1:] != table[:, :-1]).mean()),
        "adjacent_sensitive_receptor_examples": int(np.count_nonzero(adjacent)),
        "adjacent_sensitive_fraction": float(adjacent.mean()),
        "output_balance": _statistics(output_balance),
        "mean_feature_entropy_bits": _binary_entropy(frozen.outputs),
        "constant_receivers": int(((output_balance == 0) | (output_balance == 1)).sum()),
        "near_constant_receivers": int(((output_balance <= 0.01) | (output_balance >= 0.99)).sum()),
        "distinct_representations": int(np.unique(frozen.outputs, axis=0).shape[0]),
        "nonconstant_unary_contributions": int(mixer_active.sum()),
        "mixer_unary_functions": _unary_functions(bank.mixer),
        "mixer_address_visits": _unary_visitation(frozen.inputs, rows),
        "receiving_total_address_observations": int(occurrences.sum()),
    }
    if reference is not None:
        initially_active = (reference.mixer[..., 0] != reference.mixer[..., 1])
        table_changed = table != reference.activation
        results.update({
            "new_unary_dependencies": int((mixer_active & ~initially_active).sum()),
            "removed_unary_dependencies": int((initially_active & ~mixer_active).sum()),
            "changed_mixer_entries": int(np.count_nonzero(bank.mixer != reference.mixer)),
            "changed_receiving_entries": int(table_changed.sum()),
            "changed_visited_receiving_entries": int((table_changed & visited).sum()),
        })
    return results


def representation(trainer, batch, *, reference_banks=None):
    """Measure exact receptive-address occupancy and learned Boolean responses."""
    inputs, _ = batch
    frozen = trainer.forward(inputs)
    references = [None] * len(trainer.banks) if reference_banks is None else reference_banks
    return {
        "examples": len(inputs),
        "banks": [_table_metrics(bank, trace, reference) for bank, trace, reference in zip(
            trainer.banks, frozen.banks, references, strict=True
        )],
        "head_unary_functions_by_class": [_unary_functions(population) for population in trainer.head_bits.reshape(
            frozen.head.scores.shape[1], -1, 2
        )],
        "head_address_visits": _unary_visitation(frozen.head.features, frozen.head.scores.shape[1]),
    }


def _by_correctness(values, correct):
    magnitude = np.abs(values)
    result = {
        "mean_absolute": float(magnitude.mean()),
        "maximum_absolute": float(magnitude.max()),
        "nonzero_fraction": float((values != 0).mean()),
        "positive_fraction": float((values > 0).mean()),
        "negative_fraction": float((values < 0).mean()),
    }
    for name, select in (("correct", correct), ("incorrect", ~correct)):
        if select.any():
            sliced = values[select]
            result[f"mean_absolute_{name}"] = float(np.abs(sliced).mean())
            result[f"nonzero_fraction_{name}"] = float((sliced != 0).mean())
    return result


def _agreement(first, second):
    first, second = first.ravel(), second.ravel()
    informative = (first != 0) & (second != 0)
    result = {
        "examples": len(first),
        "jointly_nonzero": int(informative.sum()),
        "other_only": int(np.count_nonzero((first == 0) & (second != 0))),
        "first_only": int(np.count_nonzero((first != 0) & (second == 0))),
        "sign_agreement": float((np.signbit(first[informative]) == np.signbit(second[informative])).mean())
        if informative.any() else None,
        "pearson": None,
    }
    if np.ptp(first) and np.ptp(second):
        result["pearson"] = float(np.corrcoef(first, second)[0, 1])
    return result


def _oracle_loss(scores, labels, objective):
    """Independent FP64 diagnostic with separate true-class and rival terms."""
    rows = np.arange(len(scores))
    true_scores = scores[rows, labels]
    if objective == "count":
        a = true_scores + 1
        return np.log1p((scores.sum(axis=1) + scores.shape[1] - a) / a)
    centered = (scores - true_scores[:, None]).astype(np.float64)
    centered[rows, labels] = -np.inf
    mx = centered.max(axis=1)
    shifted = np.exp(centered - mx[:, None]).sum(axis=1)
    return np.logaddexp(0, mx + np.log(shifted))


def _exact_lower_feature(trainer, frozen, labels, bank_index, objective, feature_count=8):
    outputs = frozen.banks[bank_index].outputs
    probe = np.linspace(0, outputs.shape[1] - 1, min(feature_count, outputs.shape[1]), dtype=int)
    sample = min(len(outputs), 32)
    source = outputs[:sample]
    labels = labels[:sample]
    exact = []
    for feature in probe:
        off = source.copy()
        off[:, feature] = 0
        on = source.copy()
        on[:, feature] = 1
        off_scores = trainer.forward(off, banks=trainer.banks[bank_index + 1:]).head.scores
        on_scores = trainer.forward(on, banks=trainer.banks[bank_index + 1:]).head.scores
        exact.append(_oracle_loss(off_scores, labels, objective) - _oracle_loss(on_scores, labels, objective))
    return sample, probe, np.stack(exact, axis=1)


def _backward_chain(frozen, terminal, mode):
    result = [terminal]
    for consumer in reversed(frozen.banks[1:]):
        raw, mass = dense_backward(consumer, result[-1])
        if mode == "sensitive":
            next_credit = fit_credit(raw, mass)
        elif mode == "fanout":
            next_credit = raw / np.float32(consumer.outputs.shape[1])
        else:
            next_credit = raw
        result.append(next_credit)
    return tuple(reversed(result))


def probe_objectives(trainer, batch):
    """Compare supervision and backward rules on one frozen executable."""
    inputs, labels = batch
    labels = np.asarray(labels, dtype=np.intp)
    frozen = trainer.forward(inputs)
    scores = frozen.head.scores
    correct = scores.argmax(axis=1) == labels
    votes = frozen.head.votes.reshape(len(inputs), scores.shape[1], -1)
    credit_by_objective, first, features = {}, {}, {}
    for objective in ("raw", "count"):
        direct = trainer.head.direct(frozen.head, labels, objective=objective)
        terminal = trainer.head.backward(frozen.head, direct)
        contribution = np.where(votes, direct.one[..., None], direct.zero[..., None])
        first[objective] = contribution
        features[objective] = terminal
        by_mode = {mode: _backward_chain(frozen, terminal, mode) for mode in ("sensitive", "fanout", "additive")}
        backward = []
        factor = 1
        for i in reversed(range(len(frozen.banks))):
            if i < len(frozen.banks) - 1:
                factor *= frozen.banks[i + 1].outputs.shape[1]
            sample, selected, exact = _exact_lower_feature(trainer, frozen, labels, i, objective)
            ordinal = {
                "bank": i + 1,
                "raw_over_fixed_factor": factor,
                "scale_relation_max_absolute_error": float(np.max(np.abs(
                    by_mode["additive"][i] - np.float32(factor) * by_mode["fanout"][i]
                ))),
                "modes": {},
            }
            if i < len(frozen.banks) - 1:
                consumer = frozen.banks[i + 1]
                downstream = by_mode["fanout"][i + 1]
                r, sensitive = dense_backward(consumer, downstream)
                ordinal.update({
                    "fraction_with_sensitive_consumer": float((sensitive > 0).mean()),
                    "mean_sensitive_consumers": float(sensitive.mean()),
                    "fraction_sensitive_but_zero_sum": float(((sensitive > 0) & (r == 0)).mean()),
                })
            for mode, wishes in by_mode.items():
                reflected = wishes[i][:sample, selected]
                ordinal["modes"][mode] = {
                    "credit": _by_correctness(wishes[i], correct),
                    "independent_intervention_agreement": _agreement(reflected, exact),
                    "mean_absolute_error_to_independent_intervention": float(np.abs(reflected - exact).mean()),
                }
            backward.append(ordinal)
        credit_by_objective[objective] = {
            "all_contributions": _by_correctness(contribution, correct),
            "true_class_contributions": _by_correctness(contribution[np.arange(len(labels)), labels], correct),
            "rival_contributions": _by_correctness(
                contribution[~np.eye(scores.shape[1], dtype=np.bool_)[labels]].reshape(len(labels), -1), correct,
            ),
            "terminal_features": _by_correctness(terminal, correct),
            "backward": list(reversed(backward)),
        }
    return {
        "score_metrics": evaluate_scores(scores, labels),
        "credit": credit_by_objective,
        "objective_contribution_agreement": _agreement(first["count"], first["raw"]),
        "objective_terminal_agreement": _agreement(features["count"], features["raw"]),
    }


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


def restore_identity(trainer, initial_model, batches):
    """Restore the initial identity second bank for a read-only paired evaluation."""
    from lcl.learner import ArrayTrainer

    if len(trainer.banks) != 2:
        raise ValueError("identity restoration requires the two-bank configuration")
    batches = tuple(batches)
    initial = ArrayTrainer(initial_model)
    identity = initial.banks[1]
    original = trainer.banks[1]
    width = identity.mixer.shape[0]
    if identity.mixer.shape[1] != width:
        raise ValueError("the supplied initial second bank does not have identity dimensions")
    matching = np.eye(width, dtype=np.bool_)
    off_diagonal = (identity.mixer[..., 0] != identity.mixer[..., 1]) & ~matching
    locations = np.arange(width)
    off = identity.mixer[..., 0].sum(axis=1, dtype=np.intp)
    change = identity.mixer[locations, locations, 1].astype(np.intp) - identity.mixer[locations, locations, 0]
    if off_diagonal.any() or identity.activation[locations, off].any() or not identity.activation[
        locations, off + change
    ].all():
        raise ValueError("the supplied initial second bank does not execute as identity")
    paired = evaluate(trainer, batches)
    restored = evaluate(trainer, batches, banks=(trainer.banks[0], identity))
    return {
        "fitted": paired,
        "restored_initial_identity": restored,
        "accuracy_drop": paired["accuracy"] - restored["accuracy"],
        "count_ce_increase": restored["count_ce"] - paired["count_ce"],
        "raw_ce_increase": restored["raw_ce"] - paired["raw_ce"],
        "bank2_mixer_edits_relative_to_identity": int(np.count_nonzero(original.mixer != identity.mixer)),
        "bank2_receiving_edits_relative_to_identity": int(np.count_nonzero(original.activation != identity.activation)),
    }
