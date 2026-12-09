"""Measure controlled duplicate directions and numerical target resolution."""

import argparse
from pathlib import Path

import numpy as np

from .io import write_report
from .step122_checkpoint import load_checkpoint
from .step125_replay import freeze_proposal
from .step126_geometry import Interventions, duplicate_model, total_variation
from .step126_learning import evaluate, trainer_for
from .step126_tasks import WIDTHS, initial_model, tasks


_TOLERANCE = 1e-12


def numerical_floor(task, width):
    """Relaxed attainable score lattice with independent scores for each input code."""
    _, codes = np.unique(task.inputs, axis=0, return_inverse=True)
    counts = np.bincount(codes)
    values = task.targets[:, 1]
    means = np.bincount(codes, weights=values) / counts
    votes = np.arange(width + 1)
    positive = votes[:, None] + 1
    lattice = np.unique(positive / (positive + votes[None, :] + 1))
    losses = -means[:, None] * np.log(lattice) - (1 - means[:, None]) * np.log1p(-lattice)
    best = lattice[losses.argmin(axis=1)]
    def entropy(p):
        h = np.zeros_like(p)
        interior = (p > 0) & (p < 1)
        q = p[interior]
        h[interior] = -q * np.log(q) - (1 - q) * np.log1p(-q)
        return h
    chosen = best[codes]
    error = chosen - values
    unconstrained = means[codes]
    lower_encoding = float(entropy(unconstrained).mean())
    lower_lattice = float(losses.min(axis=1) @ counts / len(values))
    target_entropy = float(entropy(values).mean())
    return {
        "width": width, "encoded_levels": len(counts), "examples_per_level": counts.tolist(),
        "distinct_per_code_attainable_probabilities": len(lattice),
        "probability_range": [float(lattice[0]), float(lattice[-1])],
        "target_entropy": target_entropy, "encoding_only_minimum_ce": lower_encoding,
        "encoding_only_excess_ce": lower_encoding - target_entropy,
        "encoding_and_lattice_minimum_ce": lower_lattice,
        "score_lattice_ce_penalty": lower_lattice - lower_encoding,
        "encoding_and_lattice_excess_ce": lower_lattice - target_entropy,
        "ce_minimizer_mae": float(np.abs(error).mean()),
        "ce_minimizer_rmse": float(np.sqrt(np.square(error).mean())),
        "ce_minimizer_max_absolute_error": float(np.abs(error).max()),
        "encoding_only_minimum_rmse": float(np.sqrt(np.mean(np.square(unconstrained - values)))),
        "per_code_ce_optimal_probability": best.tolist(),
    }


def _duplicate_addresses(base, factor, key):
    family, flat = key
    if family == "head":
        unit, address = divmod(flat, 2)
        cls, unit = divmod(unit, base.width)
        start = (cls * base.width + unit) * factor
        return [(family, (start + copy) * 2 + address) for copy in range(factor)]
    entries = base.bits[family].size // base.width
    unit, address = divmod(flat, entries)
    return [(family, (unit * factor + copy) * entries + address) for copy in range(factor)]


def _reference_groups(base):
    """Choose early-indexed profitable and neutral representatives for each family."""
    gains = -base.loss_jacobian.mean(axis=0)
    move = total_variation(0, base.probability_jacobian).mean(axis=0)
    groups = []
    for columns in base.family_slices.values():
        region = np.arange(columns.start, columns.stop)
        for mask in (gains > _TOLERANCE, gains < -_TOLERANCE, move <= _TOLERANCE):
            chosen = region[mask[region]][:2]
            groups.extend(int(index) for index in chosen)
    return groups


def _audit(model, task, base, factor, groups):
    trainer = trainer_for(duplicate_model(model, factor), threshold=2)
    assay = Interventions(trainer, task.inputs, task.targets)
    if not np.array_equal(assay.scores, factor * base.scores):
        raise AssertionError("the controlled duplicate must multiply exact scores")
    if not np.array_equal(assay.scores.argmax(axis=-1), base.scores.argmax(axis=-1)):
        raise AssertionError("replication changed the class ranking")
    coordinates = [_duplicate_addresses(base, factor, key) for key in base.parameters]
    indices = np.array([[assay.index[key] for key in group] for group in coordinates])
    scores = assay.score_jacobian[:, indices]
    if not np.all(scores == base.score_jacobian[:, :, None, :]):
        raise AssertionError("replica score Jacobians disagree with the exact base directions")
    one_copy = indices[:, 0]
    variation = total_variation(0, assay.probability_jacobian[:, one_copy])
    gains = -assay.loss_jacobian[:, one_copy].mean(axis=0)
    active = variation.max(axis=0) > _TOLERANCE
    proposed = freeze_proposal(trainer, (task.inputs, task.targets))
    eligible = np.concatenate([proposed[name].eligible.ravel() for name in assay.family_slices])
    sibling_eligibility = eligible[indices]
    if not np.all(sibling_eligibility == sibling_eligibility[:, :1]):
        raise AssertionError("identical copies with fresh states received different eligibility")
    selected = tuple(key for key, accepted in zip(assay.parameters, eligible, strict=True) if accepted)
    candidate = assay.apply(selected)
    proposal_sum = float(-assay.loss_jacobian[:, eligible].mean(axis=0).sum())
    proposal_actual = float((assay.loss - candidate.loss).mean())
    rows = []
    for index in groups:
        keys = coordinates[index]
        outcome = assay.apply(keys)
        if not np.array_equal(outcome.scores, assay.scores + factor * base.score_jacobian[:, index]):
            raise AssertionError("joint replica changes do not agree with copied score effects")
        rows.append({
            "base_entry": base.parameters[index],
            "one_copy_tv": float(variation[:, index].mean()),
            "all_copies_tv": float(total_variation(assay.probabilities, outcome.probabilities).mean()),
            "one_copy_gain": float(gains[index]),
            "isolated_gain_sum": float(factor * gains[index]),
            "joint_gain": float((assay.loss - outcome.loss).mean()),
            "copies_eligible": int(sibling_eligibility[index].sum()),
        })
    summary = assay.summary()
    return {
        "factor": factor, "width": assay.width, "parameter_count": len(assay.parameters),
        "class_score_scaling_verified": True, "replica_score_jacobian_equality_verified": True,
        "baseline": evaluate(assay.scores, task.targets),
        "base_to_replica_probability_tv": float(total_variation(base.probabilities, assay.probabilities).mean()),
        "active_directions_per_base": int(active.sum()),
        "active_one_copy_mean_tv": float(variation[:, active].mean()) if active.any() else 0.0,
        "median_positive_one_copy_mean_tv": float(np.median(variation[:, gains > _TOLERANCE].mean(axis=0)))
        if (gains > _TOLERANCE).any() else None,
        "eligible": int(eligible.sum()),
        "aligned_replica_groups": int(np.all(sibling_eligibility == sibling_eligibility[:, :1], axis=1).sum()),
        "frozen_proposal": {"actual_gain": proposal_actual, "isolated_gain_sum": proposal_sum,
                            "interaction_gain": proposal_actual - proposal_sum,
                            "probability_tv": float(total_variation(assay.probabilities, candidate.probabilities).mean())},
        "representative_replicated_edits": rows,
        "all_entry_geometry": summary,
    }


def _panel(label, model, task):
    base = Interventions(trainer_for(model, threshold=2), task.inputs, task.targets)
    factors = [width // base.width for width in WIDTHS if width >= base.width and width % base.width == 0]
    groups = _reference_groups(base)
    return {"label": label, "task": task.name, "base_width": base.width,
            "replicas": [_audit(model, task, base, factor, groups) for factor in factors]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--learned", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    suite = tasks()
    task = suite["teacher"]
    known = _panel("constructive-teacher", task.teacher, task)
    random = _panel("paired-random-prefix", initial_model(task, 8, 42), task)
    report = {
        "panels": [known, random],
        "continuous_floors": {name: [numerical_floor(suite[name], width) for width in WIDTHS]
                              for name in ("triangle", "sinusoid")},
    }
    if args.learned is not None:
        saved = load_checkpoint(args.learned)
        report["panels"].append({"source_checkpoint": str(args.learned), **_panel("learned-teacher", saved.model, task)})
    write_report(args.output, report)


if __name__ == "__main__":
    main()
