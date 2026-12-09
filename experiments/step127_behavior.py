"""Exact score modules, behavioral compatibility, and frozen Step 12.7 assays."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np

from .io import write_report
from .step122_checkpoint import load_checkpoint
from .step123_diagnostics import _adaptation_fingerprint
from .step126_geometry import Interventions, probability
from .step126_landscape import _proposal
from .step126_learning import Condition, partition, run, schedule, trainer_for
from .step126_tasks import tasks


_EPS = 1e-12
_HEAD = "head"
_MIXER = "bank0.mixer"
_RECEIVING = "bank0.receiving"


def module_votes(features, head_bits):
    """Return the actual integer vote of each example, module, and class."""
    features = np.asarray(features, dtype=np.intp)
    width = features.shape[1]
    entries = np.asarray(head_bits).reshape(-1, width, 2)
    return np.take_along_axis(entries.transpose(1, 0, 2)[None], features[:, :, None, None], axis=-1)[..., 0]


def behavioral_wish(geometry):
    """Return L(feature=0) minus L(feature=1) in each frozen classifier context."""
    head = geometry.executable[1].reshape(geometry.nclasses, geometry.width, 2)
    shifted = geometry.scores[:, None, :] - module_votes(geometry.hidden, geometry.executable[1])
    zero, one = (shifted + head[:, :, bit].T[None] for bit in (0, 1))
    return geometry.loss_changes(zero - geometry.scores[:, None]) - geometry.loss_changes(one - geometry.scores[:, None])


def module_displacements(geometry, keys):
    """Execute changed mixers, receivers, and head tables in their local modules."""
    keys = tuple(keys)
    indices = [geometry.index[key] for key in keys]
    if len(set(indices)) != len(indices):
        raise ValueError("Each changed bit must appear once.")
    modules = np.unique(geometry.units[indices])
    if not len(modules):
        return modules, np.empty((len(geometry.inputs), 0, geometry.nclasses), dtype=np.int64)
    local = {unit: i for i, unit in enumerate(modules)}
    bank = geometry.executable[0][0]
    mix = bank.mixer[modules].copy()
    activation = bank.activation[modules].copy()
    head = geometry.executable[1].reshape(geometry.nclasses, geometry.width, 2)[:, modules].copy()
    for (family, index), column in zip(keys, indices, strict=True):
        unit = local[geometry.units[column]]
        if family == _MIXER:
            source, address = divmod(index % (2 * geometry.fan_in), 2)
            mix[unit, source, address] ^= 1
        elif family == _RECEIVING:
            activation[unit, index % (geometry.fan_in + 1)] ^= 1
        else:
            head[index // (2 * geometry.width), unit, index % 2] ^= 1
    counts = mix[..., 0].sum(axis=1, dtype=np.int64) + geometry.inputs.astype(np.int64) @ (
        mix[..., 1].astype(np.int64) - mix[..., 0].astype(np.int64)).T
    features = activation[np.arange(len(modules))[None], counts]
    before = module_votes(geometry.hidden, geometry.executable[1])[:, modules]
    return modules, module_votes(features, head).astype(np.int64) - before


def hard_numerators(scores, labels, displacement):
    """Exact integer signs of true-probability changes, including ties."""
    scores, labels, displacement = map(np.asarray, (scores, labels, displacement))
    shape = (len(scores),) + (1,) * (displacement.ndim - 2)
    a = (scores[np.arange(len(scores)), labels] + 1).reshape(shape)
    addressed = np.broadcast_to(labels.reshape(shape), displacement.shape[:-1])
    true_change = np.take_along_axis(displacement, addressed[..., None], axis=-1)[..., 0]
    mass = (scores.sum(axis=-1, dtype=np.int64) + scores.shape[-1]).reshape(shape)
    return mass * true_change - a * displacement.sum(axis=-1, dtype=np.int64)


def soft_direction(scores, target, displacement):
    """Tests toward-target and no-crossing inequalities on valid binary scores."""
    mass = scores.sum(axis=1, dtype=np.int64) + 2
    probability_before = (scores[:, 1] + 1) / mass
    sign = np.sign(target - probability_before)
    change_mass = displacement.sum(axis=1, dtype=np.int64)
    numerators = displacement[:, 1] - probability_before * change_mass
    toward = sign * numerators >= -_EPS
    not_crossing = sign * (displacement[:, 1] - target * change_mass) <= sign * (target - probability_before) * mass + _EPS
    at_target = np.abs(target - probability_before) <= _EPS
    toward[at_target] = np.abs(numerators[at_target]) <= _EPS
    not_crossing[at_target] = toward[at_target]
    return toward, not_crossing


def proposal_diagnostics(geometry, keys, *, include_arrays=False, repair_region=None, verify=False):
    """Separate internal score interference, cross-module CE, and prediction correction."""
    keys = tuple(keys)
    columns = [geometry.index[key] for key in keys]
    modules, displacements = module_displacements(geometry, keys)
    joint_delta = displacements.sum(axis=1, dtype=np.int64)
    joint_scores = geometry.scores + joint_delta
    if verify and not np.array_equal(joint_scores, geometry.apply(keys).scores):
        raise AssertionError("Distinct module score displacements did not match live execution.")
    elementary = -geometry.loss_jacobian[:, columns]
    solitary = -geometry.loss_changes(displacements)
    joint = -geometry.loss_changes(joint_delta)
    score_internal = joint_delta - geometry.score_jacobian[:, columns].sum(axis=1, dtype=np.int64)
    conditional = joint[:, None] + geometry.loss_changes(joint_delta[:, None] - displacements)
    p = geometry.probabilities
    candidate = probability(joint_scores)
    isolated_gains, conditional_gains = solitary.mean(axis=0), conditional.mean(axis=0)
    report = {
        "edits": len(keys), "modules": len(modules), "active_modules": int(np.any(displacements != 0, axis=(0, 2)).sum()),
        "internal_multi_edit_modules": sum(v > 1 for v in Counter(geometry.units[columns]).values()),
        "positive_isolated_edits": int((elementary.mean(axis=0) > _EPS).sum()),
        "positive_isolated_modules": int((isolated_gains > _EPS).sum()),
        "harmful_isolated_modules": int((isolated_gains < -_EPS).sum()),
        "modules_nonharmful_on_every_example": int(np.all(solitary >= -_EPS, axis=0).sum()),
        "conditional_harm_after_positive_isolated": int(((isolated_gains > _EPS) & (conditional_gains < -_EPS)).sum()),
        "conditional_benefit_after_harmful_isolated": int(((isolated_gains < -_EPS) & (conditional_gains > _EPS)).sum()),
        "internal_score_interaction_l1": float(np.abs(score_internal).sum(axis=1).mean()),
        "internal_score_interaction_examples": int(np.any(score_internal, axis=1).sum()),
        "elementary_gain_sum": float(elementary.mean(axis=0).sum()),
        "module_gain_sum": float(isolated_gains.sum()),
        "joint_gain": float(joint.mean()),
        "internal_gain_residual": float((solitary.sum(axis=1) - elementary.sum(axis=1)).mean()),
        "cross_module_gain_residual": float((joint - solitary.sum(axis=1)).mean()),
        "positive_gain": float(np.maximum(joint, 0).mean()), "negative_gain": float(np.maximum(-joint, 0).mean()),
        "prediction_tv": float(.5 * np.abs(candidate - p).sum(axis=1).mean()),
        "changed_probability_examples": int(np.any(joint_delta * (geometry.scores.sum(axis=-1) + geometry.nclasses)[:, None]
                                                   != (geometry.scores + 1) * joint_delta.sum(axis=1)[:, None], axis=1).sum()),
    }
    if np.all((geometry.targets == 0) | (geometry.targets == 1)):
        labels = geometry.targets.argmax(axis=1)
        individual = hard_numerators(geometry.scores, labels, displacements)
        combined = hard_numerators(geometry.scores, labels, joint_delta)
        if not np.array_equal(individual.sum(axis=1), combined) or np.any((combined > 0) != (joint > _EPS)):
            raise AssertionError("Integer hard-label compatibility did not match CE.")
        report["hard_compatibility"] = {"joint_examples_positive": int((combined > 0).sum()),
                                        "joint_examples_negative": int((combined < 0).sum()),
                                        "all_modules_nonharmful_examples": int(np.all(individual >= 0, axis=1).sum())}
    if geometry.nclasses == 2 and np.any((geometry.targets != 0) & (geometry.targets != 1)):
        target = geometry.targets[:, 1]
        required = target - p[:, 1]
        correction = candidate[:, 1] - p[:, 1]
        direction = np.sign(required)
        overshot = (np.abs(required) > _EPS) & ((candidate[:, 1] - target) * direction > _EPS)
        harmful = joint < -_EPS
        toward, no_crossing = soft_direction(geometry.scores, target, joint_delta)
        if np.any(toward & no_crossing & harmful):
            raise AssertionError("A non-overshooting movement toward a target increased CE.")
        mass = geometry.scores.sum(axis=1, dtype=np.int64) + 2
        signed_module_corrections = displacements[:, :, 1] - p[:, 1, None] * displacements.sum(axis=2)
        toward_modules = ((signed_module_corrections * direction[:, None]) > _EPS).sum(axis=1)
        single_overshot = ((signed_module_corrections / (mass[:, None] + displacements.sum(axis=2))
                            - required[:, None]) * direction[:, None] > _EPS).any(axis=1)
        report["soft_correction"] = {
            "mean_abs_required": float(np.abs(required).mean()),
            "mean_abs_isolated_module_movement_sum": float((np.abs(signed_module_corrections) /
                                                            (mass[:, None] + displacements.sum(axis=2))).sum(axis=1).mean()),
            "mean_abs_joint": float(np.abs(correction).mean()),
            "target_crossings": int(overshot.sum()),
            "crossings_harmful": int((overshot & harmful).sum()),
            "crossings_beneficial": int((overshot & (joint > _EPS)).sum()),
            "harmful_examples": int(harmful.sum()),
            "harmful_away_without_crossing": int((~overshot & harmful & ~toward).sum()),
            "harmful_crossings_with_multiple_toward_modules": int((overshot & harmful & (toward_modules >= 2)).sum()),
            "harmful_crossings_without_any_individual_module_crossing": int((overshot & harmful & ~single_overshot).sum()),
            "per_domain_loss_increase_from_harmful_crossings": float(np.maximum(-joint, 0)[overshot].sum() / len(joint)),
            "per_domain_loss_increase_from_others": float(np.maximum(-joint, 0)[~overshot].sum() / len(joint)),
        }
        if include_arrays:
            report["soft_correction"].update(required=required.tolist(), actual=correction.tolist(),
                                              isolated_numerators=signed_module_corrections.sum(axis=1).tolist(),
                                              toward_modules=toward_modules.tolist(), overshot=overshot.tolist())
    if repair_region is not None:
        inside = np.asarray(repair_region, bool)
        outside = ~inside
        new_errors = (geometry.scores.argmax(axis=1) == labels) & (joint_scores.argmax(axis=1) != labels)
        report["repair"] = {
            "gain": float(joint[inside].mean()),
            "preservation_tv": float(np.abs(candidate[outside] - p[outside]).sum(axis=1).mean() / 2),
            "preservation_new_errors": int(new_errors[outside].sum()),
            "module_gains_and_preservation_tv": [
                [int(module), float(solitary[inside, i].mean()),
                 float(np.abs(probability(geometry.scores[outside] + displacements[outside, i]) - p[outside])
                       .sum(axis=1).mean() / 2)] for i, module in enumerate(modules)
            ],
        }
    if include_arrays:
        report["by_module"] = [{"module": int(unit), "isolated_gain": float(gain), "conditional_gain": float(together)}
                               for unit, gain, together in zip(modules, isolated_gains, conditional_gains, strict=True)]
        report["per_example"] = {"joint_gain": joint.tolist(), "score_displacement": joint_delta.tolist()}
    return report


def _groups(vectors, positions, observed, units=None):
    groups = defaultdict(list)
    inactive = 0
    for key in positions:
        patch = vectors[observed, key]
        if np.any(patch):
            identity = patch.tobytes() if units is None else (units[key], patch.tobytes())
            groups[identity].append(key)
        else:
            inactive += 1
    return tuple(groups.values()), inactive


def _group_stats(groups, inactive, vectors, observed):
    members = Counter(map(len, groups))
    contextual = sum(len({vectors[observed, key].tobytes() for key in group}) > 1 for group in groups)
    return {"distinct_nonzero": len(groups), "inactive": inactive,
            "repeated_groups": sum(count for size, count in members.items() if size > 1),
            "redundant_members": sum((size - 1) * count for size, count in members.items()),
            "maximum_multiplicity": max(members, default=0), "multiplicity_histogram": dict(sorted(members.items())),
            "classes_that_split_on_full_domain": int(contextual)}


def _contextual_witness(geometry, group, observed, *, feature):
    """Find a third local bit that separates two otherwise equivalent edits."""
    left, right = group[:2]
    first, second = geometry.parameters[left], geometry.parameters[right]
    units = geometry.units[[left, right]]
    candidates = np.flatnonzero(np.isin(geometry.units, units))
    for index in candidates:
        if index in group:
            continue
        context = geometry.parameters[index]
        a, b = (geometry.apply((context, key)) for key in (first, second))
        if feature:
            changed = a.hidden[observed, units[0]] != b.hidden[observed, units[0]]
        else:
            changed = np.any(a.scores[observed] != b.scores[observed], axis=1)
        if changed.any():
            prior = geometry.apply((context,))
            observed_scores = a.scores[observed], b.scores[observed]
            return {"context": context, "compared_representatives": [first, second],
                    "observed_examples_now_distinct": int(changed.sum()),
                    "full_domain_scores_differ": int(np.any(a.scores != b.scores, axis=1).sum()),
                    "observed_l1_score_gap": float(np.abs(observed_scores[0] - observed_scores[1]).sum(axis=1).mean()),
                    "left_conditional_gain": float((prior.loss[observed] - a.loss[observed]).mean()),
                    "right_conditional_gain": float((prior.loss[observed] - b.loss[observed]).mean())}
    return None


def equivalence(geometry, keys, observed=None, *, sample_groups=4):
    """Group exactly equal current feature and score displacements before any commit."""
    observed = slice(None) if observed is None else observed
    keys = tuple(keys)
    columns = [geometry.index[key] for key in keys]
    body = [index for key, index in zip(keys, columns, strict=True) if key[0] != _HEAD]
    feature, inactive_features = _groups(geometry.hidden_delta, body, observed, geometry.units)
    score, inactive_scores = _groups(geometry.score_jacobian, columns, observed)
    full_feature, full_inactive_features = _groups(geometry.hidden_delta, body, slice(None), geometry.units)
    full_score, full_inactive_scores = _groups(geometry.score_jacobian, columns, slice(None))
    examples = []
    for kind, groups in (("feature", feature), ("score", score)):
        ranked = sorted((group for group in groups if len(group) > 1), key=lambda group: (-len(group), group[0]))
        for group in ranked[:sample_groups]:
            edits = [geometry.parameters[index] for index in group]
            first = proposal_diagnostics(geometry, edits[:1])
            together = proposal_diagnostics(geometry, edits)
            examples.append({"kind": kind, "keys": edits, "one_gain": first["joint_gain"], "all_gain": together["joint_gain"],
                             "one_tv": first["prediction_tv"], "all_tv": together["prediction_tv"],
                             "all_internal_gain_residual": together["internal_gain_residual"],
                             "all_cross_gain_residual": together["cross_module_gain_residual"],
                             "contextual_witness": _contextual_witness(geometry, group, observed, feature=kind == "feature")})
    return {
        "entries": len(keys),
        "observed_feature_within_module": _group_stats(feature, inactive_features, geometry.hidden_delta, slice(None)),
        "observed_score": _group_stats(score, inactive_scores, geometry.score_jacobian, slice(None)),
        "full_feature_within_module": _group_stats(full_feature, full_inactive_features, geometry.hidden_delta, slice(None)),
        "full_score": _group_stats(full_score, full_inactive_scores, geometry.score_jacobian, slice(None)),
        "observed_feature_inactive_but_full_active": int(sum(not np.any(geometry.hidden_delta[observed, c])
                                                             and np.any(geometry.hidden_delta[:, c]) for c in body)),
        "observed_score_inactive_but_full_active": int(sum(not np.any(geometry.score_jacobian[observed, c])
                                                           and np.any(geometry.score_jacobian[:, c]) for c in columns)),
        "one_versus_all": examples,
    }


def _summary(values):
    values = np.asarray(values, dtype=np.float64)
    if not values.size:
        return None
    return {"mean": float(values.mean()), "median": float(np.median(values)),
            "min": float(values.min()), "max": float(values.max())}


def _cosine(left, right):
    length = np.linalg.norm(left) * np.linalg.norm(right)
    return None if length <= _EPS else float(np.clip(np.vdot(left, right) / length, -1, 1))


def modularity(geometry, *, repair_region=None, rng=None):
    """Compare local refinement, representative score overlap, and conditional CE."""
    rng = rng if rng is not None else np.random.default_rng(127)
    votes = module_votes(geometry.hidden, geometry.executable[1])
    if not np.array_equal(votes.sum(axis=1), geometry.scores):
        raise AssertionError("The classifier score did not equal its module votes.")
    representative, available, localities = [], [], []
    gains = -geometry.loss_jacobian.mean(axis=0)
    active_examples = np.any(geometry.score_jacobian != 0, axis=-1)
    for unit in range(geometry.width):
        indices = np.flatnonzero(geometry.units == unit)
        helpful = indices[gains[indices] > _EPS]
        available.append(int(len(helpful)))
        if len(helpful):
            index = int(helpful[np.argmax(gains[helpful])])
            representative.append(index)
            localities.append(float(active_examples[:, index].mean()))
    pairs = [(int(a), int(b)) for i, a in enumerate(representative) for b in representative[i + 1:]]
    if len(pairs) > 160:
        pairs = [pairs[i] for i in rng.choice(len(pairs), 160, replace=False)]
    corrs, crosses, changes = [], [], []
    pairs_info = []
    for a, b in pairs:
        left, right = (geometry.score_jacobian[:, i].astype(np.int64) for i in (a, b))
        mixed = geometry.loss_changes(left + right) - geometry.loss_jacobian[:, a] - geometry.loss_jacobian[:, b]
        cos = _cosine(left, right)
        if cos is not None:
            corrs.append(cos)
        crosses.append(float(np.abs(mixed).mean()))
        right_conditional = float(gains[b] - mixed.mean())
        changes.append(right_conditional)
        pairs_info.append({"left": geometry.parameters[a], "right": geometry.parameters[b], "score_cosine": cos,
                           "example_overlap": int((active_examples[:, a] & active_examples[:, b]).sum()),
                           "loss_curvature_mean": float(mixed.mean()), "loss_curvature_mean_abs": crosses[-1],
                           "right_isolated_gain": float(gains[b]), "right_conditional_gain": right_conditional})
    head_varies = np.any(geometry.coefficients != 0, axis=0)
    output_varies = np.any(np.ptp(votes, axis=0) != 0, axis=1)
    representatives = tuple(geometry.parameters[i] for i in representative)
    return {
        "width": geometry.width, "used_by_variable_output_table": int(head_varies.sum()),
        "actively_variable_votes": int(output_varies.sum()),
        "modules_casting_some_votes": int(np.any(votes, axis=(0, 2)).sum()),
        "modules_with_useful_single_bit_refinements": len(representative),
        "per_module_useful_bit_count": available,
        "representative_active_example_fraction": _summary(localities),
        "cross_module_representative_score_cosine": _summary(corrs),
        "cross_module_mean_abs_curvature": _summary(crosses),
        "score_direction_categories": {
            "identical": sum(row["score_cosine"] is not None and row["score_cosine"] >= 1 - _EPS
                             and np.array_equal(geometry.score_jacobian[:, a], geometry.score_jacobian[:, b])
                             for row, (a, b) in zip(pairs_info, pairs, strict=True)),
            "similar_at_least_0_8": sum(cosine >= 0.8 for cosine in corrs),
            "opposed_at_most_minus_0_8": sum(cosine <= -0.8 for cosine in corrs),
            "positive_mean_gain_complementarity": sum(row["loss_curvature_mean"] < -_EPS for row in pairs_info),
        },
        "sampled_cross_module_pairs": pairs_info,
        "conditional_harmful_right_edits_in_sample": int((np.asarray(changes) < -_EPS).sum()),
        "best_representatives_joint": proposal_diagnostics(geometry, representatives, repair_region=repair_region, verify=True),
    }


def _read(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def _open(path, task):
    saved = load_checkpoint(path)
    learner = trainer_for(saved.model, saved.configuration["threshold"], state=saved.state, adaptation=saved.adaptation)
    return saved, Interventions(learner, task.inputs, task.targets)


def _model_mask(geometry, update):
    return tuple(key for key in geometry.parameters if update.entries[key[0]].accepted.flat[key[1]])


def _packed_mask_digest(update):
    digest = sha256()
    for fit in update.entries.values():
        digest.update(np.packbits(fit.accepted, axis=None, bitorder="little").tobytes())
    return digest.hexdigest()


def _count_matched_controls(geometry, keys, *, seed):
    """Compare the exact module choice with same-cardinality subsets of supported bits."""
    gains = -geometry.loss_jacobian.mean(axis=0)
    best = {}
    for key in keys:
        index = geometry.index[key]
        unit = geometry.units[index]
        if gains[index] > _EPS and (unit not in best or gains[best[unit]] < gains[index] - _EPS):
            best[unit] = index
    representative = tuple(geometry.parameters[index] for index in best.values())
    if not representative:
        return None
    proposal = proposal_diagnostics(geometry, representative)
    fallback = proposal["joint_gain"] <= _EPS
    accepted = (geometry.parameters[max(best.values(), key=lambda i: (gains[i], -i))],) if fallback else representative
    generator = np.random.default_rng(seed)
    ranks = {len(representative), len(accepted)}
    random = {}
    for count in sorted(ranks):
        rows = [proposal_diagnostics(geometry, [keys[int(i)] for i in generator.choice(len(keys), count, replace=False)])
                for _ in range(24)]
        random[str(count)] = {"draws": len(rows), "positive": sum(row["joint_gain"] > _EPS for row in rows),
                              "gains": _summary([row["joint_gain"] for row in rows]),
                              "mean_tv": _summary([row["prediction_tv"] for row in rows])}
    return {"representatives": representative, "pure_composition_gain": proposal["joint_gain"], "fallback": fallback,
            "accepted": accepted, "accepted_gain": proposal_diagnostics(geometry, accepted)["joint_gain"],
            "uniform_count_matched_subsets": random}


def recurrence(checkpoints, results, destination, *, steps=8):
    """Reconstruct H=2 from initialization and audit exact recurrent transitions."""
    task = tasks()["triangle"]
    threshold_two = Condition("triangle", 64, 43)
    threshold_four = Condition("triangle", 64, 43, threshold=4)
    original = next(row for row in _read(results / "step126-learning-continuation.json.gz")["runs"]
                    if row["configuration"]["name"] == threshold_two.name)
    original_four_steps = _read(results / "step126-cycle-landscape.json.gz")["cases"]
    captures = {}
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="lcl-step127-reference-") as temporary:
        temp = Path(temporary)
        rebuilt = run(threshold_two, 300, temp, quiet=True)
        for old, new in zip(original["history"], rebuilt["history"], strict=True):
            if old["full"] != new["full"] or any(a["committed_mask_sha256"] != b["committed_mask_sha256"]
                                                for a, b in zip(old["trajectory"], new["trajectory"], strict=True)):
                raise AssertionError("Reconstructed reference diverged from Step 12.6.")
        for exposure in (100, 300):
            name = f"{threshold_two.name}-e{exposure:03d}.npz"
            made, old = (load_checkpoint(folder / name) for folder in (temp, checkpoints))
            old_trainer, made_trainer = (trainer_for(saved.model, 2, state=saved.state, adaptation=saved.adaptation)
                                         for saved in (old, made))
            if (made.model != old.model or made.state != old.state
                    or _adaptation_fingerprint(old_trainer) != _adaptation_fingerprint(made_trainer)):
                raise AssertionError("Reconstructed bits or full optimizer payload differ.")
            capture = destination / name
            copyfile(temp / name, capture)
            captures[exposure] = capture
    records = []
    for case in (threshold_two, threshold_four):
        for exposure in (100, 300):
            path = captures[exposure] if case.threshold == 2 else checkpoints / f"{case.name}-e{exposure:03d}.npz"
            saved, first = _open(path, task)
            learner = first.trainer
            snapshots = [saved.model]
            histories = [_adaptation_fingerprint(learner)]
            changes = []
            previous_keys = set()
            prior_move = None
            reference = next(row for row in original_four_steps
                             if row["checkpoint_exposure"] == exposure and row["threshold"] == case.threshold)
            for number in range(1, steps + 1):
                frozen = Interventions(learner, task.inputs, task.targets)
                before = learner.snapshot(), _adaptation_fingerprint(learner)
                masks = _proposal(learner, (task.inputs, task.targets))[0]
                keys = tuple(key for key in frozen.parameters if masks[key[0]][key[1]])
                details = proposal_diagnostics(frozen, keys, include_arrays=True, verify=True)
                duplicates = equivalence(frozen, keys)
                controls = _count_matched_controls(frozen, keys, seed=(exposure + number) * 127)
                if (learner.snapshot(), _adaptation_fingerprint(learner)) != before:
                    raise AssertionError("A diagnostic published a candidate or changed the historical state.")
                update = learner.step((task.inputs, task.targets))
                actual = _model_mask(frozen, update)
                if keys != actual:
                    raise AssertionError("The frozen proposal did not reproduce the learner.")
                if number <= len(reference["replayed_updates"]):
                    saved_step = reference["replayed_updates"][number - 1]
                    if list(map(list, actual)) != saved_step["selected_keys"] or not np.isclose(
                            details["joint_gain"], saved_step["domain"]["gain"], atol=1e-12, rtol=0):
                        raise AssertionError("The exposed cycle differs from the archived replays.")
                after = learner.snapshot()[0]
                memory = _adaptation_fingerprint(learner)
                return_to_model = [exposure + i for i, prior in enumerate(snapshots) if prior == after]
                return_to_full = [i for i in return_to_model if histories[i - exposure] == memory]
                next_scores = learner.forward(task.inputs).head.scores
                isolation = frozen.apply(keys)
                if not np.array_equal(next_scores, isolation.scores):
                    raise AssertionError("A live transition differed from separate frozen execution.")
                move = probability(next_scores)[:, 1] - frozen.probabilities[:, 1]
                changes.append({
                    "exposure": exposure + number, "mask_sha256": _packed_mask_digest(update),
                    "keys": keys, "consecutive_reversals": len(previous_keys.intersection(keys)),
                    "return_to_executable_as_exposure": return_to_model,
                    "return_to_complete_state_as_exposure": return_to_full,
                    "optimizer_fingerprint": memory,
                    "step_probability_correction_cosine_to_previous": _cosine(move, prior_move) if prior_move is not None else None,
                    "pair_residual_prediction_move_mean_abs": float(np.abs(move + prior_move).mean())
                    if prior_move is not None else None,
                    "before_ce": float(frozen.loss.mean()), "after_ce": float(isolation.loss.mean()),
                    "before_rmse": float(np.sqrt(np.square(frozen.probabilities[:, 1] - task.targets[:, 1]).mean())),
                    "after_rmse": float(np.sqrt(np.square(isolation.probabilities[:, 1] - task.targets[:, 1]).mean())),
                    "proposal": details, "equivalence": duplicates, "matched_count": controls,
                })
                previous_keys, prior_move = set(keys), move
                snapshots.append(after)
                histories.append(memory)
            records.append({"checkpoint": str(path), "start": exposure, "threshold": case.threshold,
                            "initial_optimizer_fingerprint": histories[0], "trajectory": changes})
    return {"task": task.name, "seed": 43, "width": 64, "verified_reference_exposures": 300,
            "checks": ["full_domain_metrics", "committed_mask_digests", "executable_and_optimizer_at_100_and_300",
                       "each_live_transition_matches_its_frozen_replay", "first_four_match_step126_cycle"],
            "cases": records}


def archived_geometry(checkpoints, results):
    """Inspect healthy, plateaued, recurrent, and incomplete-observation programs."""
    cases = []
    lookup = tasks()
    for name, width, seed, threshold, regime, exposure, role in (
        ("teacher", 32, 42, 2, "full", 1, "teacher-early"),
        ("teacher", 32, 42, 2, "full", 20, "teacher-specializing"),
        ("teacher", 32, 42, 2, "full", 100, "teacher-mature"),
        ("teacher", 128, 42, 2, "full", 100, "teacher-wide-mature"),
        ("teacher", 128, 44, 2, "full", 100, "teacher-wide-confirmation"),
        ("teacher", 32, 42, 2, "incomplete", 1, "teacher-incomplete-early"),
        ("teacher", 32, 42, 2, "incomplete", 100, "teacher-incomplete-mature"),
        ("interval", 32, 42, 2, "full", 100, "interval-plateau"),
        ("triangle", 64, 43, 2, "full", 100, "triangle-oscillating"),
        ("triangle", 64, 43, 4, "full", 100, "triangle-stable"),
    ):
        path = checkpoints / f"{name}-w{width}-s{seed}-h{threshold}-{regime}-e{exposure:03d}.npz"
        task = lookup[name]
        _, geometry = _open(path, task)
        observed, withheld = partition(task, regime)
        fitting = schedule(task, regime, exposure + 1)[0]
        mask = _proposal(geometry.trainer, (task.inputs[fitting], task.targets[fitting]))[0]
        selected = tuple(key for key in geometry.parameters if mask[key[0]][key[1]])
        gain = -geometry.loss_jacobian.mean(axis=0)
        useful = tuple(key for key, g in zip(geometry.parameters, gain, strict=True) if g > _EPS)
        prior = geometry.trainer.snapshot(), _adaptation_fingerprint(geometry.trainer)
        cases.append({
            "role": role, "source": str(path), "task": name, "exposure": exposure,
            "fitting_indices": fitting.tolist(), "observed_examples": observed.tolist(), "withheld_examples": withheld.tolist(),
            "selected_equivalence": equivalence(geometry, selected, observed),
            "all_equivalence": equivalence(geometry, geometry.parameters, observed, sample_groups=0),
            "useful_equivalence": equivalence(geometry, useful, observed, sample_groups=2),
            "selected_modules": proposal_diagnostics(geometry, selected, include_arrays=True, verify=True),
            "modularity": modularity(geometry),
        })
        if (geometry.trainer.snapshot(), _adaptation_fingerprint(geometry.trainer)) != prior:
            raise AssertionError("A frozen modularity assay mutated the archived learner.")

    from lcl.architecture import load_model
    complete = lookup["teacher"]
    repairs = _read(results / "step126-repair.json.gz")["runs"]
    for record in repairs[:4]:
        name = record["configuration"]["case"]
        model_path = results / "step126-repairs" / f"{name}-starting.json"
        labels = np.asarray(record["target_labels"], dtype=np.intp)
        region = np.isin(np.arange(len(labels)), record["repair_examples"])
        geometry = Interventions(trainer_for(load_model(model_path), 2), complete.inputs, labels)
        key = tuple(record["constructive_edit"])
        cases.append({
            "role": name, "source": str(model_path), "task": "teacher",
            "constructive_single_bit": proposal_diagnostics(geometry, [key], repair_region=region, verify=True),
            "modularity": modularity(geometry, repair_region=region),
        })
    return {"cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=("recurrence", "geometry"), required=True)
    parser.add_argument("--results", type=Path, default=Path("experiments/results"))
    parser.add_argument("--source-checkpoints", type=Path)
    parser.add_argument("--reference-checkpoints", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checkpoints = args.source_checkpoints or args.results / "step126-checkpoints"
    if args.panel == "recurrence":
        destination = args.reference_checkpoints or args.results / "step127-checkpoints" / "reference"
        data = recurrence(checkpoints, args.results, destination)
    else:
        data = archived_geometry(checkpoints, args.results)
    write_report(args.output, {"panel": args.panel, **data})


if __name__ == "__main__":
    main()
