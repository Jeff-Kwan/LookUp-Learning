"""Read-only finite-intervention landscapes for single-hidden-layer LCL."""

import argparse
from collections import defaultdict, deque
from dataclasses import dataclass
import gzip
from heapq import heappop, heappush
from itertools import combinations, combinations_with_replacement
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np

from lcl.learner import ArrayTrainer

from .io import write_report
from .step122_checkpoint import load_checkpoint


TOLERANCE = 1e-12
FAMILIES = ("bank0.mixer", "bank0.receiving", "head")
SCALES = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)


@dataclass(frozen=True)
class Executions:
    """Complete exact discrete outputs and FP64 objective values by state and example."""

    counts: np.ndarray
    hidden: np.ndarray
    scores: np.ndarray
    probabilities: np.ndarray
    loss: np.ndarray


def _target_rows(targets, examples, classes):
    values = np.asarray(targets)
    if values.ndim == 1 and values.shape == (examples,) and values.dtype.kind in "iu":
        if np.any(values < 0) or np.any(values >= classes):
            raise ValueError("A hard target lies outside the class range.")
        return np.eye(classes, dtype=np.float64)[values]
    if values.shape != (examples, classes):
        raise ValueError("Targets need one hard class or a probability row per example.")
    probabilities = np.asarray(values, dtype=np.float64)
    if (not np.isfinite(probabilities).all() or np.any(probabilities < 0)
            or not np.allclose(probabilities.sum(axis=1), 1, rtol=0, atol=1e-12)):
        raise ValueError("Soft targets must be finite normalized probability distributions.")
    return probabilities


def _entry(index, shape):
    if isinstance(index, (tuple, list)):
        return int(np.ravel_multi_index(index, shape))
    if isinstance(index, (int, np.integer)) and 0 <= index < np.prod(shape):
        return int(index)
    raise ValueError("Parameter address lies outside its family.")


def _tables_and_entries(model, edits):
    if len(model.hidden_widths) != 1 or model.connectivity != "sequential":
        raise ValueError("Step 12.6 landscapes require one ordinary hidden layer.")
    source = ArrayTrainer(model, objective="count")
    bank = source.banks[0]
    tables = dict(zip(FAMILIES, (bank.mixer, bank.activation, source.head_bits), strict=True))
    editable = {"bank0.mixer": bank.mixer_pressure is not None,
                "bank0.receiving": bank.activation_pressure is not None, "head": True}
    if any(name not in editable or not editable[name] for name, _ in edits):
        raise ValueError("An edit is not in an adjustable parameter family.")
    keys = tuple((name, _entry(index, tables[name].shape)) for name, index in edits)
    if len(set(keys)) != len(keys):
        raise ValueError("Each subcube coordinate must denote a distinct parameter.")
    return tables, keys


def evaluate_masks(model, inputs, targets, edits, states):
    """Execute each mask of the listed Boolean edits without altering the model.

    The counterfactuals independently apply the altered unary tables, sum the
    integer counts, evaluate the point receiving tables, and count output
    votes. No Jacobian or finite-order prediction enters the execution.
    """
    states, edits = tuple(states), tuple(edits)
    if not states or any(not isinstance(state, (int, np.integer)) or not 0 <= state < 1 << len(edits)
                         for state in states):
        raise ValueError("Every state must be a valid edit mask.")
    inputs = np.asarray(inputs)
    if (inputs.ndim != 2 or inputs.shape[1] != model.program.n_inputs or len(inputs) == 0
            or not np.all((inputs == 0) | (inputs == 1))):
        raise ValueError("Provide nonempty example rows of Boolean inputs.")
    x = inputs.astype(np.int32)
    target_rows = _target_rows(targets, len(x), model.classes)
    tables, keys = _tables_and_entries(model, edits)
    width, = model.hidden_widths
    state_outputs = []
    for chunk_start in range(0, len(states), 64):
        chunk = states[chunk_start:chunk_start + 64]
        candidate = {name: np.broadcast_to(table, (len(chunk), *table.shape)).copy()
                     for name, table in tables.items()}
        state_tables = {name: array.reshape(len(chunk), -1) for name, array in candidate.items()}
        for bit, (name, address) in enumerate(keys):
            enabled = np.fromiter(((int(state) >> bit) & 1 for state in chunk),
                                  dtype=np.uint8, count=len(chunk))
            state_tables[name][:, address] ^= enabled
        mixer, receiving, head = (candidate[name] for name in FAMILIES)
        difference = mixer[..., 1].astype(np.int32) - mixer[..., 0]
        counts = mixer[..., 0].sum(axis=-1, dtype=np.int32)[:, None, :] + np.einsum("nd,mwd->mnw", x, difference)
        hidden = np.take_along_axis(receiving[:, None, :, :], counts[..., None], axis=-1)[..., 0]
        head = head.reshape(len(chunk), model.classes, width, 2)
        votes = np.take_along_axis(head[:, None], hidden[:, :, None, :, None], axis=-1)[..., 0]
        scores = votes.sum(axis=-1, dtype=np.int32)
        shifted = scores.astype(np.float64) + 1
        probabilities = shifted / shifted.sum(axis=-1, keepdims=True)
        loss = np.log(shifted.sum(axis=-1)) - (target_rows[None] * np.log(shifted)).sum(axis=-1)
        state_outputs.append(Executions(counts, hidden, scores, probabilities, loss))
    return Executions(*(np.concatenate([getattr(row, field) for row in state_outputs], axis=0)
                        for field in Executions.__dataclass_fields__))


def _frontier(displacement, gain, keys):
    """Pareto gains in an explicitly enumerated input neighborhood."""
    displacement, gain = np.asarray(displacement), np.asarray(gain)
    order = np.lexsort((-gain, displacement))
    frontier = []
    best = -np.inf
    for index in order:
        if gain[index] > best + TOLERANCE:
            best = float(gain[index])
            frontier.append({"candidate": keys[index], "displacement": float(displacement[index]), "gain": best})
    bands = []
    for scale in SCALES:
        inside = displacement <= scale
        count = np.count_nonzero(inside & (gain > TOLERANCE))
        bands.append({"max_displacement": scale, "total": int(inside.sum()), "beneficial": int(count),
                      "beneficial_fraction": float(count / len(keys)) if len(keys) else 0.0})
    return {"candidates": len(keys), "points": frontier, "cumulative_scales": bands}


def _neighbors(mask, dimension):
    return (mask ^ (1 << k) for k in range(dimension))


def _reachable(losses, dimension, strict):
    predecessor = {0: None}
    queue = deque([0])
    while queue:
        state = queue.popleft()
        for other in _neighbors(state, dimension):
            gain = losses[state] - losses[other]
            permitted = gain > TOLERANCE if strict else gain >= -TOLERANCE
            if permitted and other not in predecessor:
                predecessor[other] = state
                queue.append(other)
    return predecessor


def _path(predecessor, end):
    result = []
    while end is not None:
        result.append(end)
        end = predecessor[end]
    return result[::-1]


def _barriers(losses, dimension):
    """Minimize the peak loss from state zero via exactly searched cube edges."""
    cost = {0: float(losses[0])}
    comes_from = {0: None}
    queue = [(cost[0], 0)]
    while queue:
        ceiling, state = heappop(queue)
        if ceiling > cost[state]:
            continue
        for other in _neighbors(state, dimension):
            candidate = max(ceiling, losses[other])
            if candidate < cost.get(other, np.inf):
                cost[other] = candidate
                comes_from[other] = state
                heappush(queue, (candidate, other))
    return cost, comes_from


def _graph(values, dimension, mean_loss, displacement):
    plateau = set(range(len(mean_loss)))
    components = []
    while plateau:
        seed = plateau.pop()
        queue, size, members = [seed], 0, {seed}
        while queue:
            state = queue.pop()
            size += 1
            for other in _neighbors(state, dimension):
                if other in plateau and abs(mean_loss[state] - mean_loss[other]) <= TOLERANCE:
                    plateau.remove(other)
                    queue.append(other)
                    members.add(other)
        components.append((seed, size, members))

    def path_rows(indices):
        return [{"mask": index, "loss": float(mean_loss[index]),
                 "baseline_displacement": float(displacement[index]),
                 "edge_displacement": float(np.abs(values.probabilities[index] - values.probabilities[previous])
                                             .sum(axis=-1).mean() / 2)}
                for index, previous in zip(indices, (0, *indices[:-1]), strict=True)]

    reachable_strict = _reachable(mean_loss, dimension, True)
    reachable_weak = _reachable(mean_loss, dimension, False)
    best_strict = min(reachable_strict, key=lambda state: (mean_loss[state], state))
    best_weak = min(reachable_weak, key=lambda state: (mean_loss[state], state))
    optima = np.flatnonzero(mean_loss <= mean_loss.min() + TOLERANCE).tolist()
    barriers, predecessor = _barriers(mean_loss, dimension)
    better = np.flatnonzero(mean_loss < mean_loss[0] - TOLERANCE).tolist()
    best_barrier = min(better, key=lambda i: (barriers[i], mean_loss[i], i)) if better else None
    global_barrier = min(optima, key=lambda i: (barriers[i], mean_loss[i], i))
    local_optima = [state for state, loss in enumerate(mean_loss)
                    if all(mean_loss[other] >= loss - TOLERANCE for other in _neighbors(state, dimension))]
    strict_optima = [state for state in local_optima
                     if all(mean_loss[other] > mean_loss[state] + TOLERANCE for other in _neighbors(state, dimension))]
    plateau_optima = [seed for seed, _, members in components
                      if all(other in members or mean_loss[other] >= mean_loss[state] - TOLERANCE
                             for state in members for other in _neighbors(state, dimension))]
    return {
        "local_optima": local_optima, "strict_local_optima": strict_optima,
        "local_optimum_plateau_representatives": sorted(plateau_optima),
        "subcube_global_optima": optima, "better_states": len(better),
        "loss_plateau_sizes": sorted((size for _, size, _ in components), reverse=True),
        "neutral_edges": int(sum(abs(mean_loss[i] - mean_loss[j]) <= TOLERANCE for i in range(len(mean_loss))
                             for j in _neighbors(i, dimension) if j > i)),
        "strict_reachable": len(reachable_strict),
        "weak_reachable": len(reachable_weak),
        "subcube_global_accessible_strict": any(i in reachable_strict for i in optima),
        "subcube_global_accessible_nondecreasing_gain": any(i in reachable_weak for i in optima),
        "best_strict_path": path_rows(_path(reachable_strict, best_strict)),
        "best_nondecreasing_gain_path": path_rows(_path(reachable_weak, best_weak)),
        "minimum_barrier_to_better": None if best_barrier is None else float(barriers[best_barrier] - mean_loss[0]),
        "path_to_better_at_minimum_barrier": [] if best_barrier is None
        else path_rows(_path(predecessor, best_barrier)),
        "minimum_barrier_to_subcube_global": float(barriers[global_barrier] - mean_loss[0]),
        "path_to_subcube_global_at_minimum_barrier": path_rows(_path(predecessor, global_barrier)),
    }


def _unit(edit, model):
    family, address = edit
    width, = model.hidden_widths
    inputs = model.program.n_inputs
    if family == "bank0.mixer":
        return address // (2 * inputs)
    if family == "bank0.receiving":
        return address // (inputs + 1)
    return (address // 2) % width


def _log_box_bound(corners, targets):
    """Mixed-loss bound obtained by integrating Hessian over an additive score box."""
    rates = corners.astype(np.float64) + 1
    mass = rates.sum(axis=-1)
    u, v = rates[1] - rates[0], rates[2] - rates[0]
    u_mass, v_mass = mass[1] - mass[0], mass[2] - mass[0]
    mass_part = np.abs(u_mass * v_mass) / mass.min(axis=0)**2
    target_part = (targets[None] * np.abs(u * v) / rates.min(axis=0)**2).sum(axis=-1)
    return (mass_part + target_part).mean(axis=-1)


def _expand(values, mean_loss, edits, model, targets):
    """Measure both Taylor orders and certify pair bounds across every face."""
    size = len(edits)
    selection = (np.arange(len(mean_loss))[:, None] >> np.arange(size)) & 1
    single = mean_loss[1 << np.arange(size)] - mean_loss[0]
    order_one = selection @ single
    order_two = order_one.copy()
    statewise_pair_bounds = np.zeros(len(mean_loss), dtype=np.float64)
    pairs = []
    for first, second in combinations(range(size), 2):
        a, b = 1 << first, 1 << second
        base = np.flatnonzero((np.arange(len(mean_loss)) & (a | b)) == 0)
        corners = np.stack((base, base | a, base | b, base | a | b))
        second_order = mean_loss[base | a | b] - mean_loss[base | a] - mean_loss[base | b] + mean_loss[base]
        initial = float(second_order[0])
        upper = float(np.max(np.abs(second_order)))
        same_receiver = _unit(edits[first], model) == _unit(edits[second], model)
        bound = None
        if not same_receiver:
            box = values.scores[corners]
            if not np.array_equal(box[3], box[1] + box[2] - box[0]):
                raise AssertionError("Distinct receivers must have exact additive class scores.")
            bound = _log_box_bound(box, targets)
            if np.any(np.abs(second_order) > bound + TOLERANCE):
                raise AssertionError("The disjoint receiver loss-curvature bound was exceeded.")
        includes_both = selection[:, first] * selection[:, second]
        order_two += includes_both * initial
        statewise_pair_bounds += includes_both * upper
        pairs.append({"coordinates": [first, second], "initial_hessian": initial, "kappa": upper,
                      "faces": len(base), "same_receiver": same_receiver,
                      "nonzero_face_fraction": float((np.abs(second_order) > TOLERANCE).mean()),
                      "max_distinct_receiver_log_box_bound": None if bound is None else float(bound.max())})
    kappa = max((pair["kappa"] for pair in pairs), default=0.0)
    counts = selection.sum(axis=1)
    uniform_bounds = counts * (counts - 1) * kappa / 2
    true_loss_change = mean_loss - mean_loss[0]
    error = np.abs(true_loss_change - order_one)
    if np.any(error > statewise_pair_bounds + TOLERANCE) or np.any(statewise_pair_bounds > uniform_bounds + TOLERANCE):
        raise AssertionError("A complete subcube failed its certified finite-difference descent bound.")

    # Möbius transformation of the full Boolean cube. Evaluating the
    # polynomial and summing the same vertices by product-Bernoulli weights
    # are independent formulas at fractional Bernoulli parameters.
    coefficients = mean_loss.copy()
    for coordinate in range(size):
        bit = 1 << coordinate
        high = np.flatnonzero(np.arange(len(mean_loss)) & bit)
        coefficients[high] -= coefficients[high ^ bit]
    fractional = np.linspace(0.13, 0.81, size)
    product_expectation = float(np.prod(np.where(selection, fractional, 1 - fractional), axis=1) @ mean_loss)
    extension = float(np.prod(np.where(selection, fractional, 1), axis=1) @ coefficients)
    if abs(product_expectation - extension) > TOLERANCE:
        raise AssertionError("The multilinear and Bernoulli evaluations disagree.")
    for pair in pairs:
        a, b = pair["coordinates"]
        if abs(coefficients[(1 << a) | (1 << b)] - pair["initial_hessian"]) > TOLERANCE:
            raise AssertionError("A multilinear pair coefficient differs from the base Hessian.")
    if np.any(np.abs(coefficients[1 << np.arange(size)] - single) > TOLERANCE):
        raise AssertionError("A multilinear elementary coefficient differs from the base Jacobian.")
    actual_gain, first, second = -true_loss_change, -order_one, -order_two
    out = {"first": first, "second": second, "uniform": uniform_bounds, "certified_pairwise": statewise_pair_bounds}
    active = counts > 0
    nonlinear = counts > 1
    return out, {
        "kappa": kappa, "base_kappa": max((abs(p["initial_hessian"]) for p in pairs), default=0.0),
        "pair_faces_exhaustive": pairs,
        "first_abs_error_mean_multibit": float(np.abs(actual_gain[nonlinear] - first[nonlinear]).mean()) if nonlinear.any() else 0.0,
        "second_abs_error_mean_multibit": float(np.abs(actual_gain[nonlinear] - second[nonlinear]).mean()) if nonlinear.any() else 0.0,
        "destructive_multibit_sets": int((nonlinear & (first > TOLERANCE) & (actual_gain < -TOLERANCE)).sum()),
        "complementary_multibit_sets": int((nonlinear & (first <= TOLERANCE) & (actual_gain > TOLERANCE)).sum()),
        "true_improving_sets": int((actual_gain > TOLERANCE).sum()),
        "certified_improving_uniform": int((active & (first > uniform_bounds + TOLERANCE)).sum()),
        "certified_improving_pairwise": int((active & (first > statewise_pair_bounds + TOLERANCE)).sum()),
        "multilinear_expectation": {"probabilities": fractional.tolist(), "weighted_vertices": product_expectation,
                                    "polynomial": extension, "absolute_difference": abs(product_expectation - extension)},
        "mobius_coefficients": coefficients.tolist(),
    }


def enumerate_subcube(model, inputs, targets, edits, *, learning_mask=None, repair_region=None):
    """Enumerate every vertex and edge of a small mask neighborhood."""
    _, edits = _tables_and_entries(model, tuple(edits))
    if not 1 <= len(edits) <= 10:
        raise ValueError("An exact subcube needs between 1 and 10 adjustable bits.")
    target_rows = _target_rows(targets, len(inputs), model.classes)
    states = tuple(range(1 << len(edits)))
    if learning_mask is not None and learning_mask not in states:
        raise ValueError("The restricted learner proposal lies outside the subcube.")
    if repair_region is not None:
        region = np.asarray(repair_region, dtype=bool)
        if region.shape != (len(inputs),) or not region.any() or region.all():
            raise ValueError("Repair and preservation regions must both be nonempty.")
    values = evaluate_masks(model, inputs, targets, edits, states)
    mean_loss = values.loss.mean(axis=1)
    gain = mean_loss[0] - mean_loss
    per_example_gain = values.loss[0] - values.loss
    per_example_tv = np.abs(values.probabilities - values.probabilities[0]).sum(axis=-1) / 2
    displacement = per_example_tv.mean(axis=1)
    bounds, expansion = _expand(values, mean_loss, edits, model, target_rows)
    hard = np.asarray(targets).ndim == 1
    predictions = values.scores.argmax(axis=-1)
    correct = predictions == np.asarray(targets) if hard else None
    rows = []
    for state in states:
        observed = {
            "mask": state, "edit_count": state.bit_count(), "loss": float(mean_loss[state]),
            "gain": float(gain[state]), "displacement": float(displacement[state]),
            "positive_gain": float(np.maximum(0, per_example_gain[state]).mean()),
            "negative_gain": float(np.maximum(0, -per_example_gain[state]).mean()),
            "hidden_movement": float((values.hidden[state] != values.hidden[0]).mean()),
            "mean_score_l1": float(np.abs(values.scores[state] - values.scores[0]).sum(axis=-1).mean()),
            "first_order_gain": float(bounds["first"][state]),
            "second_order_gain": float(bounds["second"][state]),
            "higher_order_residual": float(gain[state] - bounds["second"][state]),
            "certified_uniform_error_bound": float(bounds["uniform"][state]),
            "certified_pairwise_error_bound": float(bounds["certified_pairwise"][state]),
        }
        if hard:
            observed["accuracy"] = float(correct[state].mean())
        if repair_region is not None:
            preserved = per_example_gain[state, ~region]
            observed["repair"] = {
                "region_gain": float(per_example_gain[state, region].mean()),
                "preservation_gain": float(preserved.mean()),
                "preservation_displacement": float(per_example_tv[state, ~region].mean()),
                "max_preservation_regression": float(np.maximum(0, -preserved).max()),
                "unnecessary_prediction_changes": int(np.sum(predictions[state, ~region] != predictions[0, ~region])),
                "newly_incorrect_preservation": int(np.sum(correct[0, ~region] & ~correct[state, ~region])) if hard else None,
                "region_accuracy": float(correct[state, region].mean()) if hard else None,
            }
        rows.append(observed)
    result = {
        "scope": "exact examined subcube", "edits": list(edits), "rows": rows,
        "graph": _graph(values, len(edits), mean_loss, displacement), "expansion": expansion,
        "frontier": _frontier(displacement, gain, states),
    }
    if learning_mask is not None:
        result["learner_restricted"] = rows[learning_mask]
    if repair_region is not None:
        result["repair_frontier"] = _frontier([row["repair"]["preservation_displacement"] for row in rows],
                                               [row["repair"]["region_gain"] for row in rows], states)
    return result


def _proposal(trainer, fitting):
    """Snapshot the specified learner's actual eligible set before publication."""
    frozen, wishes, direct, timing = trainer._learning_trace(fitting)
    families, _ = trainer._global_evidence(frozen, wishes, direct, timing)
    selected, current, retained_opposed, retained_support, support = {}, {}, {}, {}, {}
    for name, (bits, moments) in families.items():
        previous = trainer.adaptation.states.get(name)
        fit, _ = trainer.adaptation._propose(bits, moments, previous, 1, reset=False)
        selected[name] = fit.accepted.ravel()
        current[name] = np.ldexp(fit.opposing.astype(np.float64), moments.exponent.astype(np.int32)).ravel()
        retained_opposed[name] = (previous.signed.ravel() < 0 if previous is not None else np.zeros(bits.size, bool))
        retained_support[name] = previous.support().ravel() if previous is not None else np.zeros(bits.size)
        support[name] = fit.moments.support().ravel()
    return selected, current, retained_opposed, retained_support, support


def _proposal_summary(geometry, task, fit_indices):
    selected, current, old_negative, old_support, support = _proposal(
        geometry.trainer, (task.inputs[fit_indices], task.targets[fit_indices]))
    join = lambda entries: np.concatenate([entries[family] for family in geometry.bits])
    bits, current, old_negative, old_support, support = map(join, (selected, current, old_negative, old_support, support))
    exact_fit = -geometry.loss_jacobian[fit_indices].mean(axis=0)
    exact_domain = -geometry.loss_jacobian.mean(axis=0)
    current_positive = current > 0
    domain_positive = exact_domain > TOLERANCE
    fit_positive = exact_fit > TOLERANCE
    threshold = float(geometry.trainer.adaptation.threshold)
    supporting = {"retained_before_current": old_support >= threshold, "advanced_without_current_gate": support >= threshold}
    pre_gate = {
        key: {"supported": int(mask.sum()), "harmful_fitting": int((mask & (exact_fit < -TOLERANCE)).sum()),
              "harmful_domain": int((mask & (exact_domain < -TOLERANCE)).sum()),
              "removed_by_current_gate": int((mask & ~current_positive).sum())}
        for key, mask in supporting.items()
    }
    mask = tuple(key for key, flag in zip(geometry.parameters, bits, strict=True) if flag)
    # Exact full execution of the actual frozen proposal, evaluated both on
    # the current fitting examples and on the complete stated task domain.
    after = geometry.apply(mask)
    gain = geometry.loss - after.loss
    movement = np.abs(geometry.probabilities - after.probabilities).sum(axis=-1) / 2
    rows = {}
    for name, view in (("fitting", fit_indices), ("domain", slice(None))):
        isolated = -geometry.loss_jacobian[view][:, bits].mean(axis=0).sum()
        rows[name] = {"gain": float(gain[view].mean()), "isolated_gain_sum": float(isolated),
                      "interaction_residual": float(gain[view].mean() - isolated),
                      "displacement": float(movement[view].mean()),
                      "hidden_movement": float((after.hidden[view] != geometry.hidden[view]).mean())}
    return bits, {
        "fitting_examples": list(map(int, fit_indices)),
        "all_adjustable_entries": len(bits),
        "available_exact_domain_beneficial": int(domain_positive.sum()),
        "available_exact_fitting_beneficial": int(fit_positive.sum()),
        "identified_current_positive": int(current_positive.sum()),
        "domain_beneficial_and_identified": int((domain_positive & current_positive).sum()),
        "fitting_beneficial_and_identified": int((fit_positive & current_positive).sum()),
        "fitting_beneficial_but_historical_opposition_blocks": int((fit_positive & current_positive & old_negative & ~bits).sum()),
        "domain_beneficial_but_historical_opposition_blocks": int((domain_positive & current_positive & old_negative & ~bits).sum()),
        "supported_and_selected": int(bits.sum()),
        "selected_fitting_beneficial": int((bits & fit_positive).sum()),
        "selected_fitting_harmful": int((bits & (exact_fit < -TOLERANCE)).sum()),
        "selected_domain_beneficial": int((bits & domain_positive).sum()),
        "selected_domain_harmful": int((bits & (exact_domain < -TOLERANCE)).sum()),
        "supported_sign_mismatch_against_exact_fitting": int(((current < -TOLERANCE) & fit_positive).sum()),
        "support_threshold": threshold,
        "pre_gate_support": pre_gate,
        "selected_support_range": [float(support[bits].min()), float(support[bits].max())] if bits.any() else None,
        "selected_keys": list(mask),
        **rows,
    }


def _sample_pairs(geometry, eligible, rng, target_per_stratum=8):
    indices = np.arange(len(geometry.parameters))
    effects = geometry.probability_jacobian
    active = np.any(effects != 0, axis=-1)
    active_counts = active.sum(axis=0)
    score_families = [edit[0] for edit in geometry.parameters]
    gains = -geometry.loss_jacobian.mean(axis=0)
    groups = defaultdict(set)
    pair_to_groups = defaultdict(list)

    def add(group, left, right):
        if left == right or len(groups[group]) >= target_per_stratum:
            return
        pair = tuple(sorted((int(left), int(right))))
        if pair not in groups[group]:
            groups[group].add(pair)
            pair_to_groups[pair].append(group)

    for left_family, right_family in combinations_with_replacement(geometry.family_slices, 2):
        a, b = indices[geometry.family_slices[left_family]], indices[geometry.family_slices[right_family]]
        if len(a) and len(b):
            for i, j in zip(rng.choice(a, 80), rng.choice(b, 80), strict=True):
                add(f"{left_family}/{right_family}", i, j)
    for group, a, b in (
        ("both_selected", indices[eligible], indices[eligible]),
        ("one_selected", indices[eligible], indices[~eligible]),
        ("neither_selected", indices[~eligible], indices[~eligible]),
        ("both_beneficial", indices[gains > TOLERANCE], indices[gains > TOLERANCE]),
        ("two_inactive", indices[active_counts == 0], indices[active_counts == 0]),
        ("one_inactive", indices[active_counts == 0], indices[active_counts > 0]),
    ):
        if len(a) and len(b):
            for i, j in zip(rng.choice(a, 120), rng.choice(b, 120), strict=True):
                add(group, i, j)
    for unit in rng.permutation(geometry.width):
        candidates = indices[geometry.units == unit]
        for i, j in zip(rng.choice(candidates, 12), rng.choice(candidates, 12), strict=True):
            add("same_receiver", i, j)
            if active_counts[i] == active_counts[j] == 0:
                add("same_receiver_two_inactive", i, j)
    norms = np.sqrt((effects**2).sum(axis=(0, 2)))
    eligible_pairs = rng.integers(0, len(indices), size=(1200, 2))
    for i, j in eligible_pairs:
        if geometry.units[i] != geometry.units[j]:
            add("distinct_receivers", i, j)
        if active_counts[i] and active_counts[j]:
            shared = (active[:, i] & active[:, j]).sum()
            add("overlapping_active_examples" if shared else "disjoint_active_examples", i, j)
            cosine = (effects[:, i] * effects[:, j]).sum() / (norms[i] * norms[j])
            if cosine >= 0.5:
                add("cosine_at_least_half", i, j)
            if cosine <= -0.5:
                add("cosine_at_most_negative_half", i, j)
    records = []
    for (i, j), strata in sorted(pair_to_groups.items()):
        keys = (geometry.parameters[i], geometry.parameters[j])
        score, loss, hidden = geometry.pair(*keys)
        joint_step = geometry.score_jacobian[:, i] + geometry.score_jacobian[:, j] + score
        shifted = geometry.scores + 1 + joint_step
        probability = shifted / shifted.sum(axis=1, keepdims=True)
        isolated = float(gains[i] + gains[j])
        curvature = float(loss.mean())
        gain = isolated - curvature
        records.append({
            "keys": keys, "strata": sorted(strata), "families": [score_families[i], score_families[j]],
            "same_receiver": bool(geometry.units[i] == geometry.units[j]),
            "selected": eligible[[i, j]].tolist(),
            "isolated_inactive": (active_counts[[i, j]] == 0).tolist(),
            "shared_active_examples": int((active[:, i] & active[:, j]).sum()),
            "cosine": float((effects[:, i] * effects[:, j]).sum() / (norms[i] * norms[j]))
            if norms[i] and norms[j] else None,
            "max_abs_hidden_hessian": int(np.abs(hidden).max()),
            "max_abs_score_hessian": int(np.abs(score).max()),
            "mean_loss_hessian": curvature,
            "mean_abs_per_example_loss_hessian": float(np.abs(loss).mean()),
            "max_abs_per_example_loss_hessian": float(np.abs(loss).max()),
            "positive_loss_hessian_examples": int((loss > TOLERANCE).sum()),
            "negative_loss_hessian_examples": int((loss < -TOLERANCE).sum()),
            "isolated_gains": [float(gains[i]), float(gains[j])],
            "joint_gain": gain, "displacement": float(np.abs(probability - geometry.probabilities).sum(axis=-1).mean() / 2),
            "destructive_joint": isolated > TOLERANCE and gain < -TOLERANCE,
            "complementary_joint": isolated <= TOLERANCE and gain > TOLERANCE,
        })
    return {
        "scope": "stratified pair sample, not a population frequency",
        "stratum_counts": {group: len(grouped) for group, grouped in sorted(groups.items()) if grouped},
        "records": records,
        "frontier_sampled_lower_bound": _frontier([0., *[r["displacement"] for r in records]],
                                                   [0., *[r["joint_gain"] for r in records]],
                                                   [[], *[r["keys"] for r in records]]),
    }


def _neighborhoods(geometry, eligible, pairs, rng):
    indices = np.arange(len(geometry.parameters))
    active = np.any(geometry.probability_jacobian != 0, axis=(0, 2))
    parameter_indices = geometry.index
    counts = np.bincount(geometry.units[active], minlength=geometry.width)
    unit = int(np.flatnonzero(counts == counts.max())[0])
    same = indices[geometry.units == unit]
    coadapted = []
    for family in geometry.family_slices:
        group = [i for i in same if geometry.parameters[i][0] == family]
        best = sorted(group, key=lambda i: (not active[i], float(geometry.loss_jacobian[:, i].mean()), i))[:2]
        coadapted.extend(best)
    chosen_units = rng.choice(geometry.width, min(8, geometry.width), replace=False)
    distinct = [int(rng.choice(indices[geometry.units == receiver])) for receiver in chosen_units]
    selected = indices[eligible]
    configurations = {
        "random": rng.choice(indices, size=min(8, len(indices)), replace=False),
        "same_receiver": rng.choice(same, size=min(8, len(same)), replace=False),
        "distinct_receivers": distinct,
        "mixer_receiver_head": coadapted,
    }
    if len(selected):
        group = selected if len(selected) <= 8 else rng.choice(selected, 8, replace=False)
        configurations["learner_subset"] = group
    complement = next((record for record in pairs["records"]
                       if record["complementary_joint"] and all(record["isolated_inactive"])), None)
    if complement is not None:
        a, b = (parameter_indices[key] for key in complement["keys"])
        others = rng.choice(indices[(indices != a) & (indices != b)], 4, replace=False)
        configurations["complementary_inactive_pair"] = [a, b, *map(int, others)]
    return tuple((name, [geometry.parameters[i] for i in grouped],
                  sum(1 << j for j, i in enumerate(grouped) if eligible[i]))
                 for name, grouped in configurations.items())


def _open_geometry(checkpoint, task):
    from .step126_geometry import Interventions
    from .step126_learning import trainer_for

    saved = load_checkpoint(checkpoint)
    trainer = trainer_for(saved.model, threshold=saved.configuration["threshold"], state=saved.state,
                          adaptation=saved.adaptation)
    return saved, Interventions(trainer, task.inputs, task.targets)


def _point_model(checkpoint, task, *, seed, exposure, regime, exhaustive_cubes):
    from .step123_diagnostics import _adaptation_fingerprint
    from .step126_learning import schedule

    saved, geometry = _open_geometry(checkpoint, task)
    rng = np.random.default_rng(np.random.SeedSequence([126, seed, exposure, geometry.width]))
    original = _adaptation_fingerprint(geometry.trainer)
    fit_indices = schedule(task, regime, exposure + 1)[0]
    eligibility, proposal = _proposal_summary(geometry, task, fit_indices)
    gains = -geometry.loss_jacobian.mean(axis=0)
    displacement = np.abs(geometry.probability_jacobian).sum(axis=-1).mean(axis=0) / 2
    elementary = _frontier(np.r_[0., displacement], np.r_[0., gains], [[], *geometry.parameters])
    for band in elementary["cumulative_scales"]:
        band["total"] -= 1
        band["beneficial_fraction"] = band["beneficial"] / len(geometry.parameters)
    elementary["candidates"] -= 1
    landscape = {"geometry": geometry.summary(), "proposal": proposal, "elementary_frontier": elementary,
                 "proposal_frontier": _frontier(
                     [0., proposal["domain"]["displacement"]], [0., proposal["domain"]["gain"]],
                     ["unchanged", "next_frozen_proposal"])}
    if exhaustive_cubes:
        pairs = _sample_pairs(geometry, eligibility, rng)
        cubes = {}
        for name, edits, learning_mask in _neighborhoods(geometry, eligibility, pairs, rng):
            cubes[name] = enumerate_subcube(saved.model, task.inputs, task.targets, edits,
                                            learning_mask=learning_mask)
        landscape.update({"pairs": pairs, "subcubes": cubes})
    if original != _adaptation_fingerprint(geometry.trainer) or geometry.trainer.snapshot()[0] != saved.model:
        raise AssertionError("Frozen geometry changed the learner or its executable.")
    return {"checkpoint": str(checkpoint), "configuration": saved.configuration, "task": task.name,
            "width": geometry.width, "seed": seed, "exposure": exposure, "regime": regime, **landscape}


def _duplication(checkpoint, task):
    from .step126_geometry import Interventions, duplicate_model
    from .step126_learning import trainer_for

    source = load_checkpoint(checkpoint)
    original = Interventions(trainer_for(source.model), task.inputs, task.targets)
    width = original.width
    records = []
    for factor in (1, 2, 4, 8, 16):
        model = duplicate_model(source.model, factor)
        geometry = Interventions(trainer_for(model), task.inputs, task.targets)
        if not np.array_equal(geometry.scores, factor * original.scores):
            raise AssertionError("Replicated model must scale each class count exactly.")
        if not np.array_equal(geometry.scores.argmax(axis=1), original.scores.argmax(axis=1)):
            raise AssertionError("Replicated model changed the class ordering.")
        eligible, proposal = _proposal_summary(geometry, task, np.arange(len(task.inputs)))
        cases = {}
        for family, split in geometry.family_slices.items():
            rows = model.classes * width if family == "head" else width
            size = (split.stop - split.start) // (rows * factor)
            selected_copies = eligible[split].reshape(rows, factor, size)
            effects = geometry.score_jacobian[:, split].reshape(len(task.inputs), rows, factor, size, model.classes)
            predictions = geometry.probability_jacobian[:, split].reshape(effects.shape)
            if not np.all(effects == effects[:, :, :1, :, :]) or not np.all(predictions == predictions[:, :, :1, :, :]):
                raise AssertionError("Equivalent receiver copies must share exact elementary effects.")
            cases[family] = {
                "entry_copy_groups": rows * size,
                "mixed_eligibility_copy_groups": int((selected_copies.any(axis=1) & ~selected_copies.all(axis=1)).sum()),
                "fully_eligible_copy_groups": int(selected_copies.all(axis=1).sum()),
            }
        records.append({"factor": factor, "width": geometry.width,
                        "baseline_displacement_from_original": float(
                            np.abs(geometry.probabilities - original.probabilities).sum(axis=-1).mean() / 2),
                        "fresh_history_proposal": proposal,
                        "copy_groups": cases, "geometry": geometry.summary()})
    return {"source": str(checkpoint), "task": task.name, "copies_adjacent_per_receiver": True,
            "exact_score_scaling_and_ranking": True, "records": records}


def _checkpoint(directory, task, width, seed, exposure, threshold=2, regime="full"):
    return directory / f"{task}-w{width}-s{seed}-h{threshold}-{regime}-e{exposure:03d}.npz"


def _match_fit(directory, task, width, seed):
    from .step126_geometry import packed_scores

    # Compare nearest checkpoints to a predeclared performance landmark. The
    # coarse catalog occasionally misses the landmark. Record the difference.
    candidates = (0, 1, 5, 20, 50, 100)
    landmark, tolerance = (0.125, 0.025) if task.soft else (0.8, 0.05)
    observations = []
    for exposure in candidates:
        saved = load_checkpoint(_checkpoint(directory, task.name, width, seed, exposure))
        _, scores = packed_scores(saved.model, task.inputs)
        if task.soft:
            result = float(np.abs((scores[:, 1] + 1) / (scores.sum(axis=1) + 2) - task.targets[:, 1]).mean())
        else:
            result = float((scores.argmax(axis=1) == task.targets).mean())
        observations.append((exposure, result))
    chosen, achieved = min(observations, key=lambda x: (abs(x[1] - landmark), x[0]))
    return {"exposure": chosen, "measure": "MAE" if task.soft else "accuracy", "target": landmark,
            "achieved": achieved, "within_tolerance": abs(achieved - landmark) <= tolerance,
            "tolerance": tolerance, "candidate_exposures": observations}


def _match_trajectory(directory, destination, task, run):
    """Find an attained landmark in the entire trajectory and restore its exact state."""
    from .step126_learning import Condition, run as learn

    config = {key: value for key, value in run["configuration"].items() if key != "name"}
    case = Condition(**config)
    landmark, tolerance = {"majority": (.95, .051), "teacher": (.90625, .025),
                           "triangle": (.11, .025)}[task.name]
    measure = "mae" if task.soft else "accuracy"
    observations = [(0, run["initial"]["full"][measure]),
                    *((row["exposure"], row["full"][measure]) for row in run["history"])]
    chosen, achieved = min(observations, key=lambda item: (abs(item[1] - landmark), item[0]))
    checkpoint = _checkpoint(directory, task.name, case.width, case.seed, chosen)
    rebuilt_updates, predecessor = 0, None
    if not checkpoint.exists():
        matching = ((int(path.stem.rsplit("-e", 1)[1]), path) for path in directory.glob(f"{case.name}-e*.npz"))
        preceding_exposure, predecessor = max((e, path) for e, path in matching if e < chosen)
        with TemporaryDirectory(prefix="lcl-step126-matched-") as temp:
            temp = Path(temp)
            copyfile(predecessor, temp / predecessor.name)
            restored = learn(case, chosen, temp, resume=True, quiet=True)
            for original, replay in zip(run["history"][preceding_exposure:chosen],
                                        restored["history"][preceding_exposure:], strict=True):
                if original["full"] != replay["full"] or any(
                    a["committed_mask_sha256"] != b["committed_mask_sha256"]
                    for a, b in zip(original["trajectory"], replay["trajectory"], strict=True)
                ):
                    raise AssertionError("A matched-fit checkpoint failed its archived trajectory verification.")
            destination.mkdir(parents=True, exist_ok=True)
            checkpoint = destination / checkpoint.name
            copyfile(restored["checkpoint"], checkpoint)
        rebuilt_updates = chosen - preceding_exposure
    return {"exposure": chosen, "measure": measure, "target": landmark, "achieved": achieved,
            "within_tolerance": abs(achieved - landmark) <= tolerance, "tolerance": tolerance,
            "candidate_exposures": observations, "checkpoint": str(checkpoint),
            "reconstructed_from": str(predecessor) if predecessor is not None else None,
            "reconstructed_updates": rebuilt_updates}


def _cycle_panel(directory, task, output):
    """Replay the first four updates at the measured numerical reversal cycle."""
    from .step126_geometry import Interventions
    from .step126_learning import trainer_for

    fit_indices = np.arange(len(task.inputs))
    cases = []
    for threshold in (2, 4):
        for exposure in (100, 300):
            path = _checkpoint(directory, task.name, 64, 43, exposure, threshold)
            saved, geometry = _open_geometry(path, task)
            trainer = geometry.trainer
            snapshots = [saved.model]
            rows = []
            for offset in range(1, 5):
                if offset > 1:
                    geometry = Interventions(trainer, task.inputs, task.targets)
                eligibility, result = _proposal_summary(geometry, task, fit_indices)
                update = trainer.step((task.inputs, task.targets))
                actual_mask = np.concatenate([update.entries[name].accepted.ravel() for name in geometry.bits])
                if not np.array_equal(actual_mask, eligibility):
                    raise AssertionError("A frozen proposal did not reproduce the normal learner.")
                after = trainer.snapshot()[0]
                expected = float(geometry.loss.mean())
                current = Interventions(trainer, task.inputs, task.targets)
                gain = expected - float(current.loss.mean())
                if abs(result["domain"]["gain"] - gain) > TOLERANCE:
                    raise AssertionError("A complete proposal did not reproduce the learner transition.")
                returned = [exposure + i for i, model in enumerate(snapshots) if after == model]
                snapshots.append(after)
                rows.append({"next_exposure": exposure + offset,
                             "exact_same_executable_as_exposure": returned,
                             "masks_match_live_learner": True, **result})
            extra = None
            if threshold == 2:
                payload = {**saved.adaptation, "threshold": 4.0}
                stricter = trainer_for(saved.model, threshold=4, state=saved.state, adaptation=payload)
                alternative = Interventions(stricter, task.inputs, task.targets)
                _, extra = _proposal_summary(alternative, task, fit_indices)
            cases.append({"checkpoint": str(path), "checkpoint_exposure": exposure, "threshold": threshold,
                          "replayed_updates": rows, "stricter_threshold_on_identical_state": extra})
    write_report(output, {"panel": "cycle", "task": task.name, "seed": 43, "width": 64, "observation": "full",
                          "cases": cases, "continuation_for_four_updates_is_diagnostic": True})


def main():
    from .step126_tasks import WIDTHS, tasks

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints-dir", type=Path, default=Path("experiments/results/step126-checkpoints"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--panel", choices=("primary", "controls", "matched-fit", "cycle"), default="primary")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--confirmation-seed", type=int, default=43)
    parser.add_argument("--width-archive", type=Path)
    parser.add_argument("--matched-checkpoints-dir", type=Path)
    args = parser.parse_args()
    series, matches = [], []
    lookup = tasks()
    if args.panel == "cycle":
        _cycle_panel(args.checkpoints_dir, lookup["triangle"], args.output)
        return
    matched_paths = {}
    if args.panel == "matched-fit":
        width_archive = args.width_archive or Path("experiments/results") / (
            "step126-width-seed42.json.gz" if args.seed == 42 else "step126-width-confirmation.json.gz")
        with gzip.open(width_archive, "rt") as stream:
            runs = {(row["configuration"]["task"], row["configuration"]["width"]): row
                    for row in json.load(stream)["runs"] if row["configuration"]["seed"] == args.seed}
        destination = args.matched_checkpoints_dir or args.checkpoints_dir / "matched-fit"
        for task_name in ("majority", "teacher", "triangle"):
            task = lookup[task_name]
            for width in WIDTHS:
                match = _match_trajectory(args.checkpoints_dir, destination, task, runs[task_name, width])
                matches.append({"task": task_name, "width": width, "seed": args.seed, **match})
                matched_paths[task_name, width] = Path(match["checkpoint"])
                series.append((task, width, args.seed, match["exposure"], 2, "full", width in (8, 32, 128)))
    elif args.panel == "controls":
        for task_name in ("teacher", "parity", "triangle"):
            task = lookup[task_name]
            for threshold, regime in ((4, "full"), (2, "stochastic"), (2, "incomplete")):
                for exposure in (0, 1, 5, 20, 100):
                    series.append((task, 32, args.seed, exposure, threshold, regime,
                                   task_name == "teacher" and exposure == 100))
    else:
        for task_name in ("majority", "teacher", "triangle"):
            task = lookup[task_name]
            for width in WIDTHS:
                match = _match_fit(args.checkpoints_dir, task, width, args.seed)
                matches.append({"task": task_name, "width": width, "seed": args.seed, **match})
                for exposure in sorted({0, 100, match["exposure"]} | ({1, 5, 20, 50} if width == 32 else set())):
                    series.append((task, width, args.seed, exposure, 2, "full",
                                   width in (8, 32, 128) and exposure in (0, 20, 100, match["exposure"])))
        for task_name in ("parity", "interval", "nonmonotonic", "sinusoid"):
            task = lookup[task_name]
            for exposure in (0, 20, 100):
                series.append((task, 32, args.seed, exposure, 2, "full", True))
        for width in (8, 128):
            task = lookup["teacher"]
            match = _match_fit(args.checkpoints_dir, task, width, args.confirmation_seed)
            matches.append({"task": task.name, "width": width, "seed": args.confirmation_seed, **match})
            for exposure in sorted({0, match["exposure"], 100}):
                series.append((task, width, args.confirmation_seed, exposure, 2, "full", True))
    records = []
    for task, width, seed, exposure, threshold, regime, exhaustive in series:
        checkpoint = matched_paths.get((task.name, width)) or _checkpoint(
            args.checkpoints_dir, task.name, width, seed, exposure, threshold, regime)
        record = _point_model(checkpoint, task, seed=seed, exposure=exposure, regime=regime,
                              exhaustive_cubes=exhaustive)
        records.append(record)
        print(f"{task.name} w{width} s{seed} exposure {exposure}: {len(record.get('subcubes', {}))} cubes", flush=True)
    dup_sources = (("majority", 20), ("teacher", 100), ("triangle", 100)) if args.panel == "primary" else ()
    duplicates = [_duplication(_checkpoint(args.checkpoints_dir, name, 8, args.seed, exposure), lookup[name])
                  for name, exposure in dup_sources]
    write_report(args.output, {"cases": records, "fit_matched_landmarks": matches, "duplicates": duplicates,
                               "panel": args.panel, "whole_program_enumeration": False,
                               "tolerance": TOLERANCE, "functional_displacement_thresholds": SCALES})


if __name__ == "__main__":
    main()
