"""Measure exercised LUT capacity and one-time behavior-preserving refactoring."""

import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import perf_counter, process_time

import numpy as np

from lcl.architecture import model_to_payload, save_model

from .io import write_report
from .step122_checkpoint import load_checkpoint, save_checkpoint
from .step123_diagnostics import _adaptation_fingerprint
from .step126_geometry import Interventions, flip_model, packed_scores, probability, total_variation
from .step126_landscape import _frontier, _proposal_summary, enumerate_subcube
from .step126_learning import _change, _phase, evaluate, losses, trainer_for
from .step126_tasks import WIDTHS, tasks
from .step127_behavior import equivalence, proposal_diagnostics

_MIXER = "bank0.mixer"
_RECEIVING = "bank0.receiving"
_TOLERANCE = 1e-12
_TV_BUDGETS = (0.001, 0.003, 0.01)
_MATCH_SEED = 12700
_DIAGNOSTIC_PASSES = frozenset((1, 5, 20, 50, 100, 200, 300))


def _checkpoint(directory, task, width, seed, exposure, threshold=2):
    return directory / f"{task}-w{width}-s{seed}-h{threshold}-full-e{exposure:03d}.npz"


def reachable_addresses(counts, fan_in, radius):
    """Compute per-example reachability for independent point-bit changes."""
    if radius < 0:
        raise ValueError("a modification radius cannot be negative")
    counts = np.asarray(counts, dtype=np.int16)
    return np.abs(counts[..., None] - np.arange(fan_in + 1)) <= radius


def _opposing_wish(geometry):
    """Exact gain of forcing each receiver from zero to one."""
    score_direction = geometry.coefficients.T[None, :, :]
    scores_zero = geometry.scores[:, None, :] - geometry.hidden[..., None] * score_direction
    scores_one = scores_zero + score_direction
    probabilities_zero, probabilities_one = probability(scores_zero), probability(scores_one)
    wish = (geometry.targets[:, None] * np.log(probabilities_one / probabilities_zero)).sum(axis=-1)
    return wish, total_variation(probabilities_zero, probabilities_one)


def _directions(moves):
    """Count nonzero Boolean change vectors over the complete domain."""
    occupied = np.any(moves, axis=0)
    packed = np.packbits(moves[:, occupied] != 0, axis=0).T
    return int(occupied.sum()), len(np.unique(packed, axis=0))


def capacity(geometry, targets):
    """Evaluate address occupancy and exact one/two-mixer functional neighborhoods."""
    trainer = geometry.trainer
    batch = (geometry.inputs, targets)
    frozen, terminal, direct, timing = trainer._learning_trace(batch)
    families, _ = trainer._global_evidence(frozen, terminal, direct, timing)
    receiving_evidence = families[_RECEIVING][1].squared > 0

    mixer = geometry.executable[0][0].mixer.astype(np.int16)
    table = geometry.executable[0][0].activation
    inputs = geometry.inputs.astype(np.int16)
    counts = frozen.banks[0].counts
    fan_in = geometry.fan_in
    affine = mixer[:, :, 1] - mixer[:, :, 0]
    offset = mixer[:, :, 0].sum(axis=1)
    if not np.array_equal(counts, inputs @ affine.T + offset):
        raise AssertionError("the affine representation does not recover exact counts")
    centered = inputs - inputs.mean(axis=0)
    covariance = centered.T @ centered / len(inputs)
    variance = np.einsum("wi,ij,wj->w", affine, covariance, affine)
    actual_variance = counts.var(axis=0)
    if not np.allclose(actual_variance, variance, rtol=0, atol=1e-12):
        raise AssertionError("empirical count variance differs from the covariance law")
    independent_variance = np.square(affine) @ np.diag(covariance)

    visits = np.eye(fan_in + 1, dtype=np.int32)[counts].sum(axis=0)
    reached = [reachable_addresses(counts, fan_in, r).any(axis=0) for r in range(3)]
    wish, tv = _opposing_wish(geometry)
    addressed = (inputs[:, :, None] == np.arange(2)).reshape(len(inputs), -1)
    combinations_two = np.array(list(combinations(range(2 * fan_in), 2)), dtype=np.intp).reshape(-1, 2)
    units = []
    for index, count in enumerate(counts.T):
        visited = visits[index] > 0
        frequencies = visits[index, visited] / len(inputs)
        entropy = float(-np.dot(frequencies, np.log2(frequencies)))
        delta = addressed * (1 - 2 * mixer[index].ravel())
        single_counts = count[:, None] + delta
        pair_counts = count[:, None] + delta[:, combinations_two[:, 0]] + delta[:, combinations_two[:, 1]]
        trials = (single_counts, np.concatenate((single_counts, pair_counts), axis=1))
        neighborhoods = []
        for radius, shifted in enumerate(trials, 1):
            looked_up = table[index, shifted].astype(np.int16)
            moves = looked_up - geometry.hidden[:, index, None]
            separate_visits = (shifted[..., None] == np.arange(fan_in + 1)).any(axis=(0, 1)) | visited
            if not np.array_equal(separate_visits, reached[radius][index]):
                raise AssertionError("radius formula disagrees with explicit mixer edits")
            gain = (moves * wish[:, index, None]).mean(axis=0)
            displacement = (np.abs(moves) * tv[:, index, None]).mean(axis=0)
            hidden_active, distinct_hidden = _directions(moves)
            scored = np.any(geometry.coefficients[:, index])
            useful = gain > _TOLERANCE
            affecting_unvisited = (shifted != count[:, None]) & ~visited[shifted]
            answer = {
                "radius": radius, "nonempty_trials": len(gain),
                "reachable_addresses": np.flatnonzero(separate_visits).tolist(),
                "mean_addresses_per_pattern": float(reachable_addresses(count, fan_in, radius).sum(axis=-1).mean()),
                "unvisited_addresses_reached": np.flatnonzero(separate_visits & ~visited).tolist(),
                "edits_using_unvisited_addresses": int(affecting_unvisited.any(axis=0).sum()),
                "behaviorally_active_edits": hidden_active, "distinct_hidden_corrections": distinct_hidden,
                "distinct_score_corrections": distinct_hidden if scored else 0,
                "beneficial_edits": int(useful.sum()), "distinct_beneficial_corrections": _directions(moves[:, useful])[1],
                "best_gain": max(0., float(gain.max(initial=0))),
                "best_gain_at_tv_budget": _budgets(gain, displacement),
            }
            neighborhoods.append(answer)
        units.append({
            "receiver": index, "nominal_addresses": fan_in + 1, "address_visits": visits[index].tolist(),
            "occupied_addresses": np.flatnonzero(visited).tolist(),
            "occupied_entropy_bits": entropy, "effective_occupied_addresses": 2 ** entropy,
            "receiving_addresses_with_nonzero_moment": np.flatnonzero(receiving_evidence[index]).tolist(),
            "count_variance": float(actual_variance[index]), "variance_from_correlated_input": float(variance[index]),
            "variance_ignoring_input_covariance": float(independent_variance[index]),
            "readout_active": bool(geometry.coefficients[:, index].any()), "neighborhoods": neighborhoods,
        })
    aggregate = {
        "receivers": len(units),
        "mean_nominal_addresses": float(fan_in + 1),
        "mean_occupied_addresses": float(np.count_nonzero(visits, axis=1).mean()),
        "mean_occupancy_entropy_bits": float(np.mean([row["occupied_entropy_bits"] for row in units])),
        "mean_effective_occupied_addresses": float(np.mean([row["effective_occupied_addresses"] for row in units])),
        "mean_nonzero_evidence_addresses": float(receiving_evidence.sum(axis=1).mean()),
        "mean_count_variance": float(actual_variance.mean()),
        "mean_variance_ignoring_input_covariance": float(independent_variance.mean()),
        "mean_abs_variance_covariance_correction": float(np.abs(actual_variance - independent_variance).mean()),
        "max_abs_variance_covariance_correction": float(np.abs(actual_variance - independent_variance).max()),
        "readout_active_fraction": float(np.any(geometry.coefficients, axis=0).mean()),
    }
    for radius in range(3):
        aggregate[f"mean_reached_at_{radius}"] = float(reached[radius].sum(axis=1).mean())
        if radius:
            rows = [row["neighborhoods"][radius - 1] for row in units]
            for key in ("distinct_hidden_corrections", "distinct_score_corrections", "distinct_beneficial_corrections"):
                aggregate[f"mean_{key}_at_{radius}"] = float(np.mean([row[key] for row in rows]))
    return {"aggregate": aggregate, "unvisited_reachability_is_per_example_not_joint": True, "receiver_records": units}


def _budgets(gain, displacement):
    return [max(0., float(gain[displacement <= budget].max(initial=0))) for budget in _TV_BUDGETS]


def _elementary(geometry):
    return -geometry.loss_jacobian.mean(axis=0), np.abs(geometry.probability_jacobian).sum(axis=-1).mean(axis=0) / 2


def _neutral_candidates(geometry):
    """Rank unvisited receiving entries by exact new singleton front pairs."""
    bank = geometry.executable[0][0]
    counts = geometry.trace.banks[0].counts
    table_size = geometry.fan_in + 1
    visited = reachable_addresses(counts, geometry.fan_in, 0).any(axis=0)
    immediate = reachable_addresses(counts, geometry.fan_in, 1).any(axis=0)
    second = reachable_addresses(counts, geometry.fan_in, 2).any(axis=0)
    gain, movement = _elementary(geometry)
    old_budget = _budgets(gain, movement)
    wish, tv = _opposing_wish(geometry)
    addressed = (geometry.inputs[:, :, None] == np.arange(2)).reshape(len(counts), -1)
    mixer_width = geometry.fan_in * 2
    records = []
    for unit in range(geometry.width):
        index = np.arange(unit * mixer_width, (unit + 1) * mixer_width) + geometry.family_slices[_MIXER].start
        shifted = counts[:, unit, None] + addressed * (1 - 2 * bank.mixer[unit].ravel().astype(np.int16))
        prior = geometry.hidden_delta[:, index].astype(np.int16)
        old_output = geometry.hidden[:, unit, None] + prior
        for address in np.flatnonzero(~visited[unit]):
            affected = shifted == address
            new_gain, new_move = gain.copy(), movement.copy()
            moves = prior + affected * (1 - 2 * old_output)
            new_gain[index] = (moves * wish[:, unit, None]).mean(axis=0)
            new_move[index] = (np.abs(moves) * tv[:, unit, None]).mean(axis=0)
            new_budget = _budgets(new_gain, new_move)
            distance = 1 if immediate[unit, address] else 2 if second[unit, address] else None
            records.append({
                "key": (_RECEIVING, int(unit * table_size + address)), "receiver": unit,
                "address": int(address), "nearest_mixer_radius": distance,
                "altered_mixer_interventions": int(affected.any(axis=0).sum()),
                "altered_score_interventions": int(affected.any(axis=0).sum()) if geometry.coefficients[:, unit].any() else 0,
                "gain_at_tv_budgets": new_budget,
                "delta_gain_at_tv_budgets": [new - old for new, old in zip(new_budget, old_budget, strict=True)],
                "ranking_score": float(sum(new_budget) - sum(old_budget)),
            })
    return old_budget, records


def _state(path, task):
    archive = load_checkpoint(path)
    threshold = archive.configuration["threshold"]
    return archive, Interventions(
        trainer_for(archive.model, threshold, state=archive.state, adaptation=archive.adaptation),
        task.inputs, task.targets,
    )


def _global_frontier(geometry):
    gain, motion = _elementary(geometry)
    return _frontier(np.r_[0., motion], np.r_[0., gain], [[], *geometry.parameters])


def _local_frontier(geometry, region):
    gain = -geometry.loss_jacobian[region].mean(axis=0)
    motion = np.abs(geometry.probability_jacobian[~region]).sum(axis=-1).mean(axis=0) / 2
    frontier = _frontier(np.r_[0., motion], np.r_[0., gain], [[], *geometry.parameters])
    return {"repair_frontier": frontier, "best_region_gain_at_preservation_tv_budgets": _budgets(gain, motion)}


def _repair_region(geometry, task):
    if not task.soft:
        wrong = geometry.scores.argmax(axis=1) != task.targets
        if wrong.any() and not wrong.all():
            return wrong, "errors on the exact teacher’s behavioral specification"
    errors = np.abs(geometry.probabilities[:, 1] - task.targets[:, 1]) if task.soft else geometry.loss
    region = np.zeros(len(errors), dtype=bool)
    region[np.argsort(-errors, kind="stable")[:len(errors) // 4]] = True
    return region, "largest-loss quarter" if not task.soft else "largest-absolute-error quarter"


def _model_hash(trainer):
    model = trainer.snapshot()[0]
    return sha256(json.dumps(model_to_payload(model), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _frontier_report(trainer, task):
    geometry = Interventions(trainer, task.inputs, task.targets)
    _, proposal = _proposal_summary(geometry, task, np.arange(len(task.inputs)))
    return {"available": proposal, "frontier": _global_frontier(geometry)}


def _continue(label, source, task, passes, output, *, seed, threshold=2, repair_region=None, resume=False):
    """Use the existing simultaneous learner with explicit restart semantics."""
    dataset = {"domain": task.specification(), "full_domain_observation": True, "examples_per_exposure": len(task.targets)}
    config = {"arm": label, "task": task.name, "width": source.hidden_widths[0], "seed": seed,
              "threshold": threshold, "policy": "statistical", "backward": "additive", "objective": "count"}
    start_path = output / f"{label}-e000.npz"
    checkpoints = output.glob(f"{label}-e*.npz") if resume else ()
    prior_path = max(checkpoints, default=None)
    prior = load_checkpoint(prior_path, configuration=config, dataset=dataset) if prior_path else None
    trainer = trainer_for(source, threshold, seed=seed) if prior is None else trainer_for(
        prior.model, threshold, state=prior.state, adaptation=prior.adaptation, seed=seed)
    origin = trainer_for(source, threshold, seed=seed)
    start_hash = _model_hash(origin)
    history = [] if prior is None else list(prior.history)
    if prior is not None and (prior.initial["starting_model_sha256"] != start_hash or len(history) > passes):
        raise ValueError("continuation checkpoint differs from the requested refactoring arm or budget")
    current = trainer.forward(task.inputs)
    initial = evaluate(current.head.scores, task.targets) if prior is None else prior.initial["initial"]
    previous_commits = ({name: np.array(v, dtype=np.int32) for name, v in prior.initial["last_commits"].items()}
                        if prior is not None else {})
    seen = {row["executable_sha256"]: row["pass"] for row in reversed(history)}
    seen[start_hash] = 0
    cumulative = history[-1]["cumulative_committed"] if history else 0
    cpu = history[-1]["training_cpu_seconds"] if history else 0.
    wall = history[-1]["training_wall_seconds"] if history else 0.

    def save(path):
        metadata = {"initial": initial, "starting_model_sha256": start_hash,
                    "last_commits": {name: arr.tolist() for name, arr in previous_commits.items()}}
        save_checkpoint(path, trainer, config, dataset, metadata, history)

    if prior is None:
        save(start_path)
        save_model(source, output / f"{label}-starting.json")
    inputs, targets = task.inputs, task.targets
    indices = np.arange(len(inputs))
    origin_scores = origin.forward(inputs).head.scores
    origin_loss = losses(origin_scores, targets)
    origin_prob = probability(origin_scores)
    for pass_number in range(len(history) + 1, passes + 1):
        before = Interventions(trainer, inputs, targets)
        previous_examples = (pass_number - 1) * len(inputs)
        clock, start = process_time(), perf_counter()
        update = trainer.step((inputs, targets))
        cpu += process_time() - clock
        wall += perf_counter() - start
        row = _phase(update, pass_number, previous_examples, pass_number * len(inputs), previous_commits)
        revised = trainer.forward(inputs)
        row.update(_change(current, revised, task, indices))
        cumulative += row["committed"]
        digest = _model_hash(trainer)
        row.update({"pass": pass_number, "cumulative_committed": cumulative, "executable_sha256": digest,
                    "optimizer_sha256": _adaptation_fingerprint(trainer), "training_cpu_seconds": cpu,
                    "training_wall_seconds": wall, "training_objective_traces": pass_number,
                    "full_domain": evaluate(revised.head.scores, targets),
                    "recurrence_after_edit": seen.get(digest) if row["committed"] else None})
        seen.setdefault(digest, pass_number)
        if row["committed"]:
            keys = [(family, int(index)) for family, state in update.entries.items()
                    for index in np.flatnonzero(state.accepted)]
            details = proposal_diagnostics(before, keys, verify=True)
            if not np.isclose(row["full_gain"], details["joint_gain"], rtol=0, atol=1e-12):
                raise AssertionError("published gain disagrees with exact modular composition")
            row["actual_proposal"] = details
            row["selected_equivalence"] = equivalence(before, keys, sample_groups=0)
        if repair_region is not None:
            region_gains = origin_loss - losses(revised.head.scores, targets)
            movement = total_variation(origin_prob, probability(revised.head.scores))
            row["regional_vs_start"] = {"improvement_region_gain": float(region_gains[repair_region].mean()),
                                        "preservation_region_tv": float(movement[~repair_region].mean()),
                                        "preservation_region_loss_gain": float(region_gains[~repair_region].mean())}
        if pass_number in _DIAGNOSTIC_PASSES or pass_number == passes:
            row["diagnostics_after_update"] = _frontier_report(trainer, task)
        history.append(row)
        current = revised
    final_path = output / f"{label}-e{passes:03d}.npz"
    save(final_path)
    save_model(trainer.snapshot()[0], output / f"{label}-final.json")
    return {"configuration": config, "initial": initial, "history": history,
            "starting_checkpoint": str(start_path), "checkpoint": str(final_path),
            "starting_executable": str(output / f"{label}-starting.json"),
            "final_executable": str(output / f"{label}-final.json"),
            "training_cpu_seconds": cpu, "training_wall_seconds": wall, "worker_peak_rss_kib": getrusage(RUSAGE_SELF).ru_maxrss,
            "optimizer_array_bytes": sum(part.nbytes for state in trainer.adaptation.states.values()
                                         for part in (state.signed, state.squared, state.exponent)),
            "scientific_objective": "FP64 count CE reports with unchanged FP32 magnitude learner"}


def _models():
    return [
        ("teacher", 16, 42, 300), ("teacher", 32, 42, 100), ("teacher", 128, 42, 300),
        ("triangle", 64, 43, 300), ("triangle", 128, 42, 100),
    ]


def _conditional_comparison(geometry, alternative, task, region, keys):
    old = geometry.trainer.model
    altered = alternative.trainer.model
    return {
        "same_examined_coordinate_keys": keys,
        "original": enumerate_subcube(old, task.inputs, task.targets, keys, repair_region=region),
        "candidate": enumerate_subcube(altered, task.inputs, task.targets, keys, repair_region=region),
    }


def refactoring_panel(checkpoints, output, passes, *, resume=False):
    sources = tasks()
    search, choices = [], []

    def inspect(states, stage):
        for name, width, seed, exposure in states:
            path = _checkpoint(checkpoints, name, width, seed, exposure)
            _, geometry = _state(path, sources[name])
            baseline, candidates = _neutral_candidates(geometry)
            choices.extend((row["ranking_score"], len(search), row["key"], row)
                           for row in candidates if row["ranking_score"] > _TOLERANCE)
            search.append({"source": str(path), "stage": stage, "task": name, "width": width,
                           "seed": seed, "archived_exposure": exposure,
                           "baseline_gain_at_tv_budgets": baseline, "neutral_addresses": candidates})

    initial_models = _models()
    inspect(initial_models, "selected mature states from the preceding study")
    if not choices:
        additional = ((name, width, seed, 100) for name in ("teacher", "triangle")
                      for width in WIDTHS for seed in (42, 43, 44))
        inspect((case for case in additional if case not in initial_models), "expanded pass-100 archive")
    if not choices:
        raise ValueError("no examined state admits a beneficial neutral elementary-frontier refactoring")
    _, source_index, key, targeted = max(choices, key=lambda row: (row[0], -row[1], -row[2][1]))
    source = search[source_index]
    source_path = Path(source["source"])
    name, width, seed, exposure = (source[field] for field in ("task", "width", "seed", "archived_exposure"))
    task = sources[name]
    archive, retained = _state(source_path, task)
    original_model = archive.model
    state = Interventions(trainer_for(original_model, seed=seed), task.inputs, task.targets)
    candidates = [row for row in search[source_index]["neutral_addresses"] if row["key"] != key]
    match = [
        ("same receiver and reachability radius",
         lambda row: row["receiver"] == targeted["receiver"] and row["nearest_mixer_radius"] == targeted["nearest_mixer_radius"]),
        ("same reachability radius and readout activity",
         lambda row: row["nearest_mixer_radius"] == targeted["nearest_mixer_radius"] and bool(
             state.coefficients[:, row["receiver"]].any()) == bool(state.coefficients[:, targeted["receiver"]].any())),
        ("any other neutral receiving address", lambda row: True),
    ]
    for category, predicate in match:
        cohort = [row for row in candidates if predicate(row)]
        if cohort:
            random = cohort[int(np.random.default_rng(_MATCH_SEED).integers(len(cohort)))]
            break
    else:
        raise ValueError("the selected executable has no other neutral receiving address to match")
    programs = {"original": original_model, "matched-neutral": flip_model(original_model, [random["key"]]),
                "frontier-neutral": flip_model(original_model, [key])}
    area, area_source = _repair_region(state, task)
    original_gain, original_motion = _elementary(state)
    alternatives = {}
    original_front = _budgets(original_gain, original_motion)
    report_rows = []
    for label, model in programs.items():
        # The neutral certificate uses a second, independent packed executor.
        hidden, score = packed_scores(model, task.inputs)
        if not np.array_equal(hidden, state.hidden) or not np.array_equal(score, state.scores):
            raise AssertionError("neutral refactoring changed the packed hidden outputs or class scores")
        diagnostic = Interventions(trainer_for(model, seed=seed), task.inputs, task.targets)
        alternatives[label] = diagnostic
        gain, movement = _elementary(diagnostic)
        report_rows.append({
            "arm": label, "verified_hidden_and_scores": True,
            "gain_at_tv_budgets": _budgets(gain, movement),
            "delta_gain_at_tv_budgets": [new - old for new, old in zip(_budgets(gain, movement), original_front, strict=True)],
            "changed_hidden_jacobian_columns": int(np.any(diagnostic.hidden_delta != state.hidden_delta, axis=0).sum()),
            "changed_score_jacobian_columns": int(np.any(diagnostic.score_jacobian != state.score_jacobian, axis=(0, 2)).sum()),
            "beneficial_edits": int((gain > _TOLERANCE).sum()), "elementary_frontier": _global_frontier(diagnostic),
            "repair_region": _local_frontier(diagnostic, area), "fresh_history_proposal": _frontier_report(diagnostic.trainer, task)["available"],
        })
    selected = alternatives["frontier-neutral"]
    updated_gain, updated_motion = _elementary(selected)
    if not np.allclose(_budgets(updated_gain, updated_motion), targeted["gain_at_tv_budgets"], rtol=0, atol=1e-12):
        raise AssertionError("refactored front under full replay disagrees with the oracle rank")
    # Sample the same coordinate subset before and after the refactor. Exclude
    # its latent coordinate so the neighborhood can expose a different shell.
    budget = _TV_BUDGETS[int(np.argmax(targeted["delta_gain_at_tv_budgets"]))]
    feasible = np.flatnonzero(updated_motion <= budget)
    best = int(feasible[np.argmax(updated_gain[feasible])])
    witness_key = state.parameters[best]
    ranked = sorted(range(len(state.parameters)), key=lambda i: (-(updated_gain[i] - original_gain[i]), i))
    fixed_keys = [witness_key, *[state.parameters[i] for i in ranked
                                if state.parameters[i] not in (key, random["key"], witness_key)][:5]]
    comparison = _conditional_comparison(state, selected, task, area, fixed_keys)
    neutral_path = {
        "neutral_edit": key, "subsequent_edit": witness_key,
        "gain_of_subsequent_edit_before": float(original_gain[best]),
        "gain_of_subsequent_edit_after": float(updated_gain[best]),
        "tv_budget": budget, "subsequent_edit_tv_before": float(original_motion[best]),
        "subsequent_edit_tv_after": float(updated_motion[best]),
        "simultaneous_pair_gain_before_refactoring": float((state.loss - state.apply([key, witness_key]).loss).mean()),
    }
    runs = [_continue(label, model, task, passes, output, seed=seed, repair_region=area, resume=resume)
            for label, model in programs.items()]
    return {
        "protocol": {"task": task.name, "width": width, "seed": seed, "archived_exposure": exposure,
                     "new_exposures": passes, "observations_per_exposure": len(task.targets), "threshold": 2,
                     "matched_fresh_histories": True, "neutral_match_seed": _MATCH_SEED, "tv_budgets": _TV_BUDGETS},
        "reference_checkpoint": str(source_path), "search": search, "selected_refactor": targeted,
        "random_neutral": random, "random_match": category, "random_match_cohort_size": len(cohort),
        "fixed_repair_region": {"indices": np.flatnonzero(area).tolist(), "definition": area_source},
        "individual_state_diagnostics": report_rows, "conditional_cube": comparison, "neutral_path_witness": neutral_path,
        "archived_original_history_proposal": _frontier_report(retained.trainer, task)["available"], "continuations": runs,
    }


def capacity_panel(checkpoints):
    sources = tasks()
    records = []
    schedule = [(name, width, 42, exposure, 2) for name in ("teacher", "triangle") for width in WIDTHS
                for exposure in (0, 20, 100)]
    schedule.extend((("interval", 32, 42, 300, 2), ("teacher", 16, 42, 300, 2), ("teacher", 128, 42, 300, 2),
                     ("triangle", 64, 43, 100, 2), ("triangle", 64, 43, 300, 2),
                     ("triangle", 64, 43, 300, 4)))
    for name, width, seed, exposure, threshold in schedule:
        source = _checkpoint(checkpoints, name, width, seed, exposure, threshold)
        _, geometry = _state(source, sources[name])
        fingerprint = _adaptation_fingerprint(geometry.trainer)
        measurement = capacity(geometry, sources[name].targets)
        if _adaptation_fingerprint(geometry.trainer) != fingerprint:
            raise AssertionError("read-only capacity diagnostic modified history")
        records.append({"task": name, "width": width, "seed": seed, "archived_exposure": exposure,
                        "threshold": threshold, "source": str(source), **measurement})
    return {"radii": [0, 1, 2], "time_horizon": "occupied and visited under each frozen full domain",
            "records": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", default=Path("experiments/results/step126-checkpoints"), type=Path)
    parser.add_argument("--capacity-output", default=Path("experiments/results/step127-capacity.json.gz"), type=Path)
    parser.add_argument("--output", default=Path("experiments/results/step127-refactor.json.gz"), type=Path)
    parser.add_argument("--dest", default=Path("experiments/results/step127-refactor-checkpoints"), type=Path)
    parser.add_argument("--passes", type=int, default=100)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--panel", choices=("both", "capacity", "refactor"), default="both")
    args = parser.parse_args()
    if args.passes < 1:
        parser.error("passes must be positive")
    if args.panel in ("capacity", "both"):
        write_report(args.capacity_output, capacity_panel(args.checkpoints))
    if args.panel in ("refactor", "both"):
        args.dest.mkdir(parents=True, exist_ok=True)
        write_report(args.output, refactoring_panel(args.checkpoints, args.dest, args.passes, resume=args.resume))


if __name__ == "__main__":
    main()
