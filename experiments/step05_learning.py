"""Paired native discrete optimizer experiments on fixed replica architectures."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import gzip
import json
from math import isfinite
from pathlib import Path
import platform
from random import Random
from statistics import mean
from time import perf_counter, process_time

from lrp import Program, forward
from lrp.dag_credit import consensus_credit
from lrp.learning import replace_tables
from lrp.margin import margin_supervision, score_margin
from lrp.optimization import OptimizerState, accept_update, entry_evidence, initialize_state, propose_update
from lrp.overparameterization import ReplicaArchitecture, expand_program

from .step02_tasks import layers
from .step03_tasks import Task
from .step04_learning import (
    RANDOM, ROUTING_SEED, SEARCH_OFFSET, SNAPSHOT_STEPS, UPDATE_CHECKPOINTS,
    Work, _fingerprint, _logical_loss, _population_changes, _prediction_changes, _validate_initial,
    _score as score_tree,
)
from .step05_tasks import study_tasks, verify_embedding


OBJECTIVES = ("hard", "minimal", "robust", "population")
POLICIES = ("monotonic", "unconditional")
THRESHOLDS = ("immediate", "weak", "moderate", "strong")
DEVELOPMENT = ("parity9_free", "shared_reconvergent")
CONFIRMATION = ("confirm_reconvergent_a", "confirm_reconvergent_b", "adder4", "shared_partial")
BASE_SEEDS = dict(pilot=20264000, a=20264000, b=20264000, c=20265500, capacity=20266000, narrow=20266000, long=20267000)
RECORD_FIELDS = (
    "before_objective", "candidate_objective", "before_logical", "candidate_logical",
    "before_population", "candidate_population", "accepted", "changed_entries",
    "changed_cells", "changed_predictions", "became_correct", "became_incorrect",
    "nonzero_entries", "pressure_entries", "pressure_max", "pressure_state_changed",
    "accepted_reversals", "new_best_after_worsening", "cpu_seconds",
    "mean_abs_population_score_change", "population_score_change_variance",
)


@dataclass(frozen=True)
class Scored:
    program: Program
    trace: tuple[int, ...]
    predictions: tuple[int, ...]
    logical: int
    population: int
    objective: int
    counts: tuple[tuple[int, ...], ...] | None
    vote_histogram: tuple[int, ...] | None


@dataclass(frozen=True)
class Variant:
    objective: str = "hard"
    policy: str = "monotonic"
    inertia: str = "immediate"


@dataclass(frozen=True)
class Condition:
    task: str
    replicas: int = 9
    family: str = "interconnected"
    aggregation: str = "flat"
    variant: Variant = field(default_factory=Variant)
    method: str = "consensus"
    schedule: str = "full"


def margin_for(objective: str, k: int) -> int | None:
    """Resolve the named count objective to its required correct votes."""
    return {"hard": None, "minimal": (k + 1) // 2, "robust": (3 * k + 3) // 4, "population": k}[objective]


def threshold_for(inertia: str, rows: int) -> int:
    """Resolve one fixed batch-relative threshold for the full run."""
    return max(1, {"immediate": 1, "weak": (rows + 15) // 16, "moderate": (rows + 3) // 4, "strong": rows}[inertia])


def score_program(task: Task, arch: ReplicaArchitecture, program: Program, margin: int | None, work: Work) -> Scored:
    """Evaluate a Boolean program without consulting optimizer state."""
    if arch.aggregation == "tree" or arch.replicas == 1:
        result = score_tree(task, arch, program, work)
        histogram = None
        if arch.replicas == 1:
            pairs = task.observed.bit_count() * len(task.targets)
            histogram = (result.logical, pairs - result.logical)
        return Scored(program, result.trace, result.predictions, result.logical, result.population,
                      result.logical, None, histogram)
    trace = forward(program, task.inputs, task.size)
    work.forward_luts += len(program.cells)
    started = process_time()
    result = score_margin(arch, trace, task.targets, task.size, task.observed, margin=margin)
    work.external_aggregation_cpu += process_time() - started
    return Scored(program, trace, result.predictions, result.hard_loss, result.population_loss,
                  result.objective_loss, result.counts, result.correct_vote_histogram)


def propose_global(
    task: Task, arch: ReplicaArchitecture, state: OptimizerState, score: Scored,
    margin: int | None, threshold: int, work: Work, cut: tuple[int, ...] | None = None,
) -> tuple[OptimizerState, tuple[tuple[int, ...], ...]]:
    """Use one forward trace and one consensus pass to update the complete state."""
    started = process_time()
    if arch.aggregation == "tree":
        targets, masks = arch.supervision(score.trace, task.targets, task.size, task.observed)
    else:
        targets, masks = margin_supervision(
            arch, score.trace, task.targets, task.size, task.observed, counts=score.counts, margin=margin,
        )
        if arch.replicas > 1:
            work.external_aggregation_cpu += process_time() - started
    preferences = consensus_credit(state.program, score.trace, targets, task.size, masks, work=work.credit)
    evidence = entry_evidence(state.program, score.trace, preferences, arch.trainable, task.size, work=work.credit)
    if cut is not None:
        allowed = set(cut)
        evidence = tuple(values if index in allowed else (0,) * 8
                         for index, values in zip(arch.trainable, evidence, strict=True))
    work.proposals += 1
    return propose_update(state, arch.trainable, evidence, threshold), evidence


def _random_candidate(state, arch, method, rng, work):
    trainable = arch.trainable
    if method == "restart":
        tables = {index: rng.randrange(256) for index in trainable}
    else:
        index = rng.choice(trainable)
        previous = state.program.cells[index - state.program.n_inputs].table
        tables = {index: previous ^ (1 << rng.randrange(8)) if method == "random_entry" else rng.randrange(256)}
    work.proposals += 1
    return OptimizerState(replace_tables(state.program, tables), state.pressures)


def _snapshot(state: OptimizerState, step: int) -> dict:
    return {"step": step, "tables": _fingerprint(state.program), "pressures": state.pressures}


def _point(score: Scored, task: Task, save_tables: bool) -> dict:
    return {
        "objective": score.objective, "logical": score.logical, "population": score.population,
        "heldout": _logical_loss(score.predictions, task.targets, task.held_out) if task.held_out else None,
        "correct_vote_histogram": score.vote_histogram,
        "tables": _fingerprint(score.program) if save_tables else None,
    }


def _endpoint(current, best_objective, best_decoded, task, save_tables):
    return {
        key: _point(value, task, save_tables)
        for key, value in zip(
            ("current", "best_objective", "best_decoded"), (current, best_objective, best_decoded), strict=True,
        )
    }


def _vote_histogram(task: Task, arch: ReplicaArchitecture, score: Scored) -> tuple[int, ...]:
    """Measure actual votes for hierarchical regressions outside training timing."""
    if score.vote_histogram is not None:
        return score.vote_histogram
    return score_margin_for_tree(task, arch, score.trace)


def score_margin_for_tree(task: Task, arch: ReplicaArchitecture, trace: tuple[int, ...]) -> tuple[int, ...]:
    from lrp.overparameterization import population_counts

    distribution = [0] * (arch.replicas + 1)
    rows = tuple(index for index in range(task.size) if (task.observed >> index) & 1)
    for counts, target in zip(population_counts(arch, trace, task.size), task.targets, strict=True):
        for row in rows:
            correct = counts[row] if (target >> row) & 1 else arch.replicas - counts[row]
            distribution[correct] += 1
    return tuple(distribution)


def train(
    task: Task, arch: ReplicaArchitecture, *, objective: str = "hard", policy: str = "monotonic",
    threshold: int = 1, method: str = "consensus", schedule: str = "full", seed: int = 20264000,
    max_updates: int = 100, cpu_budgets: tuple[float, ...] = (0.01, 0.1), cpu_guard: float = 0.4,
    initial_program: Program | None = None, snapshots: bool = False,
) -> dict:
    """Follow one trajectory and retain separate current and training-selected states."""
    if (objective not in OBJECTIVES or policy not in POLICIES or method not in ("consensus", *RANDOM)
            or schedule not in ("full", "layer") or threshold <= 0):
        raise ValueError("invalid optimizer configuration")
    if arch.aggregation == "tree" and objective != "hard":
        raise ValueError("hierarchical majority is a hard-loss regression control")
    if method in RANDOM and (policy, schedule, threshold, objective) != ("monotonic", "full", 1, "hard"):
        raise ValueError("search baselines use guarded full hard loss without pressure")
    if max_updates <= 0 or not cpu_budgets or not isfinite(cpu_guard) or any(
        not isfinite(budget) or budget <= 0 or budget > cpu_guard for budget in cpu_budgets
    ):
        raise ValueError("invalid training or CPU limits")

    started_cpu, started_wall = process_time(), perf_counter()
    rng, work = Random(seed + SEARCH_OFFSET), Work()
    margin = margin_for(objective, arch.replicas)
    initial = initial_program if initial_program is not None else arch.initialize(seed)
    if initial_program is not None:
        _validate_initial(arch.template, initial, arch.trainable)
    state = initialize_state(initial, arch.trainable)
    score = score_program(task, arch, initial, margin, work)
    cuts = layers(initial, arch.trainable) if schedule == "layer" else (None,)
    if not cuts or not arch.trainable:
        raise ValueError("training requires trainable cells")
    initial_cpu = process_time() - started_cpu
    initial_score = best_objective = best_decoded = score
    initial_point = (score, score, score)
    cpu_limits = sorted(set(cpu_budgets))
    cpu_points = {limit: initial_point if initial_cpu <= limit else None for limit in cpu_limits}
    update_points = {0: initial_point}
    selected = sorted({point for point in UPDATE_CHECKPOINTS if point <= max_updates} | {max_updates})
    visited = {(0, state.fingerprint()): 0}
    seen_programs = {_fingerprint(state.program): state.pressures}
    records, archived, pending_stats = [], {}, []
    metrics, evidence_hist, pressure_hist, time_between_flips = Counter(), Counter(), Counter(), Counter()
    last_flip = {}
    finish, cycle_length, elapsed = "budgets", None, initial_cpu
    seen_worsening = False
    target_error = task.observed.bit_count() * len(task.targets) // 16
    threshold_step = 0 if score.logical <= target_error else None
    threshold_time = initial_cpu if threshold_step == 0 else None
    first_decoded_zero = 0 if score.logical == 0 else None
    first_objective_zero = 0 if score.objective == 0 else None
    while score.objective:
        step = len(records)
        if step >= max_updates and elapsed >= cpu_limits[-1]:
            break
        if elapsed >= cpu_guard:
            finish = "cpu_guard"
            break
        before = score
        old_program = state.program
        if method == "consensus":
            candidate_state, evidence = propose_global(
                task, arch, state, score, margin, threshold, work, cuts[step % len(cuts)],
            )
        else:
            candidate_state = _random_candidate(state, arch, method, rng, work)
            evidence = ()
        old_tables, new_tables = _fingerprint(old_program), _fingerprint(candidate_state.program)
        flips = tuple((index, a ^ b) for index, (a, b) in enumerate(zip(old_tables, new_tables, strict=True)) if a != b)
        changed_entries = sum(bits.bit_count() for _, bits in flips)
        candidate = before
        if flips:
            candidate = score_program(task, arch, candidate_state.program, margin, work)
            work.candidate_evaluations += 1
        prior_pressures = state.pressures
        next_state, accepted = accept_update(
            state, candidate_state, before.objective, candidate.objective,
            unconditional=policy == "unconditional",
        )
        pressure_changed = prior_pressures != candidate_state.pressures
        reversals = 0
        if accepted:
            state, score = next_state, candidate
            if method == "consensus":
                for cell, mask in flips:
                    while mask:
                        bit = mask & -mask
                        entry = (cell, bit)
                        if entry in last_flip:
                            time_between_flips[step - last_flip[entry]] += 1
                            reversals += 1
                        last_flip[entry] = step
                        mask ^= bit
        raw_delta = candidate.objective - before.objective
        if raw_delta > 0:
            metrics["worsening_proposals"] += 1
            metrics["worsening_objective_sum"] += raw_delta
            if accepted:
                metrics["temporary_worsening"] += 1
                metrics["accepted_worsening_objective_sum"] += raw_delta
        new_best_after_worsening = seen_worsening and score.logical < best_decoded.logical
        if new_best_after_worsening:
            metrics["new_decoded_best_after_worsening"] += 1
            seen_worsening = False
        if raw_delta > 0 and accepted:
            seen_worsening = True
        if (score.objective, score.logical) < (best_objective.objective, best_objective.logical):
            best_objective = score
        if (score.logical, score.objective) < (best_decoded.logical, best_decoded.objective):
            best_decoded = score
        metrics["accepted" if accepted else "rejected"] += 1
        metrics["neutral"] += raw_delta == 0
        metrics["unchanged_executable"] += not flips or not accepted
        metrics["quiet_pressure_updates"] += accepted and not flips and pressure_changed
        metrics["changed_entries"] += changed_entries if accepted else 0
        metrics["reversals"] += reversals
        if method == "consensus":
            metrics["entries_processed"] += 8 * len(arch.trainable)
            metrics["threshold_crossings"] += changed_entries
            if accepted and flips and best_decoded.logical < initial_score.logical:
                metrics["accepted_flipping_updates_after_improvement"] += 1
        if method == "consensus" and snapshots and step in SNAPSHOT_STEPS:
            archived[str(step)] = {
                **_snapshot(OptimizerState(old_program, prior_pressures), step),
                "proposed_tables": new_tables, "proposed_pressures": candidate_state.pressures,
                "raw_candidate_objective": candidate.objective, "accepted": accepted,
            }
        repeated = None
        if method == "consensus":
            tables = _fingerprint(state.program)
            key = ((step + 1) % len(cuts), state.fingerprint())
            repeated = visited.get(key)
            if tables in seen_programs:
                metrics["repeated_executable"] += 1
                metrics["repeated_executable_different_state"] += seen_programs[tables] != state.pressures
            seen_programs[tables] = state.pressures
            visited[key] = step + 1

        elapsed = process_time() - started_cpu
        done = step + 1
        if threshold_step is None and best_decoded.logical <= target_error:
            threshold_step, threshold_time = done, elapsed
        if first_decoded_zero is None and score.logical == 0:
            first_decoded_zero = done
        if first_objective_zero is None and score.objective == 0:
            first_objective_zero = done
        point = score, best_objective, best_decoded
        if done in selected:
            update_points[done] = point
        for budget in cpu_limits:
            if elapsed <= budget:
                cpu_points[budget] = point
        records.append((before.objective, candidate.objective, before.logical, candidate.logical,
                        before.population, candidate.population, accepted, changed_entries, len(flips),
                        None, None, None, None, None, None, pressure_changed, reversals,
                        new_best_after_worsening, elapsed, None, None))
        pending_stats.append((before, candidate, evidence, candidate_state.pressures))
        if score.objective == 0:
            finish = "exact_objective"
            break
        if repeated is not None:
            cycle_length = done - repeated
            finish = "nonzero_fixed_point" if cycle_length == 1 else "nonzero_cycle"
            break

    cpu_seconds, wall_seconds = process_time() - started_cpu, perf_counter() - started_wall
    terminal = finish in ("exact_objective", "nonzero_fixed_point", "nonzero_cycle") or not score.objective
    if not score.objective:
        finish = "exact_objective"
    if terminal:
        for point in selected:
            if point > len(records):
                update_points[point] = (score, best_objective, best_decoded)
    if snapshots:
        archived.setdefault("0", _snapshot(initialize_state(initial, arch.trainable), 0))
        archived["final"] = _snapshot(state, len(records))

    # Diagnostics are kept outside optimizer timing and never affect selection.
    for index, (before, candidate, evidence, pressures) in enumerate(pending_stats):
        values = list(records[index])
        changed, corrected, harmed = _prediction_changes(task, before, candidate, Work())
        informative, pressureful, pressure_max = 0, 0, 0
        for values_by_cell in evidence:
            for value in values_by_cell:
                evidence_hist[("+" if value > 0 else "-" if value < 0 else "0") + str(abs(value).bit_length())] += 1
                informative += value != 0
        if method == "consensus":
            for values_by_cell in pressures:
                for pressure in values_by_cell:
                    pressure_hist[pressure.bit_length()] += 1
                    pressureful += pressure > 0
                    pressure_max = max(pressure_max, pressure)
        values[9:15] = changed, corrected, harmed, informative, pressureful, pressure_max
        if method == "consensus":
            values[19:21] = _population_changes(task, arch, before, candidate)
        records[index] = tuple(values)

    save_tables = snapshots or (arch.replicas == 1 and method == "consensus")
    last = (score, best_objective, best_decoded)
    update_endpoint = update_points.get(max_updates, last)
    return {
        "task": task.name, "replicas": arch.replicas, "family": arch.family, "aggregation": arch.aggregation,
        "objective": objective, "margin": margin, "policy": policy, "threshold": threshold,
        "method": method, "schedule": schedule, "seed": seed, "routing_seed": arch.routing_seed,
        "trainable_cells": len(arch.trainable), "fixed_cells": arch.fixed_count, "updates": len(records),
        "observed_logical_pairs": task.observed.bit_count() * len(task.targets),
        "heldout_logical_pairs": task.held_out.bit_count() * len(task.targets),
        "initial_cpu_seconds": initial_cpu, "cpu_seconds": cpu_seconds, "wall_seconds": wall_seconds,
        "stop_reason": finish, "cycle_length": cycle_length,
        "initial": {**_point(initial_score, task, save_tables),
                    "correct_vote_histogram": _vote_histogram(task, arch, initial_score)},
        "terminal": _endpoint(*last, task, save_tables),
        "checkpoints_updates": {point: _endpoint(*value, task, save_tables) for point, value in update_points.items()},
        "checkpoint_update_budget": _endpoint(*update_endpoint, task, save_tables),
        "update_endpoint_complete": max_updates in update_points,
        "checkpoints_cpu": {str(limit): _endpoint(*point, task, save_tables) if point is not None else None
                            for limit, point in cpu_points.items()},
        "cpu_endpoint_complete": {str(limit): point is not None and (elapsed >= limit or terminal)
                                  for limit, point in cpu_points.items()},
        "limit_error": target_error, "updates_to_threshold": threshold_step, "cpu_to_threshold": threshold_time,
        "updates_to_decoded_zero": first_decoded_zero, "updates_to_objective_zero": first_objective_zero,
        "final_vote_histogram": _vote_histogram(task, arch, score),
        "metrics": dict(metrics), "work": work.counts(),
        "evidence_histogram_signed_log2": evidence_hist, "pressure_histogram_log2": pressure_hist,
        "time_between_flips": time_between_flips, "snapshots": archived, "records": records,
    }


def selected_variants(source: Path | None) -> tuple[Variant, ...]:
    """Choose development variants by their mean normalized 100 ms decoded loss."""
    if source is None:
        return (Variant("minimal", "unconditional"), Variant("minimal", "unconditional", "weak"))
    with gzip.open(source, "rt", encoding="utf-8") as stream:
        archive = json.load(stream)
    if archive["protocol"]["preset"] != "b":
        raise ValueError("the selection archive must contain Stage B development runs")
    scores = defaultdict(list)
    for row in archive["runs"]:
        key = Variant(row["objective"], row["policy"], row["inertia"])
        endpoint = row["checkpoints_cpu"].get("0.1")
        if row["cpu_endpoint_complete"].get("0.1") and endpoint is not None:
            scores[key].append(endpoint["best_decoded"]["logical"] / row["observed_logical_pairs"])
    options = tuple(key for key in scores if key.objective != "hard")
    if not options:
        raise ValueError("selection needs completed 100 ms graded development endpoints")
    ranking = lambda key: (mean(scores[key]), THRESHOLDS.index(key.inertia), POLICIES.index(key.policy))
    immediate = min((key for key in options if key.inertia == "immediate"), key=ranking)
    with_pressure = min((key for key in options if key.inertia != "immediate"), key=ranking)
    return immediate, with_pressure


def conditions(preset: str, picked: tuple[Variant, ...]) -> tuple[Condition, ...]:
    """Build paired stages with designated development and confirmation seeds."""
    hard = Variant()
    if preset in ("pilot", "a"):
        objective_policy = [
            Condition(task, variant=Variant(objective, policy))
            for task in DEVELOPMENT for objective in OBJECTIVES for policy in POLICIES
        ]
        controls = [
            Condition("parity9_free", k, "interconnected" if k != 1 else "independent", "tree",
                      Variant("hard", policy))
            for k in (1, 27) for policy in POLICIES
        ]
        controls.extend(Condition("parity9_free", 27, variant=Variant("hard", policy)) for policy in POLICIES)
        if preset == "pilot":
            controls.extend(Condition("shared_reconvergent", variant=Variant("minimal", policy, "weak"))
                            for policy in POLICIES)
        return tuple(objective_policy + controls)
    if preset == "b":
        return tuple(
            Condition(task, variant=Variant(objective, policy, inertia))
            for task in DEVELOPMENT for objective in ("hard", "minimal", "robust") for policy in POLICIES
            for inertia in THRESHOLDS
        )
    if preset == "c":
        variants = tuple(dict.fromkeys(
            (hard, Variant("hard", "unconditional"), *picked,
             *(Variant(option.objective, option.policy) for option in picked))
        ))
        main = [Condition(task, variant=variant) for task in CONFIRMATION for variant in variants]
        baselines = [
            Condition(task, k, "independent" if k == 1 else "interconnected", variant=hard, method=method)
            for task in CONFIRMATION for k in (1, 9) for method in RANDOM
        ]
        baselines.extend(Condition(task, 1, "independent", variant=hard, schedule="layer") for task in CONFIRMATION)
        return tuple(main + baselines)
    if preset in ("capacity", "narrow"):
        # At K=1 all margin objectives coincide, but optimizers with different policies or thresholds need distinct runs.
        selected = tuple(dict.fromkeys((hard, *picked, *(Variant(option.objective, option.policy) for option in picked))))
        return tuple(
            Condition("shared_reconvergent", k, family, variant=variant)
            for k in ((1,) if preset == "narrow" else (1, 3, 9, 27, 81))
            for family in (("independent",) if k == 1 else ("independent", "interconnected"))
            for variant in selected
        )
    return tuple(
        [
            Condition("shared_reconvergent", 81, variant=variant) for variant in (hard, *picked)
        ] + [
            Condition("shared_reconvergent", 1, "independent", variant=hard, method="random_entry"),
            Condition("shared_reconvergent", 1, "independent", variant=hard, method="restart"),
            Condition("parity9_free", 27, "interconnected", "tree", Variant("hard", "unconditional")),
        ]
    )


def _unique_conditions(plans, benchmarks):
    """Remove thresholds and margin targets duplicated by small batches or populations."""
    unique = {}
    for plan in plans:
        task = benchmarks[plan.task]
        resolved_margin = margin_for(plan.variant.objective, plan.replicas)
        # K=1 hard and all margin objectives give exactly the same loss and requests.
        # Retain their labels on optimizer confirmation/width comparisons so paired variant rows are directly addressable.
        key = (plan.task, plan.replicas, plan.family, plan.aggregation, resolved_margin,
               plan.variant.policy, threshold_for(plan.variant.inertia, task.observed.bit_count()),
               plan.method, plan.schedule)
        if plan.replicas == 1:
            key += (plan.variant.objective,)
        unique.setdefault(key, plan)
    return tuple(unique.values())


def run(preset, trials, max_updates, cpu_budgets, cpu_guard, seed, routing_seed, selection):
    """Construct and verify each architecture before its timed student runs."""
    start_cpu, start_wall = process_time(), perf_counter()
    benchmarks = study_tasks()
    picked = selected_variants(selection) if preset in ("c", "capacity", "narrow", "long") else ()
    plans = _unique_conditions(conditions(preset, picked), benchmarks)
    rows, configurations = [], []
    checked = {}
    for plan in plans:
        task, variant = benchmarks[plan.task], plan.variant
        key = plan.task, plan.replicas, plan.family, plan.aggregation
        if key not in checked:
            arch = expand_program(task.topology, plan.replicas, plan.family, plan.aggregation, routing_seed=routing_seed)
            topology_measurements = verify_embedding(task, arch)
            checked[key] = arch, topology_measurements
        arch, topology_measurements = checked[key]
        threshold = threshold_for(variant.inertia, task.observed.bit_count())
        configurations.append({
            **vars(plan), "variant": vars(variant), "threshold": threshold,
            "margin": margin_for(variant.objective, plan.replicas), "batch_size": task.size,
            "observed_rows": task.observed.bit_count(), "heldout_rows": task.held_out.bit_count(),
            "embedding_verified": True, "metadata": task.metadata, "connectivity": topology_measurements,
        })
        for trial in range(trials):
            row = train(
                task, arch, objective=variant.objective, policy=variant.policy, threshold=threshold,
                method=plan.method, schedule=plan.schedule, seed=seed + trial, max_updates=max_updates,
                cpu_budgets=cpu_budgets, cpu_guard=cpu_guard,
                snapshots=trial < 3 and plan.method == "consensus" and plan.schedule == "full",
            )
            row["inertia"] = variant.inertia
            rows.append(row)
    return {
        "environment": {"python": platform.python_version(), "platform": platform.platform()},
        "protocol": {
            "preset": preset, "seed": seed, "search_offset": SEARCH_OFFSET, "routing_seed": routing_seed,
            "trials": trials, "max_updates": max_updates, "cpu_budgets": cpu_budgets, "cpu_guard": cpu_guard,
            "record_fields": RECORD_FIELDS, "selection": selection.name if selection else None,
            "selected_variants": [vars(variant) for variant in picked],
            "tie_break": "choose first visited on exact score ties; secondary key is the other training score",
        },
        "conditions": configurations, "runs": rows,
        "cpu_seconds": process_time() - start_cpu, "wall_seconds": perf_counter() - start_wall,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=tuple(BASE_SEEDS), required=True)
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--max-updates", type=int, default=100)
    parser.add_argument("--cpu-budgets", type=float, nargs="+", default=[0.01, 0.1])
    parser.add_argument("--cpu-guard", type=float, default=0.4)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--routing-seed", type=int, default=ROUTING_SEED)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.trials <= 0 or args.max_updates <= 0 or not isfinite(args.cpu_guard) or any(
        not isfinite(budget) or budget <= 0 or budget > args.cpu_guard for budget in args.cpu_budgets
    ):
        parser.error("require positive finite budgets and trial count, with CPU budgets within the guard")
    data = run(
        args.preset, args.trials, args.max_updates, tuple(args.cpu_budgets), args.cpu_guard,
        BASE_SEEDS[args.preset] if args.seed is None else args.seed, args.routing_seed, args.selection,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if args.output.suffix == ".gz" else open
    with opener(args.output, "wt", encoding="utf-8") as stream:
        json.dump(data, stream, separators=(",", ":"), allow_nan=False)
    print(f"{len(data['runs'])} runs in {data['wall_seconds']:.2f}s written to {args.output}")


if __name__ == "__main__":
    main()
