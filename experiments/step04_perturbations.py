"""Replay archived Step 4 snapshots and measure Boolean perturbations."""

import argparse
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
import gzip
import json
from math import ceil
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter, process_time

from lrp import Program, batch_mask, forward
from lrp.credit import intervention_forward
from lrp.dag_credit import consensus_credit
from lrp.learning import replace_tables
from lrp.lut import _pattern_masks
from lrp.overparameterization import ReplicaArchitecture, expand_program, population_counts

from .step03_tasks import Task
from .step04_tasks import study_tasks


Entry = tuple[int, int]
Population = tuple[tuple[int, ...], ...]


def flip_entries(program: Program, entries: Sequence[Entry]) -> Program:
    """Flip the specified entries together, including multiple bits within a LUT."""
    tables = {}
    for index, bit in entries:
        if not program.n_inputs <= index < program.n_inputs + len(program.cells):
            raise ValueError("flip index must name a cell signal")
        if not 0 <= bit < 8:
            raise ValueError("flip bit must be between zero and seven")
        table = tables.get(index, program.cells[index - program.n_inputs].table)
        tables[index] = table ^ (1 << bit)
    return replace_tables(program, tables)


def pair_interaction(before: int, left: int, right: int, together: int) -> int:
    """Return the signed residual from adding two independently measured loss changes."""
    return together - left - right + before


def functional_damage(
    before: Sequence[int], after: Sequence[int], batch_size: int
) -> float:
    """Return the fraction of logical prediction bits that changed on the measured rows."""
    changed = sum((old ^ new).bit_count() for old, new in zip(before, after, strict=True))
    return changed / (batch_size * len(before))


def hamming(outputs: Sequence[int], targets: Sequence[int], observed: int) -> int:
    """Count observed mismatches across logical outputs."""
    return sum(
        ((prediction ^ target) & observed).bit_count()
        for prediction, target in zip(outputs, targets, strict=True)
    )


def population_error(
    populations: Sequence[Sequence[int]], trace: Sequence[int], targets: Sequence[int], observed: int
) -> int:
    """Count observed mismatches for every physical output member."""
    return sum(
        ((trace[index] ^ target) & observed).bit_count()
        for group, target in zip(populations, targets, strict=True)
        for index in group
    )


def _depths(program: Program) -> list[int]:
    depths = [0] * program.n_inputs
    for cell in program.cells:
        depths.append(1 + max(depths[index] for index in cell.sources))
    return depths


def _sample_by_group(groups: Mapping[int, Sequence], budget: int, rng: Random) -> list:
    shuffled = {key: rng.sample(values, len(values)) for key, values in sorted(groups.items())}
    selected = []
    while shuffled and len(selected) < budget:
        # Rotate across strata so small budgets preserve coverage where possible.
        for key in tuple(shuffled):
            selected.append(shuffled[key].pop())
            if not shuffled[key]:
                del shuffled[key]
            if len(selected) == budget:
                break
    return selected


def _summary(values: Sequence[float]) -> dict:
    ordered = sorted(values)
    if not ordered:
        return {"count": 0}
    return {
        "count": len(ordered),
        "mean": mean(ordered),
        "median": (ordered[(len(ordered) - 1) // 2] + ordered[len(ordered) // 2]) / 2,
        "p90": ordered[ceil(0.90 * len(ordered)) - 1],
        "p99": ordered[ceil(0.99 * len(ordered)) - 1],
        "maximum": ordered[-1],
    }


def _damage_summary(rows: Sequence[dict]) -> dict:
    damage = [row["damage"] for row in rows]
    return {
        "damage": _summary(damage),
        "zero_fraction": sum(value == 0 for value in damage) / len(damage),
        "conditional_damage": _summary([value for value in damage if value]),
        "signed_loss_change": _summary([row["normalized_loss_delta"] for row in rows]),
    }


def _downstream(program: Program, trainable: tuple[int, ...]) -> dict[int, int]:
    """Track shared descendants inside the trainable body, including an ancestor pair."""
    descendants = {index: 1 << position for position, index in enumerate(trainable)}
    for index in reversed(trainable):
        for source in set(program.cells[index - program.n_inputs].sources):
            if source in descendants:
                descendants[source] |= descendants[index]
    return descendants


def _pairs(
    trainable: tuple[int, ...],
    depths: Sequence[int],
    descendants: Mapping[int, int],
    per_group: int,
    rng: Random,
) -> dict[str, tuple[tuple[Entry, Entry], ...]]:
    """Sample unique entry pairs in each available relation with bounded attempts."""
    strata: dict[str, set] = {
        name: set()
        for name in ("same_lut", "same_depth", "cross_depth", "shared_body_path", "no_shared_body_path")
    }
    if not per_group:
        return {name: () for name in strata}
    for _ in range(50 * per_group):
        source = rng.choice(trainable)
        a, b = sorted(rng.sample(range(8), 2))
        strata["same_lut"].add(((source, a), (source, b)))
        if len(strata["same_lut"]) >= per_group:
            break
    if len(trainable) >= 2:
        for _ in range(250 * per_group):
            left, right = sorted(rng.sample(trainable, 2))
            pair = (left, rng.randrange(8)), (right, rng.randrange(8))
            depth_group = "same_depth" if depths[left] == depths[right] else "cross_depth"
            path_group = "shared_body_path" if descendants[left] & descendants[right] else "no_shared_body_path"
            for group in (depth_group, path_group):
                if len(strata[group]) < per_group:
                    strata[group].add(pair)
            if all(len(strata[key]) >= per_group for key in strata if key != "same_lut"):
                break
    return {name: tuple(sorted(values)) for name, values in strata.items()}


def _vote_baseline(counts: Population, replicas: int) -> dict:
    margins = [abs(2 * count - replicas) / replicas for column in counts for count in column]
    rows = sum(map(len, counts))
    disagreements = sum(count * (replicas - count) for column in counts for count in column)
    pair_opportunities = rows * replicas * (replicas - 1) // 2
    return {
        "vote_margin": _summary(margins),
        "pivotal_margin_fraction": sum(2 * count in (replicas - 1, replicas + 1) for col in counts for count in col) / rows,
        "pairwise_vote_agreement": 1 - disagreements / pair_opportunities if pair_opportunities else None,
    }


def vote_change(
    populations: Sequence[Sequence[int]],
    baseline_trace: Sequence[int],
    trace: Sequence[int],
    baseline_counts: Population,
) -> dict:
    """Compute normalized population score changes from packed member differences."""
    replicas = len(populations[0])
    rows = sum(map(len, baseline_counts))
    signed_total = absolute_total = squared_total = crossings = member_changes = 0
    threshold = (replicas + 1) // 2
    for group, counts in zip(populations, baseline_counts, strict=True):
        deltas = defaultdict(int)
        for index in group:
            new = trace[index]
            changed = baseline_trace[index] ^ new
            member_changes += changed.bit_count()
            while changed:
                bit = changed & -changed
                deltas[bit.bit_length() - 1] += 1 if new & bit else -1
                changed ^= bit
        for row, delta in deltas.items():
            signed_total += delta
            absolute_total += abs(delta)
            squared_total += delta * delta
            crossings += (counts[row] >= threshold) != (counts[row] + delta >= threshold)
    signed_mean = signed_total / (replicas * rows)
    return {
        "mean_vote_change": signed_mean,
        "mean_absolute_vote_change": absolute_total / (replicas * rows),
        "vote_change_variance": max(0.0, squared_total / (replicas * replicas * rows) - signed_mean * signed_mean),
        "flat_boundary_crossings": crossings,
        "flat_boundary_fraction": crossings / rows,
        "member_bits_changed": member_changes,
        "opposing_member_change_fraction": 1 - absolute_total / member_changes if member_changes else None,
    }


def _utilization(
    arch: ReplicaArchitecture,
    task: Task,
    program: Program,
    trace: tuple[int, ...],
    depths: Sequence[int],
    cells_per_depth: Mapping[int, Sequence[int]],
    influence_budget: int,
    rng: Random,
    intervention: Callable[[int], bool],
    direct_supervision: tuple[Sequence[int], Sequence[int]] | None,
    include_visits: bool,
) -> dict:
    if direct_supervision is None:
        direct_supervision = arch.supervision(trace, task.targets, task.size, task.observed)
    supervision_targets, observed = direct_supervision
    credit = consensus_credit(program, trace, supervision_targets, task.size, observed)
    full_mask = batch_mask(task.size)
    measured = _sample_by_group(cells_per_depth, influence_budget, rng)
    influence = {index: intervention(index) for index in measured}
    body = [trace[index] for index in arch.trainable]
    summary = {}
    for depth, cells in sorted(cells_per_depth.items()):
        visited = nonzero = positive_rows = negative_rows = informative = 0
        visit_histogram: Counter[int] = Counter()
        for index in cells:
            cell = program.cells[index - program.n_inputs]
            a, b, c = (trace[source] for source in cell.sources)
            zero, one = credit[index]
            positive_rows += one.bit_count()
            negative_rows += zero.bit_count()
            informative += bool(zero | one)
            for pattern in _pattern_masks(a, b, c, full_mask):
                matched = pattern & task.observed
                visited += bool(matched)
                if include_visits:
                    visit_histogram[matched.bit_count()] += 1
                nonzero += (pattern & one).bit_count() != (pattern & zero).bit_count()
        measured_cells = sum(index in influence for index in cells)
        summary[depth] = {
            "cells": len(cells),
            "informative_cells": informative,
            "positive_example_cell_pairs": positive_rows,
            "negative_example_cell_pairs": negative_rows,
            "visited_entries": visited,
            "entries_with_signed_evidence": nonzero,
            "sampled_influence_cells": measured_cells,
            "influential_sampled_cells": sum(influence.get(index, False) for index in cells),
        }
        if include_visits:
            summary[depth]["observed_entry_visits_histogram"] = dict(sorted(visit_histogram.items()))
    unique = len(set(body))
    return {
        "available_cells": len(program.cells),
        "trainable_cells": len(body),
        "structurally_active_trainable": len(arch.active_trainable),
        "fixed_aggregation_cells": arch.fixed_count,
        "aggregation_depth": arch.aggregation_depth,
        "unique_signal_columns": unique,
        "duplicate_signal_fraction": 1 - unique / len(body),
        "constant_signal_fraction": sum(signal in (0, full_mask) for signal in body) / len(body),
        "sampled_influence_cells": len(measured),
        "influential_sampled_cells": sum(influence.values()),
        "sampled_influence_fraction": mean(influence.values()) if influence else None,
        "by_depth": summary,
    }


def _restore(arch: ReplicaArchitecture, tables: Sequence[int]) -> Program:
    if len(tables) != len(arch.template.cells):
        raise ValueError("snapshot table count does not match reconstructed architecture")
    trainable = set(arch.trainable)
    replacements = {}
    for index, (cell, table) in enumerate(zip(arch.template.cells, tables, strict=True), arch.template.n_inputs):
        if table == cell.table:
            continue
        if index not in trainable:
            raise ValueError("snapshot changed a fixed infrastructure table")
        replacements[index] = table
    return replace_tables(arch.template, replacements)


def analyze_snapshot(
    arch: ReplicaArchitecture, task: Task, snapshot: dict, *,
    seed: int, flip_budget: int, pair_budget: int, influence_budget: int, global_entry_limit: int,
    direct_supervision: tuple[Sequence[int], Sequence[int]] | None = None,
    include_visits: bool = False,
) -> dict:
    """Measure a frozen configuration using the supplied or default direct supervision."""
    started_cpu, started_wall = process_time(), perf_counter()
    rng = Random(seed)
    program = _restore(arch, snapshot["tables"])
    trace = forward(program, task.inputs, task.size)
    baseline = arch.predict(trace, task.size)
    baseline_counts = population_counts(arch, trace, task.size)
    logical_loss = hamming(baseline, task.targets, task.observed)
    population_loss = population_error(arch.populations, trace, task.targets, task.observed)
    observed_bits = len(baseline) * task.observed.bit_count()
    population_observed_bits = arch.replicas * observed_bits
    if not observed_bits:
        raise ValueError("landscape diagnostics require at least one observed label")
    depths = _depths(program)
    cells_per_depth = defaultdict(list)
    for index in arch.trainable:
        cells_per_depth[depths[index]].append(index)
    entries = {depth: [(i, bit) for i in cells for bit in range(8)] for depth, cells in cells_per_depth.items()}
    sample = _sample_by_group(entries, flip_budget, rng)
    cache: dict[Entry, dict] = {}
    evaluations = 1

    def single_flip(entry: Entry) -> dict:
        nonlocal evaluations
        if entry not in cache:
            variant = forward(flip_entries(program, [entry]), task.inputs, task.size)
            decoded = arch.predict(variant, task.size)
            delta = hamming(decoded, task.targets, task.observed) - logical_loss
            population_delta = population_error(arch.populations, variant, task.targets, task.observed) - population_loss
            cache[entry] = {
                "entry": entry,
                "depth": depths[entry[0]],
                "damage": functional_damage(baseline, decoded, task.size),
                "loss_delta": delta,
                "normalized_loss_delta": delta / observed_bits,
                "population_loss_delta": population_delta,
                "normalized_population_loss_delta": population_delta / population_observed_bits,
                **vote_change(arch.populations, trace, variant, baseline_counts),
            }
            evaluations += 1
        return cache[entry]

    def cell_influential(index: int) -> bool:
        nonlocal evaluations
        changed = trace[index] ^ batch_mask(task.size)
        variant = intervention_forward(program, task.inputs, task.size, {index: changed})
        evaluations += 1
        return baseline != arch.predict(variant, task.size)

    flips = [single_flip(entry) for entry in sample]
    single = _damage_summary(flips)
    by_depth = {
        depth: _damage_summary([row for row in flips if row["depth"] == depth])
        for depth in sorted({row["depth"] for row in flips})
    }
    pair_groups = _pairs(arch.trainable, depths, _downstream(program, arch.trainable), pair_budget, rng)
    pair_cache = {}
    pair_results = {}
    for group, pairs in pair_groups.items():
        if not pairs:
            continue
        rows = []
        for left, right in pairs:
            pair = left, right
            left_score = single_flip(left)
            right_score = single_flip(right)
            if pair not in pair_cache:
                variant = forward(flip_entries(program, pair), task.inputs, task.size)
                decoded = arch.predict(variant, task.size)
                pair_cache[pair] = (
                    hamming(decoded, task.targets, task.observed) - logical_loss,
                    population_error(arch.populations, variant, task.targets, task.observed) - population_loss,
                )
                evaluations += 1
            both_delta, both_population_delta = pair_cache[pair]
            interaction = pair_interaction(0, left_score["loss_delta"], right_score["loss_delta"], both_delta)
            population_interaction = pair_interaction(
                0, left_score["population_loss_delta"], right_score["population_loss_delta"], both_population_delta
            )
            rows.append({
                "entries": pair, "interaction": interaction,
                "normalized_interaction": interaction / observed_bits,
                "normalized_population_interaction": population_interaction / population_observed_bits,
            })
        pair_results[group] = {
            "pairs": rows,
            "mean_signed_interaction": mean(row["normalized_interaction"] for row in rows),
            "mean_absolute_interaction": mean(abs(row["normalized_interaction"]) for row in rows),
            "positive_fraction": mean(row["interaction"] > 0 for row in rows),
            "negative_fraction": mean(row["interaction"] < 0 for row in rows),
        }

    global_update = None
    proposed_tables = snapshot.get("proposed_tables")
    if proposed_tables is not None:
        proposal = _restore(arch, proposed_tables)
        changes = [
            (index, bit)
            for index in arch.trainable
            for bit in range(8)
            if (program.cells[index - program.n_inputs].table ^ proposal.cells[index - program.n_inputs].table) & (1 << bit)
        ]
        candidate_trace = forward(proposal, task.inputs, task.size)
        candidate = arch.predict(candidate_trace, task.size)
        evaluations += 1
        delta = hamming(candidate, task.targets, task.observed) - logical_loss
        population_delta = population_error(arch.populations, candidate_trace, task.targets, task.observed) - population_loss
        isolated_delta = (
            sum(single_flip(entry)["loss_delta"] for entry in changes)
            if len(changes) <= global_entry_limit else None
        )
        isolated_population_delta = (
            sum(single_flip(entry)["population_loss_delta"] for entry in changes)
            if isolated_delta is not None else None
        )
        corrected = damaged = 0
        for old, new, target in zip(baseline, candidate, task.targets, strict=True):
            changed_on_training = (old ^ new) & task.observed
            corrected += (changed_on_training & (old ^ target)).bit_count()
            damaged += (changed_on_training & (new ^ target)).bit_count()
        global_update = {
            "changed_entries": len(changes),
            "changed_cells": len({index for index, _ in changes}),
            "loss_delta": delta,
            "population_loss_delta": population_delta,
            "changed_corrected_training_bits": corrected,
            "changed_damaged_training_bits": damaged,
            "functional_damage": functional_damage(baseline, candidate, task.size),
            "normalized_interaction": (delta - isolated_delta) / observed_bits if isolated_delta is not None else None,
            "normalized_population_interaction": (
                (population_delta - isolated_population_delta) / population_observed_bits
                if isolated_population_delta is not None else None
            ),
            "accepted_by_training_objective": snapshot.get("accepted"),
            "raw_candidate_training_objective": snapshot.get("raw_candidate_objective"),
            "interaction_skipped": isolated_delta is None,
            **vote_change(arch.populations, trace, candidate_trace, baseline_counts),
        }

    utilization = _utilization(
        arch, task, program, trace, depths, cells_per_depth, influence_budget, rng,
        cell_influential, direct_supervision, include_visits,
    )
    return {
        "step": snapshot["step"],
        "logical_loss": logical_loss,
        "normalized_logical_loss": logical_loss / observed_bits,
        "population_loss": population_loss,
        "normalized_population_loss": population_loss / population_observed_bits,
        "observed_prediction_bits": observed_bits,
        "measured_prediction_bits": len(baseline) * task.size,
        "flip_sampling": "exhaustive" if len(flips) == 8 * len(arch.trainable) else "depth-balanced",
        "flips": flips,
        "single_flip_summary": single,
        "damage_by_depth": by_depth,
        "pair_interactions": pair_results,
        "global_update": global_update,
        "population": _vote_baseline(baseline_counts, arch.replicas),
        "utilization": utilization,
        "diagnostic_forward_evaluations": evaluations,
        "diagnostic_cpu_seconds": process_time() - started_cpu,
        "diagnostic_wall_seconds": perf_counter() - started_wall,
    }


def run(args: argparse.Namespace) -> dict:
    """Select only full consensus trajectories and replay deterministic archived states."""
    opener = gzip.open if args.input.suffix == ".gz" else open
    with opener(args.input, "rt", encoding="utf-8") as handle:
        archive = json.load(handle)
    benchmark = study_tasks()
    selected = Counter()
    rows = []
    for row in archive["runs"]:
        if row["method"] != "consensus" or row["schedule"] != "full":
            continue
        replicas = row["replicas"] if "replicas" in row else row["k"]
        key = (row["task"], row["family"], replicas, row["aggregation"])
        if selected[key] >= args.seeds_per_condition:
            continue
        if ((args.task and row["task"] not in args.task)
            or (args.factor and replicas not in args.factor)
            or (args.aggregation and row["aggregation"] not in args.aggregation)
            or (args.family and row["family"] not in args.family)):
            continue
        selected[key] += 1
        task = benchmark[row["task"]]
        arch = expand_program(task.topology, replicas, row["family"], row["aggregation"], routing_seed=row["routing_seed"])
        cache = {}
        for checkpoint in args.checkpoints:
            snapshot = row["snapshots"].get(checkpoint)
            carried = False
            if snapshot is None and checkpoint.isdigit():
                terminal = row["stop_reason"] in ("exact_objective", "nonzero_fixed_point", "nonzero_cycle")
                final = row["snapshots"].get("final")
                if terminal and final is not None and final["step"] <= int(checkpoint):
                    snapshot, carried = final, True
            if snapshot is None:
                continue
            # A carried terminal checkpoint can be the same state without a proposal.
            fingerprint = (tuple(snapshot["tables"]), tuple(snapshot.get("proposed_tables") or ()))
            reused = fingerprint in cache
            if not reused:
                cache[fingerprint] = analyze_snapshot(
                    arch, task, snapshot, seed=args.seed, flip_budget=args.flip_budget,
                    pair_budget=args.pairs_per_group, influence_budget=args.influence_budget,
                    global_entry_limit=args.global_entry_limit,
                )
            rows.append({
                "task": row["task"], "family": row["family"], "replicas": replicas,
                "aggregation": row["aggregation"], "routing_seed": row["routing_seed"],
                "training_seed": row["seed"], "checkpoint": checkpoint, **cache[fingerprint],
                "step": snapshot["step"], "reused_measurement": reused, "carried_terminal": carried,
            })
    if not rows:
        raise ValueError("no matching consensus full snapshots in the training archive")
    protocol = {key: value for key, value in vars(args).items() if key not in ("input", "output")}
    return {"source_archive": args.input.name, "protocol": protocol, "measurements": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Step 4 training archive")
    parser.add_argument("--output", required=True, type=Path, help="JSON path, optionally compressed with .gz")
    parser.add_argument("--task", action="append", default=[])
    parser.add_argument("--factor", action="append", type=int, default=[])
    parser.add_argument("--aggregation", action="append", choices=("tree", "flat", "population"), default=[])
    parser.add_argument("--family", action="append", choices=("independent", "interconnected"), default=[])
    parser.add_argument("--checkpoints", nargs="+", default=["0", "1", "5", "final"])
    parser.add_argument("--seed", type=int, default=40511)
    parser.add_argument("--seeds-per-condition", type=int, default=1)
    parser.add_argument("--flip-budget", type=int, default=64)
    parser.add_argument("--pairs-per-group", type=int, default=3)
    parser.add_argument("--influence-budget", type=int, default=24)
    parser.add_argument("--global-entry-limit", type=int, default=48)
    args = parser.parse_args()
    if (
        args.flip_budget <= 0 or args.seeds_per_condition <= 0
        or min(args.pairs_per_group, args.influence_budget, args.global_entry_limit) < 0
    ):
        parser.error("flip budget and seeds per condition must be positive; other budgets may be zero")
    result = run(args)
    opener = gzip.open if args.output.suffix == ".gz" else open
    with opener(args.output, "wt", encoding="utf-8") as handle:
        json.dump(result, handle, separators=(",", ":"), allow_nan=False)
    print(f"{len(result['measurements'])} snapshot measurements written to {args.output}")


if __name__ == "__main__":
    main()
