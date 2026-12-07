"""Cross-score frozen proposals and replay Step 5 perturbations."""

import argparse
from collections import Counter
from collections.abc import Iterator, Sequence
import gzip
import json
from pathlib import Path
from time import perf_counter, process_time

from lrp import Program, forward
from lrp.dag_credit import consensus_credit
from lrp.learning import replace_tables
from lrp.margin import MarginScore, margin_supervision, margin_thresholds, score_margin
from lrp.optimization import entry_evidence, initialize_state, propose_update
from lrp.overparameterization import ReplicaArchitecture, expand_program

from .step03_tasks import Task
from .step04_perturbations import _restore, analyze_snapshot, functional_damage
from .step05_tasks import study_tasks


def objective_menu(k: int) -> tuple[tuple[str, int | None], ...]:
    """Name all distinct hard and graded objectives at this width."""
    if k == 1:
        return (("hard", None),)
    return (
        ("hard", None),
        *(
            ("population" if m == k else "minimal" if m == (k + 1) // 2 else "robust", m)
            for m in margin_thresholds(k)
        ),
    )


def flat_replay(task: Task, source: ReplicaArchitecture, tables: Sequence[int]) -> tuple[ReplicaArchitecture, Program]:
    """Load body tables under a flat decoder, validating the archived routes first."""
    archived = _restore(source, tables)
    flat = expand_program(task.topology, source.replicas, source.family, "flat", routing_seed=source.routing_seed)
    if source.role_signals != flat.role_signals:
        raise ValueError("the flat replay changed signal assignments")
    replacements = {}
    for index in flat.trainable:
        offset = index - archived.n_inputs
        if archived.cells[offset].sources != flat.template.cells[offset].sources:
            raise ValueError("the flat replay changed body routing")
        replacements[index] = archived.cells[offset].table
    return flat, replace_tables(flat.template, replacements)


def _objectives(score: MarginScore, menu: Sequence[tuple[str, int | None]]) -> dict[str, int]:
    return {name: score.loss_for(threshold) for name, threshold in menu}


def cross_score_snapshot(task: Task, source: ReplicaArchitecture, snapshot: dict) -> dict:
    """Generate immediate full proposals from one body and cross-score each under every loss."""
    started_cpu, started_wall = process_time(), perf_counter()
    arch, program = flat_replay(task, source, snapshot["tables"])
    trace = forward(program, task.inputs, task.size)
    before = score_margin(arch, trace, task.targets, task.size, task.observed)
    menu = objective_menu(arch.replicas)
    losses_before = _objectives(before, menu)
    state = initialize_state(program, arch.trainable)
    observed_logical_pairs = task.observed.bit_count() * len(task.targets)
    if not observed_logical_pairs or not arch.trainable:
        raise ValueError("cross-scoring requires labeled outputs and trainable tables")
    observed_vote_pairs = observed_logical_pairs * arch.replicas
    results = {}
    for name, margin in menu:
        desired, observed = margin_supervision(
            arch, trace, task.targets, task.size, task.observed, margin=margin, counts=before.counts
        )
        credit = consensus_credit(program, trace, desired, task.size, observed)
        evidence = entry_evidence(program, trace, credit, arch.trainable, task.size)
        candidate = propose_update(state, arch.trainable, evidence, 1).program
        after_trace = forward(candidate, task.inputs, task.size)
        after = score_margin(arch, after_trace, task.targets, task.size, task.observed)
        changes = tuple(
            (old.table ^ new.table).bit_count()
            for old, new in zip(program.cells, candidate.cells, strict=True)
        )
        losses_after = _objectives(after, menu)
        deltas = {loss: result - losses_before[loss] for loss, result in losses_after.items()}
        results[name] = {
            "direct_vote_pairs_with_credit": sum(mask.bit_count() for mask in observed),
            "direct_vote_credit_fraction": sum(mask.bit_count() for mask in observed) / observed_vote_pairs,
            "informative_entry_fraction": sum(g != 0 for group in evidence for g in group) / (8 * len(evidence)),
            "changed_entries": sum(changes),
            "changed_cells": sum(change != 0 for change in changes),
            "functional_damage": functional_damage(before.predictions, after.predictions, task.size),
            "candidate_losses": losses_after,
            "loss_deltas": deltas,
            "accepted_if_monotonic": {loss: delta <= 0 for loss, delta in deltas.items()},
            "accepted_if_unconditional": True,
            "candidate_correct_vote_histogram": after.correct_vote_histogram,
        }
    return {
        "step": snapshot["step"],
        "margins": dict(menu),
        "baseline_population_loss": before.population_loss,
        "baseline_losses": losses_before,
        "baseline_correct_vote_histogram": before.correct_vote_histogram,
        "observed_logical_pairs": observed_logical_pairs,
        "direct_vote_pairs": observed_vote_pairs,
        "proposals": results,
        "diagnostic_cpu_seconds": process_time() - started_cpu,
        "diagnostic_wall_seconds": perf_counter() - started_wall,
    }


def landscape_snapshot(task: Task, arch: ReplicaArchitecture, snapshot: dict, margin: int | None, args: argparse.Namespace) -> dict:
    """Measure the same perturbations as Step 4 using the archived optimizer's credit."""
    started_cpu, started_wall = process_time(), perf_counter()
    supervision = None
    score = candidate_score = None
    extra_evaluations = 0
    if arch.aggregation != "tree":
        program = _restore(arch, snapshot["tables"])
        trace = forward(program, task.inputs, task.size)
        score = score_margin(arch, trace, task.targets, task.size, task.observed, margin=margin)
        supervision = margin_supervision(
            arch, trace, task.targets, task.size, task.observed, margin=margin, counts=score.counts
        )
        extra_evaluations += 1
        if snapshot.get("proposed_tables") is not None:
            candidate = _restore(arch, snapshot["proposed_tables"])
            candidate_score = score_margin(
                arch, forward(candidate, task.inputs, task.size), task.targets, task.size, task.observed,
                margin=margin,
            )
            extra_evaluations += 1
    result = analyze_snapshot(
        arch, task, snapshot, seed=args.seed, flip_budget=args.flip_budget,
        pair_budget=args.pairs_per_group, influence_budget=args.influence_budget,
        global_entry_limit=args.global_entry_limit, direct_supervision=supervision, include_visits=True,
    )
    result["optimized_objective_loss"] = result["logical_loss"] if score is None else score.objective_loss
    if score is not None:
        result["correct_vote_histogram"] = score.correct_vote_histogram
    if result["global_update"] is not None:
        update = result["global_update"]
        delta = update["loss_delta"]
        if candidate_score is not None:
            delta = candidate_score.objective_loss - result["optimized_objective_loss"]
        candidate_loss = result["optimized_objective_loss"] + delta
        recorded = snapshot.get("raw_candidate_objective")
        if recorded is not None and candidate_loss != recorded:
            raise ValueError("replayed candidate objective does not match the archive")
        update["optimized_objective_delta"] = delta
        update["changed_entry_fraction"] = update["changed_entries"] / (8 * len(arch.trainable))
    result["diagnostic_forward_evaluations"] += extra_evaluations
    result["diagnostic_cpu_seconds"] = process_time() - started_cpu
    result["diagnostic_wall_seconds"] = perf_counter() - started_wall
    return result


def _snapshots(run: dict, checkpoints: Sequence[str]) -> Iterator[tuple[str, dict]]:
    for point in checkpoints:
        snapshot = run["snapshots"].get(point)
        if snapshot is not None:
            yield point, snapshot


def _selection(archive: dict, args: argparse.Namespace) -> Iterator[tuple[dict, dict]]:
    selected = Counter()
    for run in archive["runs"]:
        if run["method"] != "consensus" or run["schedule"] != "full" or not run["snapshots"]:
            continue
        k = run["replicas"]
        if ((args.task and run["task"] not in args.task)
            or (args.family and run["family"] not in args.family)
            or (args.factor and k not in args.factor)):
            continue
        key = (run["task"], k, run["family"], run["aggregation"])
        if args.command == "cross-score":
            if run["aggregation"] != "tree":
                continue
            metadata = {}
        else:
            if ((args.objective and run["objective"] not in args.objective)
                or (args.policy and run["policy"] not in args.policy)
                or (args.threshold and run["threshold"] not in args.threshold)):
                continue
            metadata = {name: run[name] for name in ("objective", "margin", "policy", "threshold")}
            key += tuple(metadata.values())
        if selected[key] >= args.seeds_per_condition:
            continue
        selected[key] += 1
        yield run, metadata


def run_diagnostics(args: argparse.Namespace) -> dict:
    """Replay selected archived runs and keep measurements outside training budgets."""
    opener = gzip.open if args.input.suffix == ".gz" else open
    with opener(args.input, "rt", encoding="utf-8") as handle:
        archive = json.load(handle)
    tasks = study_tasks()
    rows = []
    for run, metadata in _selection(archive, args):
        task = tasks[run["task"]]
        arch = expand_program(
            task.topology, run["replicas"], run["family"], run["aggregation"], routing_seed=run["routing_seed"]
        )
        cache = {}
        for point, snapshot in _snapshots(run, args.checkpoints):
            key = (tuple(snapshot["tables"]),)
            if args.command == "landscape":
                key += (tuple(snapshot.get("proposed_tables") or ()),)
            reused = key in cache
            if not reused:
                cache[key] = (
                    cross_score_snapshot(task, arch, snapshot) if args.command == "cross-score"
                    else landscape_snapshot(task, arch, snapshot, run["margin"], args)
                )
            rows.append({
                "task": run["task"], "family": run["family"], "replicas": run["replicas"],
                "source_aggregation": run["aggregation"], "routing_seed": run["routing_seed"],
                "training_seed": run["seed"], "checkpoint": point, **metadata, **cache[key],
                "step": snapshot["step"], "reused_measurement": reused,
            })
    if not rows:
        raise ValueError("no snapshots matched the diagnostic selection")
    return {
        "source_archive": args.input.name,
        "diagnostic": args.command,
        "protocol": {key: value for key, value in vars(args).items() if key not in ("input", "output", "command")},
        "measurements": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    cross = commands.add_parser("cross-score", help="Score frozen Step 4 bodies under a common flat decoder")
    landscape = commands.add_parser("landscape", help="Replay archived Step 5 perturbations")
    for command in (cross, landscape):
        command.add_argument("--input", required=True, type=Path)
        command.add_argument("--output", required=True, type=Path)
        command.add_argument("--task", action="append", default=[])
        command.add_argument("--family", action="append", choices=("independent", "interconnected"), default=[])
        command.add_argument("--factor", action="append", type=int, default=[])
        command.add_argument("--checkpoints", nargs="+", default=["0", "1", "5", "final"])
        command.add_argument("--seeds-per-condition", type=int, default=3)
    landscape.add_argument("--objective", action="append", choices=("hard", "minimal", "robust", "population"), default=[])
    landscape.add_argument("--policy", action="append", choices=("monotonic", "unconditional"), default=[])
    landscape.add_argument("--threshold", action="append", type=int, default=[])
    landscape.add_argument("--seed", type=int, default=50513)
    landscape.add_argument("--flip-budget", type=int, default=32)
    landscape.add_argument("--pairs-per-group", type=int, default=3)
    landscape.add_argument("--influence-budget", type=int, default=16)
    landscape.add_argument("--global-entry-limit", type=int, default=64)
    args = parser.parse_args()
    if args.seeds_per_condition <= 0:
        parser.error("seeds per condition must be positive")
    if args.command == "landscape" and (
        args.flip_budget <= 0 or min(args.pairs_per_group, args.influence_budget, args.global_entry_limit) < 0
    ):
        parser.error("flip budget must be positive and other diagnostic budgets nonnegative")
    result = run_diagnostics(args)
    opener = gzip.open if args.output.suffix == ".gz" else open
    with opener(args.output, "wt", encoding="utf-8") as handle:
        json.dump(result, handle, separators=(",", ":"), allow_nan=False)
        handle.write("\n")
    print(f"{len(result['measurements'])} {args.command} measurements written to {args.output}")


if __name__ == "__main__":
    main()
