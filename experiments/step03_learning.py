"""Compare fixed-routing DAG learners under paired starts and separate budgets."""

import argparse
from dataclasses import asdict, dataclass, field
import gzip
import json
from math import isfinite
from pathlib import Path
import platform
from random import Random
from time import perf_counter, process_time

from lrp import Program, batch_mask, fit_lut, fit_lut_target, forward
from lrp.credit import intervention_forward
from lrp.dag_credit import CreditWork, consensus_credit, fit_signed_lut, signed_credit
from lrp.dag_oracle import exact_credit
from lrp.learning import replace_tables
from lrp.lut import _pattern_masks

from .step02_tasks import layers
from .step03_tasks import Task, tasks

STRUCTURED = ("signed", "consensus")
RANDOM = ("random_entry", "random_lut", "restart")
METHODS = STRUCTURED + ("exact", "greedy") + RANDOM
CHECKPOINTS = (1, 10, 100, 1000)
BASE_SEED = 20262000
SEARCH_OFFSET = 271828


@dataclass
class Work:
    """Count evaluations, proposals, and work within their own representations."""

    credit: CreditWork = field(default_factory=CreditWork)
    forward_luts: int = 0
    popcounts: int = 0
    candidate_evaluations: int = 0
    parameter_proposals: int = 0
    readout_fits: int = 0

    def counts(self) -> dict[str, int]:
        return {
            "packed_lut_evaluations": self.forward_luts + self.credit.packed_lut_evaluations,
            "backward_or_oracle_packed_luts": self.credit.packed_lut_evaluations,
            "packed_boolean_operations": self.credit.packed_boolean_operations,
            "integer_credit_operations": self.credit.integer_credit_operations,
            "popcounts": self.popcounts + self.credit.popcounts,
            "consensus_cancelled_requests": self.credit.cancelled_requests,
            "candidate_evaluations": self.candidate_evaluations,
            "parameter_proposals": self.parameter_proposals,
            "readout_fits": self.readout_fits,
        }


@dataclass
class Proposal:
    """A candidate built from the frozen trace and its raw score."""

    program: Program
    trace: tuple[int, ...]
    loss: int
    changed_cells: int
    changed_entries: int
    positive: int = 0
    negative: int = 0
    max_abs_credit: int = 0
    nonzero_entries: int = 0
    fitted_entries: int = 0


def loss_of(task: Task, program: Program, trace: tuple[int, ...], selected: int) -> int:
    """Score a training or held-out observation mask on a complete trace."""
    return sum(
        ((trace[output] ^ target) & selected).bit_count()
        for output, target in zip(program.outputs, task.targets, strict=True)
    )


def evaluate(task: Task, program: Program, work: Work) -> tuple[tuple[int, ...], int]:
    """Score a program and retain the trace that produced the score."""
    output_count = len(program.outputs)
    work.forward_luts += len(program.cells)
    work.popcounts += output_count
    trace = forward(program, task.inputs, task.size)
    return trace, loss_of(task, program, trace, task.observed)


def refit_readout(
    task: Task, program: Program, trace: tuple[int, ...], loss: int, work: Work
) -> tuple[Program, tuple[int, ...], int]:
    """Apply the Step 2 common analytical readout schedule where configured."""
    if task.mode != "refit":
        return program, trace, loss
    (output,) = program.outputs
    cell = program.cells[output - program.n_inputs]
    table, output_loss = fit_lut_target(
        *(trace[index] for index in cell.sources), task.targets[0], cell.table,
        task.size, task.observed,
    )
    work.readout_fits += 1
    work.popcounts += 16
    if table == cell.table:
        return program, trace, output_loss
    candidate = replace_tables(program, {output: table})
    work.forward_luts += len(program.cells)
    return candidate, forward(candidate, task.inputs, task.size), output_loss


def score_proposal(
    task: Task, program: Program, trace: tuple[int, ...], loss: int,
    tables: dict[int, int], work: Work,
) -> Proposal:
    """Evaluate a proposed table replacement and retain identity proposals."""
    work.parameter_proposals += 1
    changed = {
        index: table for index, table in tables.items()
        if table != program.cells[index - program.n_inputs].table
    }
    work.popcounts += len(changed)
    flips = sum(
        (program.cells[index - program.n_inputs].table ^ table).bit_count()
        for index, table in changed.items()
    )
    if not changed:
        return Proposal(program, trace, loss, 0, 0)
    candidate = replace_tables(program, changed)
    work.candidate_evaluations += 1
    candidate_trace, candidate_loss = evaluate(task, candidate, work)
    return Proposal(candidate, candidate_trace, candidate_loss, len(changed), flips)


def fit_proposal(
    task: Task, program: Program, trace: tuple[int, ...], loss: int,
    method: str, cut: tuple[int, ...], credit, work: Work,
) -> Proposal:
    """Fit each table against the same frozen activations and a supplied credit pass."""
    full_mask = batch_mask(task.size)
    tables = {}
    positive = negative = max_abs = nonzero = 0
    for index in cut:
        cell = program.cells[index - program.n_inputs]
        a, b, c = (trace[source] for source in cell.sources)
        evidence = credit[index]
        if method == "consensus":
            zero, one = evidence
            table, _ = fit_lut(a, b, c, zero, one, cell.table, full_mask)
            work.popcounts += 34
            patterns = _pattern_masks(a, b, c, full_mask)
            nonzero += sum((matches & zero).bit_count() != (matches & one).bit_count() for matches in patterns)
            negative += zero.bit_count()
            positive += one.bit_count()
            max_abs = max(max_abs, int(bool(zero | one)))
        else:
            table, aggregate = fit_signed_lut(a, b, c, evidence, cell.table, task.size, work=work.credit)
            for value in evidence:
                positive += value > 0
                negative += value < 0
                max_abs = max(max_abs, abs(value))
            nonzero += sum(value != 0 for value in aggregate)
        tables[index] = table
    result = score_proposal(task, program, trace, loss, tables, work)
    result.positive = positive
    result.negative = negative
    result.max_abs_credit = max_abs
    result.nonzero_entries = nonzero
    result.fitted_entries = 8 * len(cut)
    return result


def propose(
    task: Task, program: Program, trace: tuple[int, ...], loss: int,
    method: str, cut: tuple[int, ...], rng: Random, work: Work,
) -> Proposal:
    """Build one structured step or one search step with frozen sequential context."""
    if method in RANDOM:
        if method == "restart":
            tables = {index: rng.randrange(256) for index in cut}
        else:
            index = rng.choice(cut)
            table = program.cells[index - program.n_inputs].table
            replacement = table ^ (1 << rng.randrange(8)) if method == "random_entry" else rng.randrange(256)
            tables = {index: replacement}
        return score_proposal(task, program, trace, loss, tables, work)
    if method == "signed":
        credit = signed_credit(program, trace, task.targets, task.size, task.observed, work=work.credit)
    elif method == "consensus":
        credit = consensus_credit(program, trace, task.targets, task.size, task.observed, work=work.credit)
    else:
        credit = exact_credit(
            program, task.inputs, task.targets, task.size, task.observed, cells=cut, work=work.credit
        )
    if method == "greedy":
        candidates = (
            fit_proposal(task, program, trace, loss, method, (index,), credit, work)
            for index in cut
        )
        return min(candidates, key=lambda update: (update.loss, update.changed_entries))
    return fit_proposal(task, program, trace, loss, method, cut, credit, work)


def shared_use(task: Task, program: Program) -> list[dict]:
    """Measure the elected shared hidden signals' per-output counterfactual effects."""
    full_mask = batch_mask(task.size)
    observed = task.held_out or task.observed
    results = []
    for index in task.metadata.get("shared_hidden_across_outputs", []):
        zero = intervention_forward(program, task.inputs, task.size, {index: 0})
        one = intervention_forward(program, task.inputs, task.size, {index: full_mask})
        effects = [((zero[output] ^ one[output]) & observed).bit_count() for output in program.outputs]
        results.append({
            "signal": index,
            "examples_affected_by_output": effects,
            "outputs_affected": sum(effect > 0 for effect in effects),
        })
    return results


def fingerprint(program: Program) -> tuple[int, ...]:
    """Return the tables of a fixed-routing program in cell order."""
    return tuple(cell.table for cell in program.cells)


def train(
    task: Task,
    method: str,
    schedule: str,
    seed: int,
    *,
    max_updates: int,
    cpu_budget: float,
    cpu_guard: float,
) -> dict:
    """Train once and summarize update-limited and CPU-limited checkpoints."""
    started_cpu, started_wall = process_time(), perf_counter()
    work = Work()
    rng = Random(seed + SEARCH_OFFSET)
    program = task.initialize(seed)
    trainable = task.trainable()
    cuts = layers(program, trainable) if schedule == "layer" else (trainable,)
    trace, initial_raw_loss = evaluate(task, program, work)
    program, trace, loss = refit_readout(task, program, trace, initial_raw_loss, work)
    initial_loss = loss
    initial_cpu = process_time() - started_cpu
    target_threshold = task.observed.bit_count() * len(program.outputs) // 16
    best = program
    best_loss = loss
    cpu_best, cpu_loss = best, best_loss
    step_best, step_loss = best, best_loss
    first_zero = 0 if not loss else None
    first_threshold = 0 if loss <= target_threshold else None
    threshold_cpu = initial_cpu if first_threshold == 0 else None
    records = []
    visited = {(0, fingerprint(program))}
    configs = {fingerprint(program)}
    plateau = 0
    metrics = dict(
        accepted=0, rejected=0, neutral=0, no_op=0, repeated_configurations=0,
        repeated_rejection_prevented=0, cycles=0, max_plateau_updates=0,
        changed_cells=0, changed_entries=0, max_changed_cells=0,
        worsening_proposals=0, worsening_loss_sum=0, multicell_proposals=0,
        worsening_multicell=0, worsening_multicell_loss_sum=0,
        positive=0, negative=0, max_abs_credit=0, nonzero_entries=0, fitted_entries=0,
    )
    elapsed = initial_cpu
    reason = "budgets"
    while best_loss:
        step = len(records)
        if step >= max_updates and elapsed >= cpu_budget:
            break
        if elapsed >= cpu_guard:
            reason = "cpu_guard"
            break
        cut = cuts[step % len(cuts)]
        previous_loss = loss
        update = propose(task, program, trace, loss, method, cut, rng, work)
        candidate, candidate_trace, candidate_loss = refit_readout(
            task, update.program, update.trace, update.loss, work
        )
        accepted = candidate_loss <= loss
        metrics["accepted" if accepted else "rejected"] += 1
        metrics["neutral"] += candidate_loss == loss
        metrics["no_op"] += fingerprint(candidate) == fingerprint(program)
        change = max(0, update.loss - loss)
        metrics["worsening_proposals"] += change > 0
        metrics["worsening_loss_sum"] += change
        if update.changed_cells > 1:
            metrics["multicell_proposals"] += 1
            metrics["worsening_multicell"] += change > 0
            metrics["worsening_multicell_loss_sum"] += change
        for metric in ("changed_cells", "changed_entries", "positive", "negative", "nonzero_entries", "fitted_entries"):
            metrics[metric] += getattr(update, metric)
        metrics["max_changed_cells"] = max(metrics["max_changed_cells"], update.changed_cells)
        metrics["max_abs_credit"] = max(metrics["max_abs_credit"], update.max_abs_credit)

        if accepted:
            program, trace, loss = candidate, candidate_trace, candidate_loss
        improved = loss < best_loss
        if improved:
            best, best_loss = program, loss
        plateau = 0 if improved else plateau + 1
        metrics["max_plateau_updates"] = max(metrics["max_plateau_updates"], plateau)
        elapsed = process_time() - started_cpu
        if best_loss == 0:
            first_zero = step + 1
        if first_threshold is None and best_loss <= target_threshold:
            first_threshold = step + 1
            threshold_cpu = elapsed
        if step < max_updates:
            step_best, step_loss = best, best_loss
        if elapsed <= cpu_budget:
            cpu_best, cpu_loss = best, best_loss
        records.append((previous_loss, update.loss, candidate_loss, best_loss, accepted, elapsed))

        if method not in RANDOM:
            tables = fingerprint(program)
            metrics["repeated_configurations"] += tables in configs
            configs.add(tables)
            state = ((step + 1) % len(cuts), tables)
            if state in visited:
                reason = "fixed_point_or_cycle"
                metrics["cycles"] += 1
                metrics["repeated_rejection_prevented"] += not accepted
                break
            visited.add(state)
    if best_loss == 0:
        reason = "exact"
    runtime = process_time() - started_cpu
    wall = perf_counter() - started_wall

    def heldout(candidate: Program) -> int | None:
        if not task.held_out:
            return None
        return loss_of(task, candidate, forward(candidate, task.inputs, task.size), task.held_out)

    checkpoints = sorted({point for point in CHECKPOINTS if point <= max_updates} | {max_updates})
    completed = reason in ("exact", "fixed_point_or_cycle")
    curve = {
        point: records[min(point, len(records)) - 1][3] if records else initial_loss
        for point in checkpoints
        if completed or len(records) >= point
    }
    return {
        "task": task.name, "tier": task.tier, "method": method, "schedule": schedule,
        "seed": seed, "initial_raw_loss": initial_raw_loss, "initial_loss": initial_loss,
        "initial_cpu_seconds": initial_cpu, "updates": len(records), "stop_reason": reason,
        "best_updates": step_loss, "best_cpu": cpu_loss,
        "cpu_endpoint_complete": initial_cpu <= cpu_budget and (elapsed >= cpu_budget or completed),
        "update_endpoint_complete": len(records) >= max_updates or completed,
        "heldout_updates": heldout(step_best), "heldout_cpu": heldout(cpu_best),
        "tables_updates": fingerprint(step_best), "tables_cpu": fingerprint(cpu_best),
        "shared_use_updates": shared_use(task, step_best) if task.tier == "B" else [],
        "threshold": target_threshold, "updates_to_threshold": first_threshold,
        "cpu_seconds_to_threshold": threshold_cpu, "updates_to_zero": first_zero,
        "cpu_seconds": runtime, "wall_seconds": wall, "work": work.counts(),
        "metrics": metrics, "curve": curve, "records": records,
    }


def conditions(task: Task) -> tuple[tuple[str, str], ...]:
    """Use both schedules and restrict exact interventions to bounded graphs."""
    comparisons = [(method, schedule) for method in STRUCTURED for schedule in ("layer", "full")]
    if len(task.trainable()) <= 6 and task.size * len(task.trainable()) <= 3100:
        comparisons.extend((("exact", "layer"), ("exact", "full"), ("greedy", "full")))
    comparisons.extend((method, "full") for method in RANDOM)
    return tuple(comparisons)


def run(
    chosen: tuple[Task, ...], trials: int, max_updates: int, cpu_budget: float, cpu_guard: float
) -> dict:
    """Run paired learning conditions and capture committed configurations."""
    start_cpu, start_wall = process_time(), perf_counter()
    configurations = []
    rows = []
    for task in chosen:
        plan = conditions(task)
        configurations.append({
            "name": task.name, "tier": task.tier, "mode": task.mode,
            "batch_size": task.size, "observed": task.observed.bit_count(),
            "heldout": task.held_out.bit_count(), "architecture": task.metadata,
            "trainable": task.trainable(), "conditions": plan, "trials": trials,
        })
        for repetition in range(trials):
            seed = BASE_SEED + repetition
            for method, schedule in plan:
                rows.append(train(
                    task, method, schedule, seed, max_updates=max_updates,
                    cpu_budget=cpu_budget, cpu_guard=cpu_guard,
                ))
    return {
        "environment": {"python": platform.python_version(), "platform": platform.platform()},
        "protocol": {
            "seed": BASE_SEED, "search_offset": SEARCH_OFFSET,
            "max_updates": max_updates, "cpu_budget": cpu_budget, "cpu_guard": cpu_guard,
            "policy": "accept nonincreasing observed Hamming loss including neutral",
            "record_fields": ["before", "raw_candidate", "candidate", "best", "accepted", "cpu_seconds"],
        },
        "tasks": configurations, "runs": rows,
        "cpu_seconds": process_time() - start_cpu, "wall_seconds": perf_counter() - start_wall,
    }


def main() -> None:
    """Write a reproducible learning run as JSON, optionally gzip compressed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", action="append", default=[], help="select a named benchmark")
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--max-updates", type=int, default=100)
    parser.add_argument("--cpu-budget", type=float, default=0.01)
    parser.add_argument("--cpu-guard", type=float, default=0.3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (min(args.trials, args.max_updates, args.cpu_budget) <= 0
            or not isfinite(args.cpu_budget) or not isfinite(args.cpu_guard)
            or args.cpu_guard < args.cpu_budget):
        parser.error("require positive budgets and a CPU guard at least as large as the CPU budget")
    all_tasks = {task.name: task for task in tasks()}
    unknown = set(args.task) - all_tasks.keys()
    if unknown:
        parser.error(f"unknown tasks: {', '.join(sorted(unknown))}")
    chosen = tuple(all_tasks[name] for name in args.task) if args.task else tuple(all_tasks.values())
    result = run(chosen, args.trials, args.max_updates, args.cpu_budget, args.cpu_guard)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if args.output.suffix == ".gz" else open
    with opener(args.output, "wt", encoding="utf-8") as handle:
        json.dump(result, handle, separators=(",", ":"), allow_nan=False)
    print(f"{len(result['runs'])} runs in {result['wall_seconds']:.2f} s written to {args.output}")


if __name__ == "__main__":
    main()
