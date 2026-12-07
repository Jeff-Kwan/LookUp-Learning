"""Compare fixed-routing learning rules and discrete search with shared budgets."""

import argparse
import gzip
import json
import platform
from dataclasses import asdict, dataclass
from pathlib import Path
from random import Random
from time import perf_counter, process_time

from lrp import Program, fit_lut_target, forward
from lrp.credit import inverse_credit, reverse_credit
from lrp.joint import joint_credit, relational_credit
from lrp.learning import fit_updates, parameter_oracle, replace_tables

from .step02_tasks import Task, layers, tasks

STRUCTURED = ("independent", "inverse", "joint", "relational")
METHODS = STRUCTURED + ("greedy", "random_init", "single_bit", "whole_lut")


@dataclass
class Work:
    """Operation counts, including evaluated proposals subsequently rejected."""

    packed_luts: int = 0
    popcounts: int = 0
    inverse_patterns: int = 0
    factor_patterns: int = 0
    joint_scalar_popcounts: int = 0
    joint_assignments: int = 0
    readout_fits: int = 0
    parameter_proposals: int = 0

    def units(self, observed_size: int) -> int:
        """Add packed pattern work, popcounts, and normalized scalar pattern work."""
        rows = max(1, observed_size)
        return (
            8 * self.packed_luts + self.popcounts + self.inverse_patterns
            + (self.factor_patterns + self.joint_scalar_popcounts + rows - 1) // rows
        )


@dataclass
class Proposal:
    """An update and metrics from before common readout refitting or acceptance."""

    program: Program
    loss: int
    supervised: int = 0
    unsupervised: int = 0
    contradictory: int = 0
    local_error: int = 0
    changed_cells: int = 0
    changed_entries: int = 0
    ambiguous: int = 0
    impossible: int = 0


def _trace(task: Task, program: Program, work: Work) -> tuple[int, ...]:
    work.packed_luts += len(program.cells)
    return forward(program, task.inputs, task.size)


def _score(task: Task, program: Program, work: Work) -> int:
    work.popcounts += 1
    return ((_trace(task, program, work)[program.outputs[0]] ^ task.target) & task.observed).bit_count()


def _refit(task: Task, program: Program, work: Work) -> tuple[Program, int]:
    output = program.outputs[0]
    cell = program.cells[output - program.n_inputs]
    signals = _trace(task, program, work)
    table, loss = fit_lut_target(
        *(signals[source] for source in cell.sources),
        task.target, cell.table, task.size, task.observed,
    )
    work.popcounts += 16
    work.readout_fits += 1
    return replace_tables(program, {output: table}), loss


def _targets(
    task: Task, program: Program, method: str, cut: tuple[int, ...], work: Work
) -> tuple[dict[int, tuple[int, int]], int, int]:
    if method in ("independent", "greedy"):
        credits = reverse_credit(program, task.inputs, task.target, task.size, task.observed)
        work.packed_luts += len(program.cells) + 2 * max(0, len(credits) - 1)
        targets = {index: (credits[index].wants_zero, credits[index].wants_one) for index in cut}
        return targets, 0, 0
    if method == "inverse":
        credit = inverse_credit(program, task.inputs, task.target, task.size, task.observed)
        work.packed_luts += len(program.cells)
        work.inverse_patterns += credit.patterns
        targets = {index: credit.targets[index] for index in cut if index in credit.targets}
        return targets, credit.ambiguous, credit.impossible
    solver = joint_credit if method == "joint" else relational_credit
    credit = solver(program, task.inputs, task.target, task.size, cut, task.observed)
    work.packed_luts += credit.packed_lut_evaluations
    work.factor_patterns += credit.relational_patterns
    work.joint_assignments += credit.evaluated_assignments
    work.joint_scalar_popcounts += credit.evaluated_assignments * task.observed.bit_count()
    return dict(zip(cut, zip(credit.wants_zero, credit.wants_one, strict=True), strict=True)), 0, 0


def _fit(
    task: Task, program: Program, signals: tuple[int, ...],
    targets: dict[int, tuple[int, int]], available: int, work: Work,
) -> Proposal:
    result = fit_updates(program, signals, task.size, task.target, targets, task.observed)
    work.popcounts += result.popcounts
    work.packed_luts += result.packed_lut_evaluations
    work.parameter_proposals += 1
    return Proposal(
        result.program, result.loss, result.supervised_pairs, available - result.supervised_pairs,
        result.contradictory_labels, result.minimum_local_error, result.changed_cells,
        result.changed_entries,
    )


def _structured(task: Task, program: Program, method: str, cut: tuple[int, ...], work: Work) -> Proposal:
    targets, ambiguous, impossible = _targets(task, program, method, cut, work)
    signals = _trace(task, program, work)
    result = _fit(task, program, signals, targets, len(cut) * task.observed.bit_count(), work)
    result.ambiguous = ambiguous
    result.impossible = impossible
    return result


def _greedy(task: Task, program: Program, work: Work) -> Proposal:
    trainable = task.trainable()
    targets, _, _ = _targets(task, program, "greedy", trainable, work)
    signals = _trace(task, program, work)
    ordered = (
        _fit(task, program, signals, {index: targets[index]}, task.observed.bit_count(), work)
        for index in trainable
    )
    return min(ordered, key=lambda proposal: (proposal.loss, proposal.changed_entries))


def _mutate(task: Task, program: Program, method: str, rng: Random, work: Work) -> Proposal:
    trainable = task.trainable()
    if method == "random_init":
        new_tables = {index: rng.randrange(256) for index in trainable}
    else:
        index = rng.choice(trainable)
        table = program.cells[index - program.n_inputs].table
        proposed = table ^ (1 << rng.randrange(8)) if method == "single_bit" else rng.randrange(256)
        new_tables = {index: proposed}
    candidate = replace_tables(program, new_tables)
    changed = [
        (new.table ^ old.table).bit_count()
        for new, old in zip(candidate.cells, program.cells, strict=True)
    ]
    work.popcounts += len(changed)
    work.parameter_proposals += 1
    return Proposal(
        candidate, _score(task, candidate, work),
        changed_cells=sum(count > 0 for count in changed), changed_entries=sum(changed),
    )


def _propose(
    task: Task, program: Program, method: str, cut: tuple[int, ...], policy: str,
    rng: Random, work: Work,
) -> Proposal:
    if method == "greedy":
        return _greedy(task, program, work)
    if method not in STRUCTURED:
        return _mutate(task, program, method, rng, work)
    if policy != "sequential":
        return _structured(task, program, method, cut, work)
    proposals = []
    original = program
    for cell in cut:
        result = _structured(task, program, method, (cell,), work)
        proposals.append(result)
        program = result.program
    changed = [
        (new.table ^ old.table).bit_count()
        for new, old in zip(program.cells, original.cells, strict=True)
    ]
    work.popcounts += len(changed)
    return Proposal(
        program,
        proposals[-1].loss,
        sum(p.supervised for p in proposals),
        sum(p.unsupervised for p in proposals),
        sum(p.contradictory for p in proposals),
        sum(p.local_error for p in proposals),
        sum(c > 0 for c in changed),
        sum(changed),
        sum(p.ambiguous for p in proposals),
        sum(p.impossible for p in proposals),
    )


def _held_out(task: Task, program: Program) -> int | None:
    if not task.held_out:
        return None
    signals = forward(program, task.inputs, task.size)
    return ((signals[program.outputs[0]] ^ task.target) & task.held_out).bit_count()


def _train(task: Task, method: str, policy: str, seed: int, sweeps: int, work_budget: int) -> dict:
    start = process_time()
    wall_start = perf_counter()
    rng = Random(seed + 271828)
    current = task.initialize(seed)
    work = Work()
    initial_raw = _score(task, current, work)
    if task.mode == "refit":
        current, current_loss = _refit(task, current, work)
    else:
        current_loss = initial_raw
    cuts = layers(current, task.trainable())
    observed_size = task.observed.bit_count()
    initial = current_loss
    initial_work = work.units(observed_size)
    best = current
    best_loss = current_loss
    step_best, step_loss = best, best_loss
    work_best, work_loss = best, best_loss
    step_final, work_final = initial, initial
    records = []
    metrics = dict(supervised=0, unsupervised=0, contradictory=0, local_error=0,
                   changed_cells=0, changed_entries=0, ambiguous=0, impossible=0,
                   accepted=0, rejected=0, neutral_proposals=0,
                   multicell_proposals=0, worsening_multicell=0, multicell_loss_increase=0)
    reached_zero = 0 if current_loss == 0 else None
    threshold = observed_size // 16
    reached_threshold = 0 if current_loss <= threshold else None
    for step in range(max(sweeps, work_budget) + 1):
        if reached_zero is not None or (step >= sweeps and work.units(observed_size) >= work_budget):
            break
        cut = cuts[step % len(cuts)]
        before = current_loss
        proposal = _propose(task, current, method, cut, policy, rng, work)
        candidate, candidate_loss = proposal.program, proposal.loss
        if task.mode == "refit":
            candidate, candidate_loss = _refit(task, candidate, work)
        accepted = candidate_loss <= current_loss or policy in ("simultaneous", "sequential")
        if accepted:
            current, current_loss = candidate, candidate_loss
        if candidate_loss < best_loss:
            best, best_loss = candidate, candidate_loss
        if best_loss <= threshold and reached_threshold is None:
            reached_threshold = step + 1
        if best_loss == 0:
            reached_zero = step + 1
        fit_metrics = (
            "supervised", "unsupervised", "contradictory", "local_error",
            "changed_cells", "changed_entries", "ambiguous", "impossible",
        )
        for name in fit_metrics:
            metrics[name] += getattr(proposal, name)
        metrics["accepted" if accepted else "rejected"] += 1
        metrics["neutral_proposals"] += candidate_loss == before
        if proposal.changed_cells > 1:
            metrics["multicell_proposals"] += 1
            increase = max(0, proposal.loss - before)
            metrics["worsening_multicell"] += increase > 0
            metrics["multicell_loss_increase"] += increase
        units = work.units(observed_size)
        if step < sweeps:
            step_best, step_loss, step_final = best, best_loss, current_loss
        if units <= work_budget:
            work_best, work_loss, work_final = best, best_loss, current_loss
        records.append((units, before, proposal.loss, candidate_loss, current_loss, best_loss, accepted))

    runtime = process_time() - start
    wall_runtime = perf_counter() - wall_start
    return {
        "task": task.name, "tier": task.tier, "mode": task.mode, "seed": seed,
        "method": method, "policy": policy, "initial_raw_loss": initial_raw,
        "initial_loss": initial, "initial_work": initial_work,
        "final_training_loss_steps": step_final, "best_training_loss_steps": step_loss,
        "final_training_loss_work": work_final, "best_training_loss_work": work_loss,
        "held_out_loss_steps": _held_out(task, step_best),
        "held_out_loss_work": _held_out(task, work_best),
        "sweeps_to_zero": reached_zero, "sweeps_to_low_loss": reached_threshold,
        "work": asdict(work), "cpu_seconds": runtime, "wall_seconds": wall_runtime,
        "metrics": metrics, "curve": records,
    }


def _cut_diagnostics(task: Task, seed: int) -> dict:
    """Measure joint regret at a shared initial trace and exact parameter regret on small cuts."""
    program = task.initialize(seed)
    work = Work()
    if task.mode == "refit":
        program, _ = _refit(task, program, work)
    cut = layers(program, task.trainable())[0]
    trace = _trace(task, program, work)
    size = len(cut)
    observed = task.observed
    oracle = joint_credit(program, task.inputs, task.target, task.size, cut, observed)
    optimum = (size + 1) * oracle.loss + oracle.distance
    before = ((trace[program.outputs[0]] ^ task.target) & observed).bit_count()
    parameter = None
    if size == 1 or (size == 2 and task.tier == "A"):
        indices = cut + ((program.outputs[0],) if task.mode == "refit" else ())
        parameter = parameter_oracle(
            program, task.inputs, task.size, task.target, indices, observed,
            fit_output=(task.mode == "refit"),
        )
    runs = {}
    for method in STRUCTURED:
        preferences, ambiguous, impossible = _targets(task, program, method, cut, work)
        desired = []
        for signal in cut:
            wants_zero, wants_one = preferences.get(signal, (0, 0))
            desired.append((trace[signal] ^ (trace[signal] & wants_zero)) | wants_one)
        distance = sum(
            ((trace[signal] ^ value) & observed).bit_count()
            for signal, value in zip(cut, desired, strict=True)
        )
        loss = 0
        for assignment, errors in enumerate(oracle.cost_masks):
            rows = observed
            for position, value in enumerate(desired):
                rows &= value if (assignment >> position) & 1 else observed ^ (observed & value)
            loss += (rows & errors).bit_count()
        fitted = _fit(task, program, trace, preferences, size * observed.bit_count(), work)
        measured = fitted.loss
        if task.mode == "refit":
            _, measured = _refit(task, fitted.program, work)
        single_losses = [
            _fit(task, program, trace, {signal: preference}, observed.bit_count(), work).loss
            for signal, preference in preferences.items()
        ]
        interference = fitted.loss - before - sum(single - before for single in single_losses)
        eta = (
            (before - measured) / (before - parameter.loss)
            if parameter is not None and parameter.loss < before
            else None
        )
        runs[method] = {
            "activation_loss": loss, "distance": distance,
            "joint_objective_regret": (size + 1) * loss + distance - optimum,
            "ambiguous_inverse": ambiguous, "impossible_inverse": impossible,
            "minimum_local_error": fitted.local_error, "contradictory_labels": fitted.contradictory,
            "supervised_pairs": fitted.supervised, "unsupervised_pairs": fitted.unsupervised,
            "changed_cells": fitted.changed_cells, "changed_entries": fitted.changed_entries,
            "raw_candidate_loss": fitted.loss, "candidate_loss": measured,
            "single_cell_candidate_losses": single_losses, "interference": interference,
            "eta": eta,
        }
    return {
        "task": task.name, "seed": seed, "cut": cut, "initial_loss": before,
        "optimal_joint_loss": oracle.loss, "optimal_joint_distance": oracle.distance,
        "ambiguous_joint_rows": sum(count > 1 for count in oracle.optimal_counts),
        "joint_assignments": oracle.evaluated_assignments,
        "parameter_oracle_loss": None if parameter is None else parameter.loss,
        "parameter_configurations": None if parameter is None else parameter.evaluated_configurations,
        "zero_available_parameter_improvement": (
            None if parameter is None else parameter.loss == before
        ),
        "methods": runs,
    }


def run(
    trials: int, sweeps: int, work_budget: int, pilot: bool = False,
    names: tuple[str, ...] = (),
) -> dict:
    """Execute paired comparisons, three update policies, and small oracle checks."""
    wall_start = perf_counter()
    configurations = tasks(include_alternative="random9_alt" in names)
    if names:
        unknown = set(names) - {task.name for task in configurations}
        if unknown:
            raise ValueError(f"unknown tasks: {', '.join(sorted(unknown))}")
        configurations = tuple(task for task in configurations if task.name in names)
    elif pilot:
        pilot_names = ("and_trap", "xor_trap", "parity4", "parity9_free", "depth4", "random9_partial")
        configurations = tuple(task for task in configurations if task.name in pilot_names)
    rows = []
    diagnostics = []
    parameters = []
    for task in configurations:
        # Depth, held-out, and no-refit cases are smaller probes in the main run.
        n_trials = 1 if task.tier == "A" else trials
        if task.tier == "D" or task.held_out or task.mode == "free":
            n_trials = min(n_trials, 20)
        policies = (
            ("simultaneous", "sequential") if task.tier == "A" or task.name == "parity9_cut" else ()
        )
        parameters.append({
            "task": task.name, "tier": task.tier, "mode": task.mode, "trials": n_trials,
            "examples": task.size, "observed": task.observed.bit_count(), "held_out": task.held_out.bit_count(),
            "routes": [cell.sources for cell in task.teacher.cells],
            "teacher_tables": [cell.table for cell in task.teacher.cells],
            "trainable": task.trainable(),
        })
        for index in range(n_trials):
            seed = 20262000 + index
            for method in METHODS:
                rows.append(_train(task, method, "accepted", seed, sweeps, work_budget))
            for policy in policies:
                for method in STRUCTURED:
                    rows.append(_train(task, method, policy, seed, sweeps, work_budget))
            if index < 2:
                diagnostics.append(_cut_diagnostics(task, seed))
    return {
        "environment": {"python": platform.python_version(), "platform": platform.platform()},
        "protocol": {
            "pilot": pilot, "base_seed": 20262000, "trial_limit": trials,
            "sweeps": sweeps, "work_budget": work_budget,
            "neutral_policy": "accept equal training loss",
            "work_units": (
                "8 * packed LUT evaluations + counted popcounts + inverse pattern checks + "
                "ceil((factor pattern checks + scalar joint popcounts) / observed examples)"
            ),
            "curve_columns": ["work", "before", "raw_candidate", "candidate", "current", "best", "accepted"],
        },
        "wall_seconds": perf_counter() - wall_start,
        "tasks": parameters,
        "runs": rows,
        "diagnostics": diagnostics,
    }


def main() -> None:
    """Write one JSON artifact, optionally gzip compressed, and print run sizes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--sweeps", type=int, default=12)
    parser.add_argument("--work-budget", type=int, default=1200)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--task", action="append", default=[], help="select a named task")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.trials, args.sweeps, args.work_budget) < 1:
        parser.error("budgets and trial count must be positive")
    trials = min(args.trials, 3) if args.pilot else args.trials
    result = run(trials, args.sweeps, args.work_budget, args.pilot, tuple(args.task))
    if args.output.suffix == ".gz":
        with gzip.open(args.output, mode="wt", encoding="utf-8") as handle:
            json.dump(result, handle, separators=(",", ":"), allow_nan=False)
    else:
        with args.output.open("w", encoding="utf-8") as handle:
            json.dump(result, handle, separators=(",", ":"), allow_nan=False)
    print(
        f"{len(result['runs'])} runs and {len(result['diagnostics'])} "
        f"oracle comparisons written to {args.output}"
    )


if __name__ == "__main__":
    main()
