"""Train fixed-target replica architectures with full and layer consensus."""

import argparse
from collections import Counter
from dataclasses import dataclass, field
import gzip
import json
from math import isfinite
from pathlib import Path
import platform
from random import Random
from time import perf_counter, process_time

from lrp import Program, batch_mask, fit_lut, forward
from lrp.dag_credit import CreditWork, consensus_credit
from lrp.learning import replace_tables
from lrp.lut import _pattern_masks
from lrp.overparameterization import ReplicaArchitecture, expand_program

from .step02_tasks import layers
from .step03_tasks import Task
from .step04_controls import verify_embedding
from .step04_tasks import study_tasks


BASE_SEED = 20264000
SEARCH_OFFSET = 271828
ROUTING_SEED = 4041
CAPACITIES = (1, 3, 9, 27, 81)
UPDATE_CHECKPOINTS = (1, 5, 10, 25, 50, 100, 250, 1000)
SNAPSHOT_STEPS = frozenset((0, 1, 5, 10, 25))
PRIMARY = ("parity9_free", "shared_reconvergent", "adder4")
RANDOM = ("random_entry", "random_lut", "restart")
RECORD_FIELDS = (
    "before_objective", "candidate_objective", "before_logical", "candidate_logical",
    "before_population", "candidate_population", "accepted", "changed_entries",
    "changed_cells", "changed_predictions", "became_correct", "became_incorrect",
    "nonzero_entries", "informative_cells", "cpu_seconds",
    "mean_abs_population_score_change", "population_score_change_variance",
)
(
    BEFORE_OBJECTIVE, CANDIDATE_OBJECTIVE, BEFORE_LOGICAL, CANDIDATE_LOGICAL,
    BEFORE_POPULATION, CANDIDATE_POPULATION, ACCEPTED, CHANGED_ENTRIES,
    CHANGED_CELLS, CHANGED_PREDICTIONS, BECAME_CORRECT, BECAME_INCORRECT,
    NONZERO_ENTRIES, INFORMATIVE_CELLS, CPU_SECONDS, SCORE_CHANGE, SCORE_VARIANCE,
) = range(len(RECORD_FIELDS))


@dataclass
class Work:
    """Separate counters for forward evaluation, credit, fitting and scoring."""

    credit: CreditWork = field(default_factory=CreditWork)
    forward_luts: int = 0
    popcounts: int = 0
    candidate_evaluations: int = 0
    proposals: int = 0
    external_aggregation_cpu: float = 0.0

    def counts(self) -> dict[str, float | int]:
        return {
            "packed_lut_evaluations": self.forward_luts + self.credit.packed_lut_evaluations,
            "forward_packed_luts": self.forward_luts,
            "backward_packed_luts": self.credit.packed_lut_evaluations,
            "packed_boolean_operations": self.credit.packed_boolean_operations,
            "popcounts": self.popcounts + self.credit.popcounts,
            "consensus_cancelled_requests": self.credit.cancelled_requests,
            "candidate_evaluations": self.candidate_evaluations,
            "parameter_proposals": self.proposals,
            "external_aggregation_cpu_seconds": self.external_aggregation_cpu,
        }


@dataclass(frozen=True)
class Scored:
    """A program, its full trace, and both observed objectives."""

    program: Program
    trace: tuple[int, ...]
    predictions: tuple[int, ...]
    logical: int
    population: int

    def objective(self, aggregation: str) -> int:
        return self.population if aggregation == "population" else self.logical


@dataclass(frozen=True)
class Proposal:
    """A simultaneous replacement and evidence statistics from one trace."""

    tables: dict[int, int]
    changed_entries: int
    informative_cells: int
    nonzero_entries: int
    by_depth: dict[int, tuple[int, int]]


def _logical_loss(predictions: tuple[int, ...], targets: tuple[int, ...], observed: int) -> int:
    return sum(
        ((prediction ^ target) & observed).bit_count()
        for prediction, target in zip(predictions, targets, strict=True)
    )


def _score(task: Task, architecture: ReplicaArchitecture, program: Program, work: Work) -> Scored:
    trace = forward(program, task.inputs, task.size)
    work.forward_luts += len(program.cells)
    start = process_time() if architecture.aggregation != "tree" else None
    predictions = architecture.predict(trace, task.size)
    if start is not None:
        work.external_aggregation_cpu += process_time() - start
    logical = _logical_loss(predictions, task.targets, task.observed)
    work.popcounts += len(predictions)
    population = logical
    if architecture.replicas != 1:
        population = sum(
            ((trace[index] ^ target) & task.observed).bit_count()
            for signals, target in zip(architecture.populations, task.targets, strict=True)
            for index in signals
        )
        work.popcounts += len(predictions) * architecture.replicas
    return Scored(program, trace, predictions, logical, population)


def _depths(program: Program) -> tuple[int, ...]:
    depths = [0] * program.n_inputs
    for cell in program.cells:
        depths.append(1 + max(depths[index] for index in cell.sources))
    return tuple(depths)


def _active(program: Program) -> set[int]:
    active = set(program.outputs)
    for index in range(program.n_inputs + len(program.cells) - 1, program.n_inputs - 1, -1):
        if index in active:
            active.update(program.cells[index - program.n_inputs].sources)
    return active


def _fingerprint(program: Program) -> tuple[int, ...]:
    return tuple(cell.table for cell in program.cells)


def _proposal(
    task: Task,
    architecture: ReplicaArchitecture,
    state: Scored,
    cut: tuple[int, ...],
    method: str,
    rng: Random,
    depths: tuple[int, ...],
    work: Work,
) -> Proposal:
    """Fit one cut using one unchanged Step 3 backward pass."""
    program, trace = state.program, state.trace
    replacements = {}
    by_depth: dict[int, tuple[int, int]] = {}
    informative_cells = 0
    nonzero_entries = 0
    if method == "consensus":
        start = process_time() if architecture.aggregation == "flat" else None
        targets, observed = architecture.supervision(trace, task.targets, task.size, task.observed)
        if start is not None:
            work.external_aggregation_cpu += process_time() - start
        credit = consensus_credit(program, trace, targets, task.size, observed, work=work.credit)
        full_mask = batch_mask(task.size)
        for index in cut:
            zero, one = credit[index]
            if not (zero or one):
                continue  # All eight ties retain the old entries under fit_lut.
            cell = program.cells[index - program.n_inputs]
            a, b, c = (trace[source] for source in cell.sources)
            table, _ = fit_lut(a, b, c, zero, one, cell.table, full_mask)
            replacements[index] = table
            informative_cells += 1
            informative_entries = sum(
                (matches & zero).bit_count() != (matches & one).bit_count()
                for matches in _pattern_masks(a, b, c, full_mask)
            )
            nonzero_entries += informative_entries
            signals, entries = by_depth.get(depths[index], (0, 0))
            by_depth[depths[index]] = signals + 1, entries + informative_entries
            work.popcounts += 32
    elif method == "restart":
        replacements = {index: rng.randrange(256) for index in cut}
    else:
        index = rng.choice(cut)
        current = program.cells[index - program.n_inputs].table
        replacements = {
            index: current ^ (1 << rng.randrange(8)) if method == "random_entry" else rng.randrange(256)
        }

    changed = {
        index: table for index, table in replacements.items()
        if table != program.cells[index - program.n_inputs].table
    }
    work.proposals += 1
    work.popcounts += len(changed)
    changed_entries = sum(
        (table ^ program.cells[index - program.n_inputs].table).bit_count()
        for index, table in changed.items()
    )
    return Proposal(changed, changed_entries, informative_cells, nonzero_entries, by_depth)


def _prediction_changes(task: Task, previous: Scored, candidate: Scored, work: Work) -> tuple[int, int, int]:
    changed = corrected = spoiled = 0
    for old, new, target in zip(previous.predictions, candidate.predictions, task.targets, strict=True):
        difference = old ^ new
        newly_correct = difference & (old ^ target) & task.observed
        newly_incorrect = difference & (new ^ target) & task.observed
        changed += difference.bit_count()
        corrected += newly_correct.bit_count()
        spoiled += newly_incorrect.bit_count()
    work.popcounts += 3 * len(task.targets)
    return changed, corrected, spoiled


def _population_changes(
    task: Task, architecture: ReplicaArchitecture, previous: Scored, candidate: Scored
) -> tuple[float, float]:
    """Calculate signed score variance and mean absolute change over measured rows."""
    if previous is candidate:
        return 0.0, 0.0
    before = previous.trace
    after = candidate.trace
    total = squares = absolute = 0
    for group in architecture.populations:
        deltas = [0] * task.size
        for signal in group:
            changed = before[signal] ^ after[signal]
            while changed:
                bit = changed & -changed
                row = bit.bit_length() - 1
                deltas[row] += 1 if after[signal] & bit else -1
                changed ^= bit
        total += sum(deltas)
        absolute += sum(abs(delta) for delta in deltas)
        squares += sum(delta * delta for delta in deltas)
    count = task.size * len(architecture.populations)
    denominator = count * architecture.replicas
    return absolute / denominator, (squares * count - total ** 2) / denominator ** 2


def _endpoint(state: Scored, task: Task, architecture: ReplicaArchitecture, best_logical: int) -> dict:
    return {
        "objective": state.objective(architecture.aggregation),
        "logical": state.logical,
        "population": state.population,
        "best_logical": best_logical,
        "heldout": _logical_loss(state.predictions, task.targets, task.held_out) if task.held_out else None,
    }


def _validate_initial(template: Program, program: Program, trainable: tuple[int, ...]) -> None:
    if template.n_inputs != program.n_inputs or template.outputs != program.outputs:
        raise ValueError("initial program does not use the architecture's inputs and outputs")
    if len(template.cells) != len(program.cells):
        raise ValueError("initial program does not use the architecture's cells")
    mutable = set(trainable)
    for index, (expected, actual) in enumerate(zip(template.cells, program.cells, strict=True), program.n_inputs):
        if expected.sources != actual.sources or (index not in mutable and expected.table != actual.table):
            raise ValueError("initial program changed routing or fixed infrastructure")


def train(
    task: Task,
    architecture: ReplicaArchitecture,
    *,
    method: str = "consensus",
    schedule: str = "full",
    seed: int = BASE_SEED,
    max_updates: int = 100,
    cpu_budgets: tuple[float, ...] = (0.01, 0.1),
    cpu_guard: float = 1.0,
    initial_program: Program | None = None,
    routing_seed: int = ROUTING_SEED,
    snapshots: bool = False,
) -> dict:
    """Run a fixed-objective trajectory and record separate step and CPU endpoints."""
    if method not in ("consensus", *RANDOM) or schedule not in ("full", "layer"):
        raise ValueError("unknown method or schedule")
    if schedule == "layer" and method in RANDOM:
        raise ValueError("search controls use the full trainable population")
    if max_updates <= 0 or not cpu_budgets or not all(isfinite(b) and 0 < b <= cpu_guard for b in cpu_budgets):
        raise ValueError("update and CPU budgets must be positive and fit the finite guard")
    if not isfinite(cpu_guard):
        raise ValueError("CPU guard must be finite")
    start_cpu, start_wall = process_time(), perf_counter()
    work = Work()
    rng = Random(seed + SEARCH_OFFSET)
    program = initial_program if initial_program is not None else architecture.initialize(seed)
    trainable = tuple(architecture.trainable)
    if not trainable:
        raise ValueError("training requires at least one trainable cell")
    if initial_program is not None:
        _validate_initial(architecture.template, initial_program, trainable)
    cuts = layers(program, trainable) if schedule == "layer" else (trainable,)
    depths = _depths(program)
    initial = _score(task, architecture, program, work)
    initial_cpu = process_time() - start_cpu
    state = best = initial
    objective = architecture.aggregation
    best_logical = initial.logical
    best_step = initial, best_logical
    cpu_points = sorted(set(cpu_budgets))
    best_cpu = dict.fromkeys(cpu_points, (initial, best_logical))
    records = []
    update_points = {point for point in UPDATE_CHECKPOINTS if point <= max_updates} | {max_updates}
    update_values = {}
    archive = {}
    population_diagnostics = []
    credit_depth: dict[int, tuple[int, int]] = {}
    metrics: Counter = Counter()
    states = {(0, _fingerprint(program)): 0}
    moves = 0
    configurations = {_fingerprint(program)}
    elapsed = initial_cpu
    finish = "budgets"
    threshold = task.observed.bit_count() * len(task.targets) // 16
    threshold_update = 0 if initial.logical <= threshold else None
    threshold_cpu = initial_cpu if threshold_update == 0 else None
    logical_zero_update = 0 if initial.logical == 0 else None
    objective_zero_update = 0 if initial.objective(objective) == 0 else None

    while state.objective(objective):
        step = len(records)
        if step >= max_updates and elapsed >= cpu_points[-1]:
            break
        if elapsed >= cpu_guard:
            finish = "cpu_guard"
            break
        proposal = _proposal(task, architecture, state, cuts[step % len(cuts)], method, rng, depths, work)
        candidate = state
        if proposal.tables:
            changed_program = replace_tables(state.program, proposal.tables)
            candidate = _score(task, architecture, changed_program, work)
            work.candidate_evaluations += 1

        previous_objective = state.objective(objective)
        candidate_objective = candidate.objective(objective)
        accepted = candidate_objective <= previous_objective
        changed_predictions, corrected, spoiled = _prediction_changes(task, state, candidate, work)
        metrics["accepted" if accepted else "rejected"] += 1
        metrics["neutral"] += candidate_objective == previous_objective
        metrics["no_op"] += not proposal.tables
        metrics["changed_cells"] += len(proposal.tables)
        metrics["changed_entries"] += proposal.changed_entries
        metrics["nonzero_entries"] += proposal.nonzero_entries
        metrics["informative_cells"] += proposal.informative_cells
        if not accepted:
            metrics["rejected_loss_increase"] += candidate_objective - previous_objective
        for depth, (count, entries) in proposal.by_depth.items():
            old_count, old_entries = credit_depth.get(depth, (0, 0))
            credit_depth[depth] = old_count + count, old_entries + entries

        # Trace diagnostics are evaluated after training to avoid charging them to the optimizer.
        score_change = score_variance = None
        if method == "consensus":
            population_diagnostics.append((step, state, candidate))
        if snapshots and method == "consensus" and step in SNAPSHOT_STEPS:
            archive[str(step)] = {
                "step": step, "tables": _fingerprint(state.program),
                "proposed_tables": _fingerprint(candidate.program),
                "raw_candidate_objective": candidate_objective, "accepted": accepted,
            }
        before = state
        if accepted:
            state = candidate
            moves += bool(proposal.tables)
        if state.objective(objective) < best.objective(objective):
            best = state
        best_logical = min(best_logical, state.logical)
        elapsed = process_time() - start_cpu
        completed_updates = step + 1
        if threshold_update is None and best_logical <= threshold:
            threshold_update, threshold_cpu = completed_updates, elapsed
        if best_logical == 0 and logical_zero_update is None:
            logical_zero_update = completed_updates
        if state.objective(objective) == 0:
            objective_zero_update = completed_updates
        if completed_updates <= max_updates:
            best_step = best, best_logical
        if completed_updates in update_points:
            update_values[completed_updates] = best.objective(objective), best_logical
        for budget in cpu_points:
            if elapsed <= budget:
                best_cpu[budget] = best, best_logical
        records.append((
            previous_objective, candidate_objective, before.logical, candidate.logical,
            before.population, candidate.population, accepted, proposal.changed_entries,
            len(proposal.tables), changed_predictions, corrected, spoiled,
            proposal.nonzero_entries, proposal.informative_cells, elapsed, score_change, score_variance,
        ))

        if not state.objective(objective):
            break
        if method == "consensus":
            tables = _fingerprint(state.program)
            metrics["repeated_configurations"] += tables in configurations
            configurations.add(tables)
            next_state = (completed_updates % len(cuts), tables)
            if next_state in states:
                finish = "nonzero_fixed_point" if moves == states[next_state] else "nonzero_cycle"
                metrics["repeated_rejections_prevented"] += not accepted
                break
            states[next_state] = moves

    cpu_seconds = process_time() - start_cpu
    wall_seconds = perf_counter() - start_wall
    if not state.objective(objective):
        finish = "exact_objective"
    terminal = finish in ("exact_objective", "nonzero_fixed_point", "nonzero_cycle")
    if terminal:
        for point in update_points:
            if point > len(records):
                update_values[point] = best.objective(objective), best_logical
    if snapshots and method == "consensus":
        archive.setdefault("0", {"step": 0, "tables": _fingerprint(initial.program)})
        archive["final"] = {"step": len(records), "tables": _fingerprint(state.program)}
    for step, previous, candidate in population_diagnostics:
        values = list(records[step])
        values[SCORE_CHANGE], values[SCORE_VARIANCE] = _population_changes(
            task, architecture, previous, candidate
        )
        records[step] = tuple(values)

    return {
        "task": task.name, "replicas": architecture.replicas, "k": architecture.replicas,
        "family": architecture.family, "aggregation": objective, "routing_seed": routing_seed,
        "seed": seed, "method": method, "schedule": schedule, "stop_reason": finish,
        "trainable_cells": len(trainable), "fixed_cells": architecture.fixed_count,
        "observed_logical_pairs": task.observed.bit_count() * len(task.targets),
        "heldout_logical_pairs": task.held_out.bit_count() * len(task.targets),
        "initial_cpu_seconds": initial_cpu,
        "initial_logical": initial.logical, "initial_population": initial.population,
        "initial_objective": initial.objective(objective),
        "updates": len(records),
        "endpoint_updates": _endpoint(best_step[0], task, architecture, best_step[1]),
        "endpoint_updates_complete": len(records) >= max_updates or terminal,
        "endpoints_cpu": {
            str(budget): _endpoint(point[0], task, architecture, point[1])
            for budget, point in best_cpu.items()
        },
        "endpoints_cpu_complete": {
            str(budget): initial_cpu <= budget and (elapsed >= budget or terminal)
            for budget in cpu_points
        },
        "terminal": _endpoint(state, task, architecture, best_logical),
        "curve": update_values,
        "threshold": threshold, "updates_to_threshold": threshold_update,
        "cpu_seconds_to_threshold": threshold_cpu, "updates_to_logical_zero": logical_zero_update,
        "updates_to_objective_zero": objective_zero_update,
        "cpu_seconds": cpu_seconds, "wall_seconds": wall_seconds,
        "work": work.counts(), "metrics": dict(metrics), "credit_by_depth": credit_depth,
        "snapshots": archive, "records": records,
    }


@dataclass(frozen=True)
class Condition:
    task: str
    replicas: int
    family: str = "independent"
    aggregation: str = "tree"
    method: str = "consensus"
    schedule: str = "full"


def _conditions(preset: str) -> tuple[Condition, ...]:
    if preset == "pilot":
        return tuple(
            Condition(task, k, family)
            for task in PRIMARY for k in (1, 3, 9, 27)
            for family in (("independent",) if k == 1 else ("independent", "interconnected"))
        ) + (
            Condition("shared_reconvergent", 9, "interconnected", "flat"),
            Condition("shared_reconvergent", 9, "interconnected", "population"),
            Condition("shared_reconvergent", 9, schedule="layer"),
        )
    if preset == "extended":
        return (
            Condition("shared_reconvergent", 1), Condition("shared_reconvergent", 81),
            Condition("shared_reconvergent", 81, "interconnected"),
            Condition("adder4", 243, "interconnected"),
            Condition("shared_reconvergent", 1, method="restart"),
        )
    primary = [
        Condition(task, k, family) for task in PRIMARY for k in CAPACITIES
        for family in (("independent",) if k == 1 else ("independent", "interconnected"))
    ]
    layers_to_test = [
        Condition(task, k, family, schedule="layer") for task in PRIMARY for k in (1, 9, 81)
        for family in (("independent",) if k == 1 else ("interconnected",))
    ]
    aggregations = [
        Condition(task, 9, family, aggregation)
        for task in ("parity9_free", "shared_reconvergent", "adder4")
        for family in ("independent", "interconnected") for aggregation in ("flat", "population")
    ]
    search = [
        Condition(task, k, family, method=method)
        for task in PRIMARY for k, family in ((1, "independent"), (9, "interconnected"))
        for method in RANDOM
    ]
    heldout = [Condition("shared_partial", 1)] + [
        Condition("shared_partial", 9, family) for family in ("independent", "interconnected")
    ]
    return tuple(primary + layers_to_test + aggregations + search + heldout)


def run(
    plans: tuple[Condition, ...],
    trials: int,
    max_updates: int,
    cpu_budgets: tuple[float, ...],
    cpu_guard: float,
    routing_seed: int,
) -> dict:
    """Fit paired networks on fixed Step 3 targets."""
    start_cpu, start_wall = process_time(), perf_counter()
    by_task = study_tasks()
    configurations = []
    rows = []
    for plan in plans:
        task = by_task[plan.task]
        architecture = expand_program(
            task.topology, plan.replicas, plan.family, plan.aggregation, routing_seed=routing_seed
        )
        program = architecture.template
        active = _active(program)
        embedding = verify_embedding(task, architecture)
        configurations.append({
            **vars(plan), "trainable_cells": len(architecture.trainable),
            "fixed_cells": architecture.fixed_count,
            "active_trainable_cells": len(set(architecture.trainable) & active),
            "aggregation_depth": architecture.aggregation_depth, "batch_size": task.size,
            "observed_examples": task.observed.bit_count(), "heldout_examples": task.held_out.bit_count(),
            "outputs": len(task.targets), "task_metadata": task.metadata, "trials": trials,
            "embedding_verified": True, "connectivity": embedding,
        })
        for trial in range(trials):
            rows.append(train(
                task, architecture, method=plan.method, schedule=plan.schedule,
                seed=BASE_SEED + trial, max_updates=max_updates, cpu_budgets=cpu_budgets,
                cpu_guard=cpu_guard, routing_seed=routing_seed,
                snapshots=plan.method == "consensus" and plan.schedule == "full" and (trial < 3 or plan.replicas == 1),
            ))
    return {
        "environment": {"python": platform.python_version(), "platform": platform.platform()},
        "protocol": {
            "seed": BASE_SEED, "search_offset": SEARCH_OFFSET, "routing_seed": routing_seed,
            "max_updates": max_updates, "cpu_budgets": cpu_budgets, "cpu_guard": cpu_guard,
            "record_fields": RECORD_FIELDS, "curve_fields": ("best_objective", "best_logical"),
            "train_acceptance": "nonincreasing observed objective including neutral moves",
        },
        "conditions": configurations, "runs": rows,
        "cpu_seconds": process_time() - start_cpu, "wall_seconds": perf_counter() - start_wall,
    }


def main() -> None:
    """Write deterministic configuration and measured outcomes as a JSON archive."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=("pilot", "main", "extended"), default="main")
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--max-updates", type=int, default=100)
    parser.add_argument("--cpu-budgets", type=float, nargs="+", default=[0.01, 0.1])
    parser.add_argument("--cpu-guard", type=float, default=1.0)
    parser.add_argument("--routing-seed", type=int, default=ROUTING_SEED)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.trials <= 0 or args.max_updates <= 0 or not isfinite(args.cpu_guard) or not all(
        isfinite(budget) and 0 < budget <= args.cpu_guard for budget in args.cpu_budgets
    ):
        parser.error("trials and budgets must be positive, and CPU budgets must fit the finite guard")
    result = run(
        _conditions(args.preset), args.trials, args.max_updates, tuple(args.cpu_budgets), args.cpu_guard,
        args.routing_seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if args.output.suffix == ".gz" else open
    with opener(args.output, "wt", encoding="utf-8") as handle:
        json.dump(result, handle, separators=(",", ":"), allow_nan=False)
    print(f"{len(result['runs'])} runs in {result['wall_seconds']:.2f} s written to {args.output}")


if __name__ == "__main__":
    main()
