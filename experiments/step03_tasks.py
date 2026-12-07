"""Fixed-routing benchmarks for shared and reconvergent Boolean programs."""

from collections import Counter
from dataclasses import dataclass
from random import Random

from lrp import Cell, Program, batch_mask, forward, pack, select_outputs, truth_table_inputs

from .step02_tasks import tasks as step02_tasks


@dataclass(frozen=True)
class Task:
    """A teacher's input-output examples and the student's fixed routing."""

    name: str
    tier: str
    topology: Program
    inputs: tuple[int, ...]
    targets: tuple[int, ...]
    size: int
    observed: int
    held_out: int
    mode: str
    metadata: dict

    def initialize(self, seed: int) -> Program:
        """Draw every student LUT independently and uniformly from 0 to 255."""
        rng = Random(seed)
        return Program(
            self.topology.n_inputs,
            tuple(Cell(rng.randrange(256), cell.sources) for cell in self.topology.cells),
            self.topology.outputs,
        )

    def trainable(self) -> tuple[int, ...]:
        """List cell signals selected directly by the learner or search baseline."""
        return tuple(
            index for index in range(self.topology.n_inputs, self.topology.n_inputs + len(self.topology.cells))
            if self.mode != "refit" or index not in self.topology.outputs
        )


def _program(n_inputs, routes, tables, outputs):
    return Program(
        n_inputs,
        tuple(Cell(table, route) for table, route in zip(tables, routes, strict=True)),
        tuple(outputs),
    )


def _cell_ancestors(program: Program, output: int) -> set[int]:
    ancestors: set[int] = set()
    pending = [output]
    while pending:
        index = pending.pop()
        if index >= program.n_inputs and index not in ancestors:
            ancestors.add(index)
            pending.extend(program.cells[index - program.n_inputs].sources)
    return ancestors


def _architecture(program: Program) -> dict:
    depths = [0] * program.n_inputs
    ancestor_sets = [_cell_ancestors(program, index) for index in program.outputs]
    active = set.union(set(), *ancestor_sets)
    fan_out = Counter()
    for index, cell in enumerate(program.cells, program.n_inputs):
        depths.append(1 + max(depths[source] for source in cell.sources))
        if index in active:
            fan_out.update({source for source in cell.sources if source >= program.n_inputs})
    hidden = active.difference(program.outputs)
    return {
        "n_inputs": program.n_inputs,
        "n_outputs": len(program.outputs),
        "available_cells": len(program.cells),
        "active_cells": len(active),
        "active_depth": max((depths[index] for index in program.outputs), default=0),
        "available_width_by_depth": dict(sorted(Counter(depths[program.n_inputs:]).items())),
        "active_width_by_depth": dict(sorted(Counter(depths[index] for index in active).items())),
        "active_cell_fan_out_histogram": dict(sorted(Counter(fan_out[index] for index in active).items())),
        "active_edges_from_cells": fan_out.total(),
        "cells_with_multiple_active_consumers": sum(fan_out[index] > 1 for index in active),
        "shared_hidden_across_outputs": sorted(
            index for index in hidden if sum(index in ancestors for ancestors in ancestor_sets) > 1
        ),
        "routes": [cell.sources for cell in program.cells],
        "output_indices": program.outputs,
    }


def _teacher_metrics(
    program: Program,
    inputs: tuple[int, ...],
    trace: tuple[int, ...],
    size: int,
    complete: bool,
) -> dict:
    full = batch_mask(size)
    outputs = select_outputs(program, trace)
    intermediates = trace[program.n_inputs:]
    essential = None
    if complete:
        essential = [
            [
                index for index, column in enumerate(inputs)
                if (output ^ (output >> (1 << index))) & (full ^ column)
            ]
            for output in outputs
        ]
    return {
        "output_ones": [output.bit_count() for output in outputs],
        "output_one_fraction": [output.bit_count() / size for output in outputs],
        "distinct_output_columns": len(set(outputs)),
        "output_groups_up_to_complement": len({min(output, full ^ output) for output in outputs}),
        "essential_inputs_by_output": essential,
        "essential_input_union_count": None if essential is None else len(set().union(*essential)),
        "constant_cell_signals_on_dataset": sum(value in (0, full) for value in intermediates),
        "duplicate_cell_signals_on_dataset": len(intermediates) - len(set(intermediates)),
    }


def _data(n_inputs: int, n_sampled: int | None = None, *, seed: int = 30801):
    if n_sampled is None:
        size = 1 << n_inputs
        return truth_table_inputs(n_inputs), size, batch_mask(size), 0, {
            "kind": "complete",
            "index_order": "input i on example j has bit (j >> i) & 1",
        }
    indices = Random(seed).sample(range(1 << n_inputs), n_sampled)
    inputs = tuple(pack((row >> index) & 1 for row in indices) for index in range(n_inputs))
    observed = batch_mask(n_sampled // 2)
    return inputs, n_sampled, observed, batch_mask(n_sampled) ^ observed, {
        "kind": "sampled_without_replacement",
        "sample_seed": seed,
        "row_indices": indices,
        "train_count": n_sampled // 2,
    }


def _make(
    name: str,
    tier: str,
    teacher: Program,
    mode: str = "free",
    data=None,
    generation: dict | None = None,
    partial_seed: int | None = None,
) -> Task:
    inputs, size, observed, held_out, split = data or _data(teacher.n_inputs)
    if partial_seed is not None:
        if held_out:
            raise ValueError("partial_seed requires a complete dataset")
        train_indices = Random(partial_seed).sample(range(size), size * 3 // 4)
        observed = sum(1 << row for row in train_indices)
        held_out = batch_mask(size) ^ observed
        split = {**split, "split_seed": partial_seed, "train_count": len(train_indices)}
    trace = forward(teacher, inputs, size)
    topology = Program(
        teacher.n_inputs, tuple(Cell(0, cell.sources) for cell in teacher.cells), teacher.outputs
    )
    return Task(
        name, tier, topology, inputs, select_outputs(teacher, trace), size, observed, held_out, mode,
        {
            **_architecture(teacher),
            "dataset": split,
            "teacher_generation": generation or {"kind": "hand_authored"},
            "teacher_metrics": _teacher_metrics(
                teacher, inputs, trace, size, complete=split["kind"] == "complete"
            ),
        },
    )


def _ripple_adder(width: int) -> Program:
    n_inputs = 2 * width
    cells = []
    sums = []
    for bit in range(width):
        carry_in = n_inputs + len(cells) - 1 if bit else width
        sources = (bit, width + bit, carry_in)
        sums.append(n_inputs + len(cells))
        cells.extend(
            (Cell(0x96 if bit else 0x66, sources), Cell(0xE8 if bit else 0x88, sources))
        )
    return Program(n_inputs, tuple(cells), (*sums, n_inputs + len(cells) - 1))


def _layered_routes(n_inputs: int, width: int, depth: int, outputs: int, seed: int):
    rng = Random(seed)
    routes = []
    sources = list(range(n_inputs))
    for size in (width,) * depth + (outputs,):
        start = n_inputs + len(routes)
        routes.extend(tuple(rng.sample(sources, 3)) for _ in range(size))
        sources = list(range(start, start + size))
    return tuple(routes), tuple(sources)


def _layered(
    name: str,
    *,
    n_inputs: int,
    width: int,
    depth: int,
    route_seed: int,
    teacher_seed: int,
    filtered: bool,
    n_sampled: int | None = None,
) -> Task:
    routes, outputs = _layered_routes(n_inputs, width, depth, 3, route_seed)
    data = _data(n_inputs, n_sampled)
    inputs, size, observed, _, split = data
    rng = Random(teacher_seed)
    train_rows = observed.bit_count()
    for attempt in range(1, 1025):
        teacher = _program(n_inputs, routes, [rng.randrange(256) for _ in routes], outputs)
        trace = forward(teacher, inputs, size)
        targets = select_outputs(teacher, trace)
        # Filter using training rows only. Complements do not add an independent output.
        train_targets = [target & observed for target in targets]
        train_balance = [column.bit_count() for column in train_targets]
        diversity = len({min(column, column ^ observed) for column in train_targets})
        if filtered and not (
            all(train_rows <= 8 * count <= 7 * train_rows for count in train_balance)
            and diversity == len(outputs)
        ):
            continue
        if filtered and split["kind"] == "complete":
            essential = _teacher_metrics(teacher, inputs, trace, size, True)["essential_input_union_count"]
            if essential < min(4, n_inputs):
                continue
        generation = {
            "kind": "filtered_uniform" if filtered else "uniform",
            "routing_seed": route_seed,
            "teacher_seed": teacher_seed,
            "teacher_draw": attempt,
            "hidden_width": width,
            "hidden_depth": depth,
            "filter": (
                "all training output-one fractions in [1/8, 7/8], outputs distinct up to "
                "complement, at least four essential inputs on complete truth tables"
                if filtered else None
            ),
        }
        return _make(name, "D", teacher, data=data, generation=generation)
    raise RuntimeError(f"no filtered teacher satisfied {name} in 1024 draws")


def _legacy(task) -> Task:
    steps = "Step 2 " + task.name.removesuffix("_free")
    return _make(task.name, "A", task.teacher, task.mode, generation={
        "kind": "step02", "source_task": steps,
    })


def tasks() -> tuple[Task, ...]:
    """Build the paired benchmark suite with deterministic teachers and data splits."""
    legacy = {task.name: task for task in step02_tasks()}
    a = tuple(_legacy(legacy[name]) for name in (
        "parity4", "nested_and_or", "random4", "parity9", "parity9_free",
    ))
    shared = _program(
        7, ((0, 1, 2), (7, 3, 4), (7, 5, 6)), (0x96, 0xE8, 0x96), (8, 9)
    )
    reconvergent = _program(
        9,
        ((0, 1, 2), (9, 3, 4), (9, 5, 6), (10, 11, 7), (9, 10, 8)),
        (0x96, 0xE8, 0x96, 0x96, 0xCA),
        (12, 13),
    )
    b = (
        _make("shared_single", "B", shared),
        _make("shared_reconvergent", "B", reconvergent),
        _make("shared_partial", "B", shared, partial_seed=30802),
    )
    c = (
        _make("half_adder", "C", _ripple_adder(1)),
        _make("full_adder", "C", _program(3, ((0, 1, 2), (0, 1, 2)), (0x96, 0xE8), (3, 4))),
        _make("adder2", "C", _ripple_adder(2)),
        _make("adder4", "C", _ripple_adder(4)),
    )
    d = (
        _layered("dag_w4_d2_uniform", n_inputs=8, width=4, depth=2, route_seed=30701, teacher_seed=30716, filtered=False),
        _layered("dag_w4_d2", n_inputs=8, width=4, depth=2, route_seed=30701, teacher_seed=30716, filtered=True),
        _layered("dag_w8_d2", n_inputs=8, width=8, depth=2, route_seed=30702, teacher_seed=30712, filtered=True),
        _layered("dag_w4_d4", n_inputs=8, width=4, depth=4, route_seed=30703, teacher_seed=30713, filtered=True),
        _layered("dag_w8_d4", n_inputs=8, width=8, depth=4, route_seed=30705, teacher_seed=30721, filtered=True),
        _layered("dag_w8_d4_sampled", n_inputs=18, width=8, depth=4, route_seed=30704, teacher_seed=30714, filtered=True, n_sampled=512),
    )
    return a + b + c + d
