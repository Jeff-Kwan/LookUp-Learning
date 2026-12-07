"""Fixed-routing tasks and deterministic initialization for Step 2 comparisons."""

from dataclasses import dataclass
from random import Random

from lrp import Cell, Program, batch_mask, forward, observation_mask, select_outputs, truth_table_inputs


@dataclass(frozen=True)
class Task:
    """A target and its fixed architecture, with explicit supervision masks."""

    name: str
    tier: str
    teacher: Program
    inputs: tuple[int, ...]
    target: int
    size: int
    observed: int
    held_out: int
    mode: str

    def initialize(self, seed: int) -> Program:
        """Draw every trainable table independently from a uniform distribution."""
        if self.tier == "A":
            return Program(
                self.teacher.n_inputs,
                (Cell(0, self.teacher.cells[0].sources),
                 Cell(0, self.teacher.cells[1].sources), self.teacher.cells[2]),
                self.teacher.outputs,
            )
        rng = Random(seed)
        cells = tuple(
            cell if self.mode == "cut" and index == len(self.teacher.cells) - 1
            else Cell(rng.randrange(256), cell.sources)
            for index, cell in enumerate(self.teacher.cells)
        )
        return Program(self.teacher.n_inputs, cells, self.teacher.outputs)

    def trainable(self) -> tuple[int, ...]:
        """Return the signal indices of parameters varied by every optimizer."""
        begin = self.teacher.n_inputs
        end = begin + len(self.teacher.cells) - (self.mode != "free")
        return tuple(range(begin, end))


def _program(inputs: int, routes: tuple[tuple[int, int, int], ...], tables: tuple[int, ...]) -> Program:
    cells = tuple(Cell(table, route) for table, route in zip(tables, routes, strict=True))
    return Program(inputs, cells, (inputs + len(cells) - 1,))


def _nontrivial_teacher(
    inputs: int, routes: tuple[tuple[int, int, int], ...], seed: int
) -> Program:
    packed_inputs = truth_table_inputs(inputs)
    size = 1 << inputs
    rng = Random(seed)
    for _ in range(4096):
        tables = tuple(rng.randrange(256) for _ in routes)
        teacher = _program(inputs, routes, tables)
        (target,) = select_outputs(teacher, forward(teacher, packed_inputs, size))
        # Every input must affect at least one output on the complete domain.
        if all(
            ((target ^ (target >> (1 << index))) & (batch_mask(size) ^ column))
            for index, column in enumerate(packed_inputs)
        ):
            return teacher
    raise RuntimeError("could not draw a teacher with all inputs essential")


def _make(name: str, tier: str, teacher: Program, mode: str = "refit", *, partial: bool = False) -> Task:
    size = 1 << teacher.n_inputs
    inputs = truth_table_inputs(teacher.n_inputs)
    (target,) = select_outputs(teacher, forward(teacher, inputs, size))
    full = batch_mask(size)
    observed = full
    if partial:
        observed = observation_mask(size, Random(6803).sample(range(size), size * 3 // 4))
    return Task(name, tier, teacher, inputs, target, size, observed, full ^ observed, mode)


def tasks(*, include_alternative: bool = False) -> tuple[Task, ...]:
    """Build the fixed cases used by full and pilot comparisons."""
    two_routes = ((0, 1, 2), (4, 3, 0))
    parity4 = _program(4, ((0, 1, 2), (4, 3, 3)), (0x96, 0x66))
    parity9_routes = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (9, 10, 11))
    parity9 = _program(9, parity9_routes, (0x96,) * 4)
    trap_routes = ((0, 1, 2), (0, 1, 2), (3, 4, 2))
    depth3_routes = ((0, 1, 2), (7, 3, 4), (8, 5, 6))
    depth4_routes = ((0, 1, 2), (9, 3, 4), (10, 5, 6), (11, 7, 8))
    cases = (
        _make("and_trap", "A", _program(3, trap_routes, (255, 255, 0x88)), "cut"),
        _make("xor_trap", "A", _program(3, trap_routes, (255, 0, 0x66)), "cut"),
        _make("parity4", "B", parity4),
        _make("nested_and_or", "B", _program(4, ((0, 1, 2), (4, 2, 3)), (0x88, 0xFE))),
        _make("mux", "B", _program(4, two_routes, (0xCA, 0x66))),
        _make("random4", "B", _nontrivial_teacher(4, two_routes, 2041)),
        _make("parity9_cut", "C", parity9, "cut"),
        _make("parity9", "C", parity9),
        _make("random9", "C", _nontrivial_teacher(9, parity9_routes, 2042)),
        _make("parity9_free", "C", parity9, "free"),
        _make("depth3", "D", _nontrivial_teacher(7, depth3_routes, 2043)),
        _make("depth4", "D", _nontrivial_teacher(9, depth4_routes, 2044)),
        _make("parity4_partial", "B", parity4, partial=True),
        _make("random9_partial", "C", _nontrivial_teacher(9, parity9_routes, 2042), partial=True),
    )

    if include_alternative:
        alternative = _nontrivial_teacher(9, parity9_routes, 2045)
        return cases + (_make("random9_alt", "C", alternative),)
    return cases


def layers(program: Program, trainable: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
    """Group trainable signal indices into non-ancestral cuts, output first."""
    depths = [0] * program.n_inputs
    groups: dict[int, list[int]] = {}
    for index, cell in enumerate(program.cells, program.n_inputs):
        depth = 1 + max(depths[source] for source in cell.sources)
        depths.append(depth)
        if index in trainable:
            groups.setdefault(depth, []).append(index)
    return tuple(tuple(groups[depth]) for depth in sorted(groups, reverse=True))
