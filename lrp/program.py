"""Topologically ordered Boolean programs and stateless forward execution."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from .bitvectors import _require_int, _validate_signal, batch_mask
from .lut import _eval_lut, _validate_table


@dataclass(frozen=True)
class Cell:
    """An eight-bit LUT and the signal indices of its three inputs."""

    table: int
    sources: tuple[int, int, int]

    def __post_init__(self) -> None:
        _validate_table(self.table)
        sources = tuple(self.sources)
        if len(sources) != 3:
            raise ValueError("a cell must have exactly three source indices")
        for source in sources:
            _require_int(source, "source index")
            if source < 0:
                raise ValueError("source index must be nonnegative")
        object.__setattr__(self, "sources", sources)


@dataclass(frozen=True)
class Program:
    """External inputs, topologically ordered cells, and output signal indices."""

    n_inputs: int
    cells: tuple[Cell, ...]
    outputs: tuple[int, ...]

    def __post_init__(self) -> None:
        _require_int(self.n_inputs, "n_inputs")
        if self.n_inputs < 0:
            raise ValueError("n_inputs must be nonnegative")

        cells = tuple(self.cells)
        for cell_index, cell in enumerate(cells):
            if not isinstance(cell, Cell):
                raise TypeError(f"cell {cell_index} must be a Cell")
            available = self.n_inputs + cell_index
            for source in cell.sources:
                if source >= available:
                    raise ValueError(
                        f"cell {cell_index} source index {source} must reference an earlier signal"
                    )

        outputs = tuple(self.outputs)
        for output in outputs:
            _require_int(output, "output index")
            if not 0 <= output < self.n_inputs + len(cells):
                raise ValueError(f"output index {output} does not reference a signal")

        object.__setattr__(self, "cells", cells)
        object.__setattr__(self, "outputs", outputs)


def forward(
    program: Program, packed_inputs: Sequence[int], batch_size: int
) -> tuple[int, ...]:
    """Return external inputs and all cell results in signal-index order."""
    full_mask = batch_mask(batch_size)
    signals = list(packed_inputs)
    if len(signals) != program.n_inputs:
        raise ValueError(f"expected {program.n_inputs} input signals, got {len(signals)}")
    for index, signal in enumerate(signals):
        _validate_signal(signal, full_mask, f"input signal {index}")

    for cell in program.cells:
        a, b, c = cell.sources
        signals.append(_eval_lut(cell.table, signals[a], signals[b], signals[c], full_mask))
    return tuple(signals)


def select_outputs(program: Program, signals: Sequence[int]) -> tuple[int, ...]:
    """Select outputs from a complete signal sequence returned by forward."""
    if len(signals) != program.n_inputs + len(program.cells):
        raise ValueError("expected the complete signal sequence for this program")
    return tuple(signals[index] for index in program.outputs)


def _cell_offset(program: Program, signal_index: int) -> int:
    _require_int(signal_index, "cell signal index")
    offset = signal_index - program.n_inputs
    if not 0 <= offset < len(program.cells):
        raise ValueError(f"signal index {signal_index} must name a cell output")
    return offset



def replace_tables(program: Program, tables: Mapping[int, int]) -> Program:
    """Return a program with selected LUTs replaced, indexed by cell signal."""
    cells = list(program.cells)
    for signal_index, table in tables.items():
        offset = _cell_offset(program, signal_index)
        cells[offset] = replace(cells[offset], table=table)
    return replace(program, cells=tuple(cells))
