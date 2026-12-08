"""Packed execution of dense count-LUT receivers and unary output contributions."""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

from .bitvectors import _require_int, _validate_signal, batch_mask
from .dense import DenseReceiver, packed_receive


def packed_unary(table: int, value: int, full_mask: int) -> int:
    """Execute a two-entry word on a packed Boolean signal."""
    zeros = (full_mask ^ value) if table & 1 else 0
    ones = value if table & 2 else 0
    return zeros | ones


@dataclass(frozen=True)
class Cell:
    """One unary contribution table with a fixed input signal."""

    table: int
    sources: tuple[int, ...]

    def __post_init__(self) -> None:
        sources = tuple(self.sources)
        if len(sources) != 1:
            raise ValueError("a unary contribution requires one source")
        _require_int(sources[0], "source index")
        _require_int(self.table, "unary table")
        if sources[0] < 0 or not 0 <= self.table < 4:
            raise ValueError("invalid unary contribution")
        object.__setattr__(self, "sources", sources)

    @property
    def adjustable_bits(self) -> int:
        return 2


Node = Cell | DenseReceiver


@dataclass(frozen=True)
class Program:
    """Topologically ordered hidden receivers and output contributions."""

    n_inputs: int
    cells: tuple[Node, ...]
    outputs: tuple[int, ...]

    def __post_init__(self) -> None:
        _require_int(self.n_inputs, "n_inputs")
        if self.n_inputs < 1:
            raise ValueError("a program requires at least one input")
        cells = tuple(self.cells)
        for signal, cell in enumerate(cells, self.n_inputs):
            if not isinstance(cell, (Cell, DenseReceiver)):
                raise TypeError("program cells must be dense receivers or unary contributions")
            if any(source >= signal for source in cell.sources):
                raise ValueError("each source must reference an earlier signal")
            if isinstance(cell, DenseReceiver) and cell.shortcut is not None and cell.shortcut >= signal:
                raise ValueError("each shortcut must reference an earlier signal")
        outputs = tuple(self.outputs)
        for signal in outputs:
            _require_int(signal, "output index")
            if not 0 <= signal < self.n_inputs + len(cells):
                raise ValueError("each output must reference a program signal")
        object.__setattr__(self, "cells", cells)
        object.__setattr__(self, "outputs", outputs)

    @cached_property
    def trainable_signals(self) -> tuple[int, ...]:
        """Order of packed executable words and optimizer pressure rows."""
        return tuple(
            signal for signal, cell in enumerate(self.cells, self.n_inputs)
            if cell.adjustable_bits
        )


def forward(program: Program, packed_inputs: Sequence[int], batch_size: int) -> tuple[int, ...]:
    """Return the exact Boolean signal trace, in program order."""
    full_mask = batch_mask(batch_size)
    signals = list(packed_inputs)
    if len(signals) != program.n_inputs:
        raise ValueError(f"expected {program.n_inputs} input signals, got {len(signals)}")
    for index, value in enumerate(signals):
        _validate_signal(value, full_mask, f"input signal {index}")
    for cell in program.cells:
        if isinstance(cell, DenseReceiver):
            value = packed_receive(cell, signals, full_mask)
        else:
            value = packed_unary(cell.table, signals[cell.sources[0]], full_mask)
        signals.append(value)
    return tuple(signals)


def select_outputs(program: Program, signals: Sequence[int]) -> tuple[int, ...]:
    """Select outputs from a complete program trace."""
    if len(signals) != program.n_inputs + len(program.cells):
        raise ValueError("expected a complete program trace")
    return tuple(signals[index] for index in program.outputs)
