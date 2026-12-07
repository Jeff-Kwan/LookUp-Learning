"""Topologically ordered Boolean programs and stateless forward execution."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from time import process_time

from .aggregation import count_bit, count_planes, threshold_mask
from .bitvectors import _require_int, _validate_signal, batch_mask
from .lut import _eval_lut, _eval_lut_variable, _validate_arity, _validate_table


def _sources_tuple(sources: Sequence[int]) -> tuple[int, ...]:
    sources = tuple(sources)
    for source in sources:
        _require_int(source, "source index")
        if source < 0:
            raise ValueError("source index must be nonnegative")
    return sources


@dataclass(frozen=True)
class Cell:
    """A trainable Boolean truth table and its ordered input slots."""

    table: int
    sources: tuple[int, ...]

    def __post_init__(self) -> None:
        sources = _sources_tuple(self.sources)
        _validate_arity(len(sources))
        _validate_table(self.table, len(sources))
        object.__setattr__(self, "sources", sources)

    @property
    def parameter_bits(self) -> int:
        return 1 << len(self.sources)


@dataclass(frozen=True)
class Threshold:
    """A fixed output that is one when its population score reaches the threshold."""

    sources: tuple[int, ...]
    threshold: int

    def __post_init__(self) -> None:
        sources = _sources_tuple(self.sources)
        if not sources or len(set(sources)) != len(sources):
            raise ValueError("thresholds need a nonempty population of distinct vote signals")
        _require_int(self.threshold, "threshold")
        if not 0 <= self.threshold <= len(sources) + 1:
            raise ValueError("threshold must be between zero and one above the population size")
        object.__setattr__(self, "sources", sources)


@dataclass(frozen=True)
class Xor:
    """A fixed exclusive-or of distinct signals, with an empty XOR equal to zero."""

    sources: tuple[int, ...]

    def __post_init__(self) -> None:
        sources = _sources_tuple(self.sources)
        if len(set(sources)) != len(sources):
            raise ValueError("XOR sources must be distinct")
        object.__setattr__(self, "sources", sources)


@dataclass(frozen=True)
class CountBit:
    """One fixed binary or Gray coordinate of a population count."""

    sources: tuple[int, ...]
    bit: int
    encoding: str = "binary"

    def __post_init__(self) -> None:
        sources = _sources_tuple(self.sources)
        if not sources or len(set(sources)) != len(sources):
            raise ValueError("count bits need a nonempty population of distinct vote signals")
        _require_int(self.bit, "count bit")
        if not 0 <= self.bit < len(sources).bit_length():
            raise ValueError("count bit must be within the population's encoded width")
        if self.encoding not in ("binary", "gray"):
            raise ValueError("count bit encoding must be binary or gray")
        object.__setattr__(self, "sources", sources)


AggregationCache = dict[tuple[int, ...], tuple[int, ...]]
Node = Cell | Threshold | CountBit | Xor


def _population_planes(
    sources: tuple[int, ...], signals: Sequence[int], cache: AggregationCache
) -> tuple[int, ...]:
    if sources not in cache:
        cache[sources] = count_planes(signals[index] for index in sources)
    return cache[sources]


@dataclass(frozen=True)
class Program:
    """External inputs, topologically ordered cells, and output signal indices."""

    n_inputs: int
    cells: tuple[Node, ...]
    outputs: tuple[int, ...]

    def __post_init__(self) -> None:
        _require_int(self.n_inputs, "n_inputs")
        if self.n_inputs < 0:
            raise ValueError("n_inputs must be nonnegative")

        cells = tuple(self.cells)
        for cell_index, cell in enumerate(cells):
            if not isinstance(cell, (Cell, Threshold, CountBit, Xor)):
                raise TypeError(f"cell {cell_index} must be a LUT or fixed operation")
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

    @cached_property
    def trainable_signals(self) -> tuple[int, ...]:
        """Absolute signal indices of the program's executable LUT tables."""
        return tuple(
            index for index, cell in enumerate(self.cells, self.n_inputs)
            if isinstance(cell, Cell)
        )


def forward(
    program: Program, packed_inputs: Sequence[int], batch_size: int,
    *, aggregation_cache: AggregationCache | None = None,
    fixed_cpu: list[float] | None = None,
) -> tuple[int, ...]:
    """Return all signals with optional count caching and fixed-operation CPU timing."""
    full_mask = batch_mask(batch_size)
    signals = list(packed_inputs)
    if len(signals) != program.n_inputs:
        raise ValueError(f"expected {program.n_inputs} input signals, got {len(signals)}")
    for index, signal in enumerate(signals):
        _validate_signal(signal, full_mask, f"input signal {index}")

    cache = {} if aggregation_cache is None else aggregation_cache
    cache.clear()
    for cell in program.cells:
        timed = fixed_cpu is not None and not isinstance(cell, Cell)
        started = process_time() if timed else 0.0
        if isinstance(cell, Threshold):
            planes = _population_planes(cell.sources, signals, cache)
            output = threshold_mask(planes, cell.threshold, full_mask)
        elif isinstance(cell, CountBit):
            planes = _population_planes(cell.sources, signals, cache)
            output = count_bit(planes, cell.bit, cell.encoding)
        elif isinstance(cell, Xor):
            output = 0
            for source in cell.sources:
                output ^= signals[source]
        elif len(cell.sources) == 3:
            a, b, c = cell.sources
            output = _eval_lut(cell.table, signals[a], signals[b], signals[c], full_mask)
        else:
            inputs = tuple(signals[index] for index in cell.sources)
            output = _eval_lut_variable(cell.table, inputs, full_mask)
        signals.append(output)
        if timed:
            fixed_cpu[0] += process_time() - started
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
    if not isinstance(program.cells[offset], Cell):
        raise ValueError(f"signal index {signal_index} must name a trainable LUT")
    return offset


def replace_tables(program: Program, tables: Mapping[int, int]) -> Program:
    """Return a program with selected LUTs replaced, indexed by cell signal."""
    cells = list(program.cells)
    for signal_index, table in tables.items():
        offset = _cell_offset(program, signal_index)
        cells[offset] = replace(cells[offset], table=table)
    return replace(program, cells=tuple(cells))
