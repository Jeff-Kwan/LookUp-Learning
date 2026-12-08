"""Topologically ordered Boolean programs and stateless forward execution."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from time import process_time

from .aggregation import count_bit, count_planes, threshold_mask
from .bitvectors import _require_int, _validate_signal, batch_mask
from .dense import DenseReceiver, DenseTrace, dense_trace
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
    """A Boolean truth table, selected operands, and optional static candidate banks."""

    table: int
    sources: tuple[int, ...]
    candidate_pairs: tuple[tuple[int, int] | None, ...] = ()
    selectors: int = 0
    routing_trainable: bool = False

    def __post_init__(self) -> None:
        sources = _sources_tuple(self.sources)
        _validate_arity(len(sources))
        _validate_table(self.table, len(sources))
        object.__setattr__(self, "sources", sources)
        _require_int(self.selectors, "selectors")
        if not isinstance(self.routing_trainable, bool):
            raise TypeError("routing_trainable must be a boolean")
        pairs = tuple(None if pair is None else _sources_tuple(pair) for pair in self.candidate_pairs)
        if pairs and len(pairs) != len(sources):
            raise ValueError("candidate pairs must have one entry per operand slot")
        allowed = 0
        for port, pair in enumerate(pairs):
            if pair is None:
                continue
            if len(pair) != 2 or pair[0] == pair[1]:
                raise ValueError("a routing selector needs two distinct candidates")
            allowed |= 1 << port
        if self.selectors < 0 or self.selectors & ~allowed:
            raise ValueError("selector mask must only address candidate ports")
        if not allowed and self.routing_trainable:
            raise ValueError("trainable routing requires candidate pairs")
        object.__setattr__(self, "candidate_pairs", pairs if allowed else ())
        if self.sources_for(self.selectors) != sources:
            raise ValueError("selected sources must match the candidate choices")

    def sources_for(self, selectors: int) -> tuple[int, ...]:
        """Resolve static operands for a port-indexed selector mask."""
        if not self.candidate_pairs:
            return self.sources
        return tuple(
            source if pair is None else pair[(selectors >> port) & 1]
            for port, (source, pair) in enumerate(zip(self.sources, self.candidate_pairs, strict=True))
        )

    @property
    def parameter_bits(self) -> int:
        """Number of truth-table entries."""
        return 1 << len(self.sources)

    @cached_property
    def routing_ports(self) -> tuple[int, ...]:
        """Trainable candidate ports in pressure and routing-evidence order."""
        if not self.routing_trainable:
            return ()
        return tuple(port for port, pair in enumerate(self.candidate_pairs) if pair is not None)

    @property
    def routing_bits(self) -> int:
        return len(self.routing_ports)

    @property
    def adjustable_bits(self) -> int:
        return self.parameter_bits + self.routing_bits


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


AggregationCache = dict[tuple[int, ...] | DenseReceiver, tuple[int, ...] | DenseTrace]
Node = Cell | Threshold | CountBit | Xor | DenseReceiver


def _population_planes(
    sources: tuple[int, ...], signals: Sequence[int], cache: AggregationCache
) -> tuple[int, ...]:
    if sources not in cache:
        cache[sources] = count_planes(signals[index] for index in sources)
    return cache[sources]


def _dense_state(
    cell: DenseReceiver, signals: Sequence[int], full_mask: int, cache: AggregationCache,
) -> DenseTrace:
    if cell not in cache:
        cache[cell] = dense_trace(cell, signals, full_mask)
    return cache[cell]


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
            if not isinstance(cell, (Cell, Threshold, CountBit, Xor, DenseReceiver)):
                raise TypeError(f"cell {cell_index} must be a LUT, dense receiver, or fixed operation")
            available = self.n_inputs + cell_index
            for source in cell.sources:
                if source >= available:
                    raise ValueError(
                        f"cell {cell_index} source index {source} must reference an earlier signal"
                    )
            if isinstance(cell, Cell):
                for pair in cell.candidate_pairs:
                    if pair is not None and max(pair) >= available:
                        raise ValueError(f"cell {cell_index} candidates must reference earlier signals")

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
            if isinstance(cell, Cell) or isinstance(cell, DenseReceiver) and cell.adjustable_bits
        )

    @cached_property
    def has_dense_receivers(self) -> bool:
        return any(isinstance(cell, DenseReceiver) for cell in self.cells)

    @cached_property
    def has_trainable_routes(self) -> bool:
        """Whether any executable LUT has adjustable operand choices."""
        return any(isinstance(cell, Cell) and cell.routing_trainable for cell in self.cells)


def forward(
    program: Program, packed_inputs: Sequence[int], batch_size: int,
    *, aggregation_cache: AggregationCache | None = None,
    fixed_cpu: list[float] | None = None,
    overrides: Mapping[int, int] | None = None,
) -> tuple[int, ...]:
    """Return the trace, forcing specified signal values for read-only interventions."""
    full_mask = batch_mask(batch_size)
    signals = list(packed_inputs)
    if len(signals) != program.n_inputs:
        raise ValueError(f"expected {program.n_inputs} input signals, got {len(signals)}")
    for index, signal in enumerate(signals):
        _validate_signal(signal, full_mask, f"input signal {index}")

    if overrides is not None:
        for index, signal in overrides.items():
            _require_int(index, "intervention signal index")
            if not 0 <= index < program.n_inputs + len(program.cells):
                raise ValueError(f"intervention signal index {index} does not reference a signal")
            _validate_signal(signal, full_mask, "intervention signal")
            if index < program.n_inputs:
                signals[index] = signal

    cache = {} if aggregation_cache is None else aggregation_cache
    cache.clear()
    for cell in program.cells:
        if overrides and len(signals) in overrides:
            signals.append(overrides[len(signals)])
            continue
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
        elif isinstance(cell, DenseReceiver):
            output = _dense_state(cell, signals, full_mask, cache).output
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
    cell = program.cells[offset]
    if not (isinstance(cell, Cell) or isinstance(cell, DenseReceiver) and cell.adjustable_bits):
        raise ValueError(f"signal index {signal_index} must name a trainable LUT or adjustable dense receiver")
    return offset


def replace_parameters(
    program: Program,
    tables: Mapping[int, int] | None = None,
    selectors: Mapping[int, int] | None = None,
) -> Program:
    """Replace tables and static selector masks simultaneously by absolute LUT signal."""
    tables = {} if tables is None else tables
    selectors = {} if selectors is None else selectors
    changed = dict.fromkeys((*tables, *selectors))
    if not changed:
        return program
    cells = list(program.cells)
    for index in changed:
        offset = _cell_offset(program, index)
        cell = cells[offset]
        mask = selectors.get(index, cell.selectors)
        _require_int(mask, "selectors")
        table = tables.get(index, cell.table)
        if isinstance(cell, DenseReceiver):
            if mask:
                raise ValueError("dense receivers have no operand selectors")
            cells[offset] = cell.with_table(table)
        else:
            cells[offset] = replace(cell, table=table, selectors=mask, sources=cell.sources_for(mask))
    return replace(program, cells=tuple(cells))


def replace_tables(program: Program, tables: Mapping[int, int]) -> Program:
    """Return a program with selected LUT tables replaced, indexed by cell signal."""
    return replace_parameters(program, tables)


def resolve_routing(program: Program) -> Program:
    """Strip candidate banks and retain the executable's selected operand indices."""
    if not any(isinstance(cell, Cell) and cell.candidate_pairs for cell in program.cells):
        return program
    cells = tuple(
        Cell(cell.table, cell.sources) if isinstance(cell, Cell) and cell.candidate_pairs else cell
        for cell in program.cells
    )
    return replace(program, cells=cells)
