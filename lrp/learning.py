"""Frozen-trace updates and bounded optimization over LUT parameters."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import product

from .bitvectors import _require_int, _validate_signal, batch_mask
from .fitting import fit_lut
from .loss import _observed_bits
from .lut import _pattern_masks
from .program import Program, forward


@dataclass(frozen=True)
class CellFit:
    """A LUT proposal and local realizability metrics from the frozen trace."""

    signal_index: int
    table: int
    supervised_pairs: int
    contradictory_labels: int
    conflicting_patterns: int
    minimum_local_error: int
    changed_entries: int


@dataclass(frozen=True)
class UpdateResult:
    """A simultaneous proposal and its measured end-to-end loss."""

    program: Program
    loss: int
    before_loss: int
    supervised_pairs: int
    contradictory_labels: int
    conflicting_patterns: int
    minimum_local_error: int
    changed_entries: int
    changed_cells: int
    cell_fits: tuple[CellFit, ...]
    packed_lut_evaluations: int
    popcounts: int


@dataclass(frozen=True)
class ParameterResult:
    """An exact optimum over the specified cell signals and its search work."""

    program: Program
    loss: int
    signal_indices: tuple[int, ...]
    evaluated_configurations: int
    packed_lut_evaluations: int
    popcounts: int
    fitting_calls: int


def _cell_offset(program: Program, signal_index: int) -> int:
    _require_int(signal_index, "cell signal index")
    offset = signal_index - program.n_inputs
    if not 0 <= offset < len(program.cells):
        raise ValueError(f"signal index {signal_index} must name a cell output")
    return offset


def _output_index(program: Program) -> int:
    if len(program.outputs) != 1:
        raise ValueError("parameter learning requires a single program output")
    return program.outputs[0]


def replace_tables(program: Program, tables: Mapping[int, int]) -> Program:
    """Return a program with selected LUTs replaced, indexed by cell signal."""
    cells = list(program.cells)
    for signal_index, table in tables.items():
        offset = _cell_offset(program, signal_index)
        cells[offset] = replace(cells[offset], table=table)
    return replace(program, cells=tuple(cells))


def fit_updates(
    program: Program,
    signals: Sequence[int],
    batch_size: int,
    target: int,
    preferences: Mapping[int, tuple[int, int]],
    observation_mask: int | None = None,
) -> UpdateResult:
    """Fit and apply simultaneous proposals from one trace of the original program.

    Preferences map cell signal indices to disjoint (zero, one) masks. Only
    observed examples contribute. Contradictory labels count all supervised
    pairs in patterns that request both outputs. Minimum local error counts
    the unavoidable mismatches on the frozen trace.
    """
    output = _output_index(program)
    mask = batch_mask(batch_size)
    observed = _observed_bits(observation_mask, mask)
    _validate_signal(target, mask, "target")
    frozen = tuple(signals)
    if len(frozen) != program.n_inputs + len(program.cells):
        raise ValueError("signals must contain the complete forward trace")
    for index, value in enumerate(frozen):
        _validate_signal(value, mask, f"signal {index}")

    replacements: dict[int, int] = {}
    cell_fits = []
    popcounts = 1
    before_loss = ((frozen[output] ^ target) & observed).bit_count()
    for index, (w0, w1) in preferences.items():
        cell = program.cells[_cell_offset(program, index)]
        _validate_signal(w0, mask, "w0")
        _validate_signal(w1, mask, "w1")
        if w0 & w1:
            raise ValueError("target masks w0 and w1 must be disjoint")
        w0 &= observed
        w1 &= observed

        a, b, c = (frozen[source] for source in cell.sources)
        table, error = fit_lut(a, b, c, w0, w1, cell.table, mask)
        changed = (table ^ cell.table).bit_count()
        supervised = (w0 | w1).bit_count()
        conflicting = [
            matches for matches in _pattern_masks(a, b, c, mask)
            if (matches & w0) and (matches & w1)
        ]
        contradictory = sum((matches & (w0 | w1)).bit_count() for matches in conflicting)
        popcounts += 18 + len(conflicting)
        cell_fits.append(
            CellFit(index, table, supervised, contradictory, len(conflicting), error, changed)
        )
        if changed:
            replacements[index] = table

    candidate = program
    loss = before_loss
    evaluations = 0
    if replacements:
        candidate = replace_tables(program, replacements)
        candidate_trace = forward(candidate, frozen[:program.n_inputs], batch_size)
        loss = ((candidate_trace[output] ^ target) & observed).bit_count()
        evaluations = len(program.cells)
        popcounts += 1

    return UpdateResult(
        program=candidate,
        loss=loss,
        before_loss=before_loss,
        supervised_pairs=sum(fit.supervised_pairs for fit in cell_fits),
        contradictory_labels=sum(fit.contradictory_labels for fit in cell_fits),
        conflicting_patterns=sum(fit.conflicting_patterns for fit in cell_fits),
        minimum_local_error=sum(fit.minimum_local_error for fit in cell_fits),
        changed_entries=sum(fit.changed_entries for fit in cell_fits),
        changed_cells=len(replacements),
        cell_fits=tuple(cell_fits),
        packed_lut_evaluations=evaluations,
        popcounts=popcounts,
    )


def parameter_oracle(
    program: Program,
    packed_inputs: Sequence[int],
    batch_size: int,
    target: int,
    signal_indices: Sequence[int],
    observation_mask: int | None = None,
    *,
    max_configurations: int = 65_536,
    fit_output: bool = False,
) -> ParameterResult:
    """Find the exact observed-loss optimum over one or two selected LUTs.

    Only the truth tables at the named cell signal indices may change. If
    fit_output is set, that set must contain the output LUT. Enumerate the
    other selected tables and optimize the output analytically for each.
    max_configurations bounds enumerated assignments, including the one
    empty assignment if fitting only the output. Objective ties keep the
    first enumerated configuration; analytical output ties keep the old bit.
    """
    output = _output_index(program)
    indices = tuple(signal_indices)
    if not 1 <= len(indices) <= 2:
        raise ValueError("select one or two LUT cell signals")
    for index in indices:
        _cell_offset(program, index)
    if len(set(indices)) != len(indices):
        raise ValueError("selected LUT cell signals must be distinct")
    if fit_output and output not in indices:
        raise ValueError("fit_output requires the output LUT among the selected signals")

    enumerated = tuple(index for index in indices if not fit_output or index != output)
    configurations = 256 ** len(enumerated)
    _require_int(max_configurations, "max_configurations")
    if max_configurations <= 0:
        raise ValueError("max_configurations must be positive")
    if configurations > max_configurations:
        raise ValueError(
            f"parameter search needs {configurations} configurations "
            f"but the budget is {max_configurations}"
        )

    mask = batch_mask(batch_size)
    observed = _observed_bits(observation_mask, mask)
    _validate_signal(target, mask, "target")
    w1 = target & observed
    w0 = observed ^ w1
    best_loss = batch_size + 1
    best_program = program
    for tables in product(range(256), repeat=len(enumerated)):
        replacements = dict(zip(enumerated, tables, strict=True))
        candidate = replace_tables(program, replacements)
        trace = forward(candidate, packed_inputs, batch_size)
        if fit_output:
            cell = program.cells[output - program.n_inputs]
            a, b, c = (trace[source] for source in cell.sources)
            table, loss = fit_lut(a, b, c, w0, w1, cell.table, mask)
            replacements[output] = table
        else:
            loss = ((trace[output] ^ target) & observed).bit_count()
        if loss < best_loss:
            best_loss = loss
            best_program = replace_tables(program, replacements) if fit_output else candidate

    return ParameterResult(
        program=best_program,
        loss=best_loss,
        signal_indices=indices,
        evaluated_configurations=configurations,
        packed_lut_evaluations=configurations * len(program.cells),
        popcounts=configurations * (16 if fit_output else 1),
        fitting_calls=configurations if fit_output else 0,
    )
