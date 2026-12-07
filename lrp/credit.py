"""Exact individual credit and nearest inverse targets for Boolean programs."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from random import Random

from .bitvectors import _require_int, _validate_signal, batch_mask
from .loss import _observed_bits
from .lut import _eval_lut
from .program import Program, forward


@dataclass(frozen=True)
class Credit:
    """Observed error masks when forcing a cell to zero or one."""

    error_zero: int
    error_one: int

    @property
    def wants_zero(self) -> int:
        return self.error_one & ~self.error_zero

    @property
    def wants_one(self) -> int:
        return self.error_zero & ~self.error_one


@dataclass(frozen=True)
class InverseCredit:
    """Label masks by cell, and counts of ambiguous and impossible inverse requests."""

    targets: dict[int, tuple[int, int]]
    ambiguous: int
    impossible: int
    patterns: int = 0


def _single_output(program: Program) -> int:
    if len(program.outputs) != 1:
        raise ValueError("credit assignment requires exactly one output")
    return program.outputs[0]


def _cell_signal(program: Program, signal: int) -> None:
    _require_int(signal, "cell signal index")
    if not program.n_inputs <= signal < program.n_inputs + len(program.cells):
        raise ValueError(f"signal {signal} must refer to a cell output")


def _credit_masks(target: int, batch_size: int, observation_mask: int | None) -> tuple[int, int]:
    full_mask = batch_mask(batch_size)
    _validate_signal(target, full_mask, "target")
    return full_mask, _observed_bits(observation_mask, full_mask)


def intervention_forward(
    program: Program,
    packed_inputs: Sequence[int],
    batch_size: int,
    overrides: Mapping[int, int],
) -> tuple[int, ...]:
    """Execute from inputs, overriding selected cell outputs by absolute signal index."""
    full_mask = batch_mask(batch_size)
    signals = list(packed_inputs)
    if len(signals) != program.n_inputs:
        raise ValueError(f"expected {program.n_inputs} input signals, got {len(signals)}")
    for index, signal in enumerate(signals):
        _validate_signal(signal, full_mask, f"input signal {index}")
    for index, value in overrides.items():
        _cell_signal(program, index)
        _validate_signal(value, full_mask, f"intervention on signal {index}")
    for index, cell in enumerate(program.cells, program.n_inputs):
        if index in overrides:
            signals.append(overrides[index])
        else:
            a, b, c = cell.sources
            signals.append(_eval_lut(cell.table, signals[a], signals[b], signals[c], full_mask))
    return tuple(signals)


def individual_credit(
    program: Program,
    packed_inputs: Sequence[int],
    target: int,
    batch_size: int,
    observation_mask: int | None = None,
    *,
    cells: Sequence[int] | None = None,
) -> dict[int, Credit]:
    """Re-execute twice per selected cell to obtain exact individual activation costs."""
    output = _single_output(program)
    full_mask, observed = _credit_masks(target, batch_size, observation_mask)
    indices = tuple(cells) if cells is not None else tuple(
        range(program.n_inputs, program.n_inputs + len(program.cells))
    )
    if not indices:
        intervention_forward(program, packed_inputs, batch_size, {})
    credits = {}
    for index in indices:
        prediction_zero = intervention_forward(program, packed_inputs, batch_size, {index: 0})[output]
        prediction_one = intervention_forward(program, packed_inputs, batch_size, {index: full_mask})[output]
        credits[index] = Credit(
            (prediction_zero ^ target) & observed, (prediction_one ^ target) & observed
        )
    return credits


def _tree_inputs(program: Program) -> dict[int, tuple[int, ...]]:
    """Map active cells to unique sources in reverse topological order."""
    output = _single_output(program)
    if output < program.n_inputs:
        return {}
    active = {output}
    inputs = {}
    for index in range(output, program.n_inputs - 1, -1):
        if index not in active:
            continue
        sources = tuple(dict.fromkeys(program.cells[index - program.n_inputs].sources))
        inputs[index] = sources
        for source in sources:
            if source < program.n_inputs:
                continue
            if source in active:
                raise ValueError(f"active topology is not a tree: cell signal {source} has distinct consumers")
            active.add(source)
    return inputs


def reverse_credit(
    program: Program,
    packed_inputs: Sequence[int],
    target: int,
    batch_size: int,
    observation_mask: int | None = None,
) -> dict[int, Credit]:
    """Propagate exact costs to active cells on a tree, handling repeated slots jointly."""
    inputs = _tree_inputs(program)
    full_mask, observed = _credit_masks(target, batch_size, observation_mask)
    signals = forward(program, packed_inputs, batch_size)
    if not inputs:
        return {}

    costs = {program.outputs[0]: Credit(target & observed, (full_mask ^ target) & observed)}
    for index, sources in inputs.items():
        cell = program.cells[index - program.n_inputs]
        downstream = costs[index]
        for source in sources:
            if source < program.n_inputs:
                continue
            error_masks = []
            for forced in (0, full_mask):
                a, b, c = (forced if slot == source else signals[slot] for slot in cell.sources)
                selector = _eval_lut(cell.table, a, b, c, full_mask)
                error_masks.append(
                    (selector & downstream.error_one)
                    | ((full_mask ^ selector) & downstream.error_zero)
                )
            costs[source] = Credit(*error_masks)
    return costs


def _inverse_patterns(
    table: int, slots: tuple[int, int, int], pattern: int, desired: int, n_inputs: int
) -> list[int]:
    """Find equally near compatible patterns, counting distinct source changes."""
    current = {source: (pattern >> slot) & 1 for slot, source in enumerate(slots)}
    nearest = []
    best_distance = len(current) + 1
    for candidate in range(8):
        if (table >> candidate) & 1 != desired:
            continue
        values = {source: (candidate >> slot) & 1 for slot, source in enumerate(slots)}
        if any(values[source] != (candidate >> slot) & 1 for slot, source in enumerate(slots)):
            continue
        if any(values[source] != current[source] for source in current if source < n_inputs):
            continue
        distance = sum(values[source] != current[source] for source in current)
        if distance < best_distance:
            nearest = []
            best_distance = distance
        if distance == best_distance:
            nearest.append(candidate)
    return nearest


def inverse_credit(
    program: Program,
    packed_inputs: Sequence[int],
    target: int,
    batch_size: int,
    observation_mask: int | None = None,
    *,
    seed: int | None = None,
) -> InverseCredit:
    """Propagate one nearest compatible target per observed row through an active tree."""
    inputs = _tree_inputs(program)
    full_mask, observed = _credit_masks(target, batch_size, observation_mask)
    signals = forward(program, packed_inputs, batch_size)
    if not inputs:
        return InverseCredit({}, 0, 0)
    rng = Random(seed) if seed is not None else None
    pending = {program.outputs[0]: (observed ^ (target & observed), target & observed)}
    ambiguous = impossible = patterns = 0
    for index, sources in inputs.items():
        if index not in pending:
            continue
        cell = program.cells[index - program.n_inputs]
        children = {source: [0, 0] for source in sources if source >= program.n_inputs}
        for pattern in range(8):
            matches = full_mask
            for slot, source in enumerate(cell.sources):
                signal = signals[source]
                matches &= signal if (pattern >> slot) & 1 else full_mask ^ signal
            for desired, labeled in enumerate(pending[index]):
                rows = matches & labeled
                if not rows:
                    continue
                patterns += 8
                nearest = _inverse_patterns(cell.table, cell.sources, pattern, desired, program.n_inputs)
                if not nearest:
                    impossible += rows.bit_count()
                    continue
                if len(nearest) > 1:
                    ambiguous += rows.bit_count()
                selections = {nearest[0]: rows}
                if rng is not None and len(nearest) > 1:
                    selections = {}
                    while rows:
                        row = rows & -rows
                        choice = rng.choice(nearest)
                        selections[choice] = selections.get(choice, 0) | row
                        rows ^= row
                for choice, selected_rows in selections.items():
                    for source, labels in children.items():
                        value = (choice >> cell.sources.index(source)) & 1
                        labels[value] |= selected_rows
        for source, (zero, one) in children.items():
            if zero or one:
                pending[source] = (zero, one)
    return InverseCredit(pending, ambiguous, impossible, patterns)
