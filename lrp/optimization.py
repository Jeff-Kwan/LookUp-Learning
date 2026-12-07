"""Frozen-program evidence collection and integer pressure updates."""

from collections.abc import Sequence
from dataclasses import dataclass

from .bitvectors import _require_int, _validate_signal, batch_mask
from .dag_credit import CreditWork, _check_trace
from .learning import _cell_offset, replace_tables
from .lut import _pattern_masks
from .program import Program


@dataclass(frozen=True)
class OptimizerState:
    """Executable program and one pressure vector per trainable LUT."""

    program: Program
    pressures: tuple[tuple[int, ...], ...]

    def fingerprint(self) -> tuple[tuple[int, ...], tuple[tuple[int, ...], ...]]:
        """Give the complete deterministic state within fixed routing."""
        return tuple(cell.table for cell in self.program.cells), self.pressures


def _offsets(program: Program, trainable: Sequence[int]) -> tuple[int, ...]:
    offsets = tuple(_cell_offset(program, signal) for signal in trainable)
    if len(set(offsets)) != len(offsets):
        raise ValueError("trainable indices must be distinct")
    return offsets


def initialize_state(program: Program, trainable: Sequence[int]) -> OptimizerState:
    """Attach zero pressures in the supplied order of trainable LUT signals."""
    offsets = _offsets(program, trainable)
    return OptimizerState(program, ((0,) * 8,) * len(offsets))


def entry_evidence(
    program: Program,
    trace: Sequence[int],
    preferences: Sequence[tuple[int, int]],
    trainable: Sequence[int],
    batch_size: int,
    *,
    work: CreditWork | None = None,
) -> tuple[tuple[int, ...], ...]:
    """Compute signed wants-one minus wants-zero counts from one frozen trace."""
    mask = batch_mask(batch_size)
    _check_trace(program, trace, mask)
    if len(preferences) != len(trace):
        raise ValueError("preferences must contain a mask pair for every signal")
    offsets = _offsets(program, trainable)
    result = []
    computed = 0
    for signal, offset in zip(trainable, offsets, strict=True):
        zero, one = preferences[signal]
        _validate_signal(zero, mask, "zero preference")
        _validate_signal(one, mask, "one preference")
        if zero & one:
            raise ValueError("preference masks must be disjoint")
        if not (zero or one):
            result.append((0,) * 8)
            continue
        a, b, c = (trace[index] for index in program.cells[offset].sources)
        result.append(tuple(
            (pattern & one).bit_count() - (pattern & zero).bit_count()
            for pattern in _pattern_masks(a, b, c, mask)
        ))
        computed += 1
    if work is not None:
        work.popcounts += 16 * computed
        work.integer_credit_operations += 8 * computed
        work.packed_boolean_operations += 35 * computed
    return tuple(result)


def propose_update(
    state: OptimizerState,
    trainable: Sequence[int],
    evidence: Sequence[Sequence[int]],
    threshold: int,
) -> OptimizerState:
    """Propose executable flips and pressure changes from the complete frozen state."""
    _require_int(threshold, "threshold")
    if threshold < 1:
        raise ValueError("threshold must be positive")
    program = state.program
    offsets = _offsets(program, trainable)
    if len(evidence) != len(offsets) or len(state.pressures) != len(offsets):
        raise ValueError("evidence and pressures must match the trainable LUTs")

    replacements = {}
    pressures = []
    for index, offset, votes, old_pressures in zip(
        trainable, offsets, evidence, state.pressures, strict=True
    ):
        if len(votes) != 8 or len(old_pressures) != 8:
            raise ValueError("each trainable LUT needs eight evidence and pressure values")
        table = program.cells[offset].table
        flip = 0
        next_pressures = []
        for entry, (value, pressure) in enumerate(zip(votes, old_pressures, strict=True)):
            _require_int(value, "evidence value")
            _require_int(pressure, "pressure value")
            if pressure < 0:
                raise ValueError("pressure values must be nonnegative")
            bit = 1 << entry
            opposition = -value if table & bit else value
            updated = max(0, pressure + opposition)
            if updated >= threshold:
                flip |= bit
                updated = 0
            next_pressures.append(updated)
        if flip:
            replacements[index] = table ^ flip
        pressures.append(tuple(next_pressures))

    next_pressures = tuple(pressures)
    if not replacements and next_pressures == state.pressures:
        return state
    candidate = replace_tables(program, replacements) if replacements else program
    return OptimizerState(candidate, next_pressures)


def accept_update(
    state: OptimizerState,
    candidate: OptimizerState,
    current_loss: int,
    candidate_loss: int,
    *,
    unconditional: bool = False,
) -> tuple[OptimizerState, bool]:
    """Commit or reject both pressures and executable parameters together."""
    accepted = unconditional or candidate_loss <= current_loss
    return (candidate if accepted else state), accepted
