"""Small complete Boolean datasets and deterministic example selection."""

from collections.abc import Callable, Iterable, Sequence

from .bitvectors import _require_bit, _require_int, batch_mask, pack

_MAX_TRUTH_TABLE_INPUTS = 16


def _truth_table_size(n_inputs: int) -> int:
    _require_int(n_inputs, "n_inputs")
    if not 0 <= n_inputs <= _MAX_TRUTH_TABLE_INPUTS:
        raise ValueError(f"complete truth tables require 0 to {_MAX_TRUTH_TABLE_INPUTS} inputs")
    return 1 << n_inputs


def truth_table_inputs(n_inputs: int) -> tuple[int, ...]:
    """Pack all 2**n_inputs assignments, with input i at bit i of the row index."""
    size = _truth_table_size(n_inputs)
    return tuple(pack((row >> index) & 1 for row in range(size)) for index in range(n_inputs))


def packed_targets(
    n_inputs: int, reference: Callable[..., int | Sequence[int]]
) -> tuple[int, ...]:
    """Evaluate reference(*bits) on every assignment and pack each output column."""
    size = _truth_table_size(n_inputs)
    columns: list[list[int]] = []
    for row in range(size):
        result = reference(*((row >> index) & 1 for index in range(n_inputs)))
        values = (result,) if isinstance(result, int) else tuple(result)
        if row == 0:
            columns = [[] for _ in values]
        if len(values) != len(columns):
            raise ValueError("reference must return the same number of outputs for every assignment")
        for column, bit in zip(columns, values, strict=True):
            _require_bit(bit, "reference output")
            column.append(bit)
    return tuple(pack(column) for column in columns)


def observation_mask(batch_size: int, indices: Iterable[int]) -> int:
    """Select example indices deterministically, allowing repeats and an empty selection."""
    _require_int(batch_size, "batch_size")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    mask = 0
    for index in indices:
        _require_int(index, "example index")
        if not 0 <= index < batch_size:
            raise ValueError(f"example index {index} is outside the batch")
        mask |= 1 << index
    return mask
