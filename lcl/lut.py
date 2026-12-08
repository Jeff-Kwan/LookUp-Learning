"""Scalar and packed execution for Boolean LUTs of arity one through six."""

from collections.abc import Sequence

from .bitvectors import _require_bit, _require_int, _validate_full_mask, _validate_signal


def _validate_arity(arity: int) -> None:
    if not 1 <= arity <= 6:
        raise ValueError("a LUT must have arity 1 through 6")


def _validate_table(table: int, arity: int = 3) -> None:
    _require_int(table, "table")
    if table < 0 or table.bit_length() > 1 << arity:
        raise ValueError(f"table must fit in {1 << arity} bits")


def eval_lut_scalar_variable(table: int, inputs: Sequence[int]) -> int:
    """Evaluate Boolean inputs with the first input as the least significant index bit."""
    _validate_arity(len(inputs))
    _validate_table(table, len(inputs))
    index = 0
    for slot, value in enumerate(inputs):
        _require_bit(value, "input")
        index |= value << slot
    return (table >> index) & 1


def eval_lut_scalar(table: int, a: int, b: int, c: int) -> int:
    """Return the truth-table bit indexed by a + 2*b + 4*c."""
    _validate_table(table)
    _require_bit(a, "a")
    _require_bit(b, "b")
    _require_bit(c, "c")
    index = a | (b << 1) | (c << 2)
    return (table >> index) & 1


def _validate_lut_inputs(a: int, b: int, c: int, full_mask: int) -> None:
    _validate_full_mask(full_mask)
    _validate_signal(a, full_mask, "a")
    _validate_signal(b, full_mask, "b")
    _validate_signal(c, full_mask, "c")


def _pattern_masks(a: int, b: int, c: int, full_mask: int) -> tuple[int, ...]:
    a_masks = (a ^ full_mask, a)
    b_masks = (b ^ full_mask, b)
    c_masks = (c ^ full_mask, c)
    return tuple(
        a_mask & b_mask & c_mask
        for c_mask in c_masks
        for b_mask in b_masks
        for a_mask in a_masks
    )


def _eval_lut(table: int, a: int, b: int, c: int, full_mask: int) -> int:
    output = 0
    for index, matches in enumerate(_pattern_masks(a, b, c, full_mask)):
        if (table >> index) & 1:
            output |= matches
    return output


def eval_lut(table: int, a: int, b: int, c: int, full_mask: int) -> int:
    """Evaluate a LUT on three packed signals bounded by full_mask."""
    _validate_table(table)
    _validate_lut_inputs(a, b, c, full_mask)
    return _eval_lut(table, a, b, c, full_mask)


def _pattern_masks_variable(inputs: Sequence[int], full_mask: int) -> tuple[int, ...]:
    """Partition examples by little-endian input pattern."""
    if len(inputs) == 3:
        return _pattern_masks(*inputs, full_mask)
    masks = (full_mask,)
    for signal in inputs:
        if not signal:
            masks += (0,) * len(masks)
        elif signal == full_mask:
            masks = (0,) * len(masks) + masks
        else:
            zero = full_mask ^ signal
            masks = tuple(mask & zero for mask in masks) + tuple(mask & signal for mask in masks)
    return masks


def _eval_lut_variable(table: int, inputs: Sequence[int], full_mask: int) -> int:
    if not table:
        return 0
    arity = len(inputs)
    if table == (1 << (1 << arity)) - 1:
        return full_mask
    if arity == 3:
        return _eval_lut(table, *inputs, full_mask)
    if arity == 1:
        return inputs[0] if table == 2 else inputs[0] ^ full_mask
    if arity == 2:
        output = 0
        for index, matches in enumerate(_pattern_masks_variable(inputs, full_mask)):
            if (table >> index) & 1:
                output |= matches
        return output

    # The high input bit selects two smaller LUTs over the same preceding slots.
    rest, select = inputs[:-1], inputs[-1]
    split = 1 << (arity - 1)
    low_table, high_table = table & ((1 << split) - 1), table >> split
    if not select:
        return _eval_lut_variable(low_table, rest, full_mask)
    if select == full_mask:
        return _eval_lut_variable(high_table, rest, full_mask)
    low = _eval_lut_variable(low_table, rest, full_mask)
    if low_table == high_table:
        return low
    high = _eval_lut_variable(high_table, rest, full_mask)
    return low ^ ((low ^ high) & select)


def eval_lut_variable(table: int, packed_inputs: Sequence[int], full_mask: int) -> int:
    """Evaluate a LUT on packed inputs bounded by full_mask."""
    arity = len(packed_inputs)
    _validate_arity(arity)
    _validate_table(table, arity)
    _validate_full_mask(full_mask)
    for signal in packed_inputs:
        _validate_signal(signal, full_mask, "input signal")
    return _eval_lut_variable(table, packed_inputs, full_mask)
