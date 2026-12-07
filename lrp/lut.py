"""Scalar and packed execution for arbitrary three-input LUTs."""

from .bitvectors import _require_bit, _require_int, _validate_full_mask, _validate_signal


def _validate_table(table: int) -> None:
    _require_int(table, "table")
    if not 0 <= table <= 0xFF:
        raise ValueError("table must be between 0 and 255")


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
