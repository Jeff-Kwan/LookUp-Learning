"""Exact popcount-based fitting for a single LUT with fixed inputs."""

from .bitvectors import _validate_signal, batch_mask
from .loss import _observed_bits
from .lut import _pattern_masks, _validate_lut_inputs, _validate_table


def fit_lut(
    a: int, b: int, c: int, w0: int, w1: int, existing_table: int, full_mask: int
) -> tuple[int, int]:
    """Return the optimal table and local Hamming error for disjoint label masks."""
    _validate_table(existing_table)
    _validate_lut_inputs(a, b, c, full_mask)
    _validate_signal(w0, full_mask, "w0")
    _validate_signal(w1, full_mask, "w1")
    if w0 & w1:
        raise ValueError("target masks w0 and w1 must be disjoint")

    table = existing_table
    error = 0
    for index, matches in enumerate(_pattern_masks(a, b, c, full_mask)):
        zeros = (matches & w0).bit_count()
        ones = (matches & w1).bit_count()
        entry = 1 << index
        if ones > zeros:
            table |= entry
        elif zeros > ones:
            table &= 0xFF ^ entry
        error += min(zeros, ones)
    return table, error


def fit_lut_target(
    a: int,
    b: int,
    c: int,
    target: int,
    existing_table: int,
    batch_size: int,
    observation_mask: int | None = None,
) -> tuple[int, int]:
    """Fit a LUT against a packed target, optionally on an observed subset."""
    full_mask = batch_mask(batch_size)
    _validate_signal(target, full_mask, "target")
    observed = _observed_bits(observation_mask, full_mask)
    w1 = target & observed
    w0 = observed ^ w1
    return fit_lut(a, b, c, w0, w1, existing_table, full_mask)
