"""Remove common one- and zero-votes from each count vector."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ZoomNormTrace:
    """Normalized counts and one attainable mass per example."""

    counts: np.ndarray
    mass: np.ndarray


def zoom_norm(counts):
    """Normalize nonnegative integer counts along the last axis.

    The input mass is unnecessary because common votes cancel from both sides.
    """
    counts = np.asarray(counts)
    if counts.ndim == 0 or counts.shape[-1] == 0 or counts.dtype.kind not in "iu":
        raise ValueError("ZoomNorm requires a nonempty integer count axis")

    lower = counts.min(axis=-1, keepdims=True)
    upper = counts.max(axis=-1, keepdims=True)
    if counts.dtype.kind == "i" and np.any(lower < 0):
        raise ValueError("ZoomNorm requires nonnegative counts")

    dtype = np.uint64 if counts.dtype.kind == "u" and counts.itemsize == 8 else np.int64
    mass = np.subtract(upper, lower, dtype=dtype)
    if counts.itemsize == 8 and np.any(mass > np.iinfo(dtype).max - 2):
        raise OverflowError("ZoomNorm mass exceeds the output integer range")
    mass += 2
    normalized = np.subtract(counts, lower, dtype=dtype)
    normalized += 1
    return ZoomNormTrace(normalized, mass.squeeze(axis=-1))


def zoom_norm_backward(trace, count_utility, mass_utility):
    """Backpropagate count and mass utilities, splitting extrema credit across ties."""
    count_utility = np.asarray(count_utility)
    mass_utility = np.asarray(mass_utility)
    if count_utility.shape != trace.counts.shape or mass_utility.shape != trace.mass.shape:
        raise ValueError("ZoomNorm requires one count utility per count and one mass utility per example")

    dtype = np.result_type(count_utility, mass_utility, np.float32)
    mass = trace.mass[..., None]
    # Forward normalization places the minima at 1 and the maxima at mass - 1.
    lower = trace.counts == 1
    upper = trace.counts == mass - 1
    # On a uniform row, both extrema masks coincide and their mass terms cancel.
    mass_credit = np.where(mass > 2, mass_utility[..., None], 0).astype(dtype, copy=False)
    lower_share = np.divide(count_utility.sum(axis=-1, keepdims=True, dtype=dtype) + mass_credit,
                            lower.sum(axis=-1, keepdims=True), dtype=dtype)
    upper_share = np.divide(mass_credit, upper.sum(axis=-1, keepdims=True), dtype=dtype)
    credit = count_utility.astype(dtype, copy=True)
    np.subtract(credit, lower_share, out=credit, where=lower)
    np.add(credit, upper_share, out=credit, where=upper)
    return credit, np.zeros(trace.mass.shape, dtype=dtype)
