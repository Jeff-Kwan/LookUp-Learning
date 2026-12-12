"""Surrogate mixer slopes for shallow receiving LUTs."""

from functools import lru_cache

import numpy as np

from .count_quant import count_quant
from .kernels import unpack_words


def _raw_activation(activation, fan_in, entries):
    addresses = count_quant(np.arange(fan_in + 1), fan_in, entries)
    return unpack_words((activation,), entries)[0, addresses]


@lru_cache(maxsize=2048)
def adaptive_count_slopes(activation: int, fan_in: int, entries: int) -> np.ndarray:
    """Return the surrogate slope at each raw count from zero to fan-in."""
    values = _raw_activation(activation, fan_in, entries)
    transitions = np.flatnonzero(values[:-1] != values[1:]) + 1
    edges = [0, *transitions, len(values)]
    slopes = np.zeros(len(values), dtype=np.float32)
    for first, stop in zip(edges[:-1], edges[1:], strict=True):
        width = stop - first
        half = width // 2
        # Cell boundaries lie half a count from the outer integer centers.
        # An integer at the exact region midpoint keeps its zero slope.
        slope = (2 * int(values[first]) - 1) / width
        if first > 0:
            slopes[first:first + half] = slope
        if stop < len(values):
            slopes[stop - half:stop] = -slope
    slopes.setflags(write=False)
    return slopes


@lru_cache(maxsize=2048)
def narrow_count_slopes(activation: int, fan_in: int, entries: int, radius: int = 2) -> np.ndarray:
    """Sum signed slopes on the raw counts within radius of each boundary."""
    if type(radius) is not int or radius < 1:
        raise ValueError("surrogate radius must be a positive integer")
    values = _raw_activation(activation, fan_in, entries)
    transitions = np.flatnonzero(values[:-1] != values[1:]) + 1
    slopes = np.zeros(len(values), dtype=np.float32)
    for threshold in map(int, transitions):
        change = int(values[threshold]) - int(values[threshold - 1])
        slopes[max(0, threshold - radius):threshold + radius] += .25 * change
    slopes.setflags(write=False)
    return slopes
