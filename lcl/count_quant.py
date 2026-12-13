"""Fixed-resolution LUT addressing, directional credit, and surrogate credit."""

from fractions import Fraction
from functools import lru_cache

import numpy as np


ENTRIES = 16
DEFAULT_SURROGATE_RADIUS = .01


def cq_indices(counts, mass, entries):
    """Return the unclipped address, including the exact upper endpoint."""
    batched = isinstance(mass, np.ndarray)
    if (np.any(mass < 1) if batched else mass < 1) or entries < 1:
        raise ValueError("CQLUT requires positive mass and resolution")
    limit = np.iinfo(np.int64).max
    largest = int(mass.max(initial=0)) if batched else mass
    wide = counts.astype(np.int64 if largest * entries <= limit else object, copy=False)
    if batched:
        mass = mass[..., None].astype(wide.dtype, copy=False)
    return ((wide * entries) // mass).astype(np.intp, copy=False)


def cq_read(tables, counts, mass):
    """Trace an attainable count, including the unclipped address for diagnostics."""
    entries = tables.shape[1]
    if isinstance(mass, np.ndarray):
        indices = cq_indices(counts, mass, entries)
    elif not mass:
        indices = np.zeros(counts.shape, dtype=np.intp)
    elif _can_lookup(counts, mass):
        indices = _count_addresses(mass, entries)[0][counts]
    else:
        indices = cq_indices(counts, mass, entries)
    addresses = np.minimum(indices, entries - 1)
    return indices, addresses, tables[np.arange(len(tables)), addresses]


def cq_addresses(counts, mass, entries):
    """Quantize integer counts, clipping probes and mapping zero mass to bin 0."""
    if mass < 0 or entries < 1:
        raise ValueError("CQLUT requires nonnegative mass and positive resolution")
    if mass == 0:
        return np.zeros(counts.shape, dtype=np.intp)
    return np.clip(cq_indices(counts, mass, entries), 0, entries - 1)


def cq_values(tables, counts, mass):
    return tables[np.arange(len(tables)), cq_addresses(counts, mass, tables.shape[1])]


def cq_directional(tables, counts, mass, outputs, wish):
    """Exact one-count gains, both oriented toward increasing the count."""
    if not mass:
        return np.zeros_like(wish, dtype=np.float32), np.zeros_like(wish, dtype=np.float32)
    counts = counts.astype(np.int64, copy=False)
    current = outputs.astype(np.int8)
    plus = cq_values(tables, counts + (counts < mass), mass).astype(np.int8) - current
    minus = current - cq_values(tables, counts - (counts > 0), mass)
    return np.asarray(wish, dtype=np.float32) * plus, np.asarray(wish, dtype=np.float32) * minus


@lru_cache(maxsize=32)
def _radius_fraction(radius):
    return Fraction(str(radius)).as_integer_ratio()


def _surrogate_addresses(counts, mass, entries, radius):
    numerator, denominator = _radius_fraction(radius)
    limit = np.iinfo(np.int64).max
    largest = int(mass.max(initial=0)) if isinstance(mass, np.ndarray) else mass
    scaled = counts.astype(np.int64 if (numerator + denominator) * largest * entries <= limit else object,
                           copy=False) * denominator
    if isinstance(mass, np.ndarray):
        mass = mass[..., None].astype(scaled.dtype, copy=False)
    offset = numerator * mass
    mass_scaled = denominator * mass

    def address(shifted):
        # Keep fractional counts through quantization, clipping to the endpoint bins.
        return np.clip(shifted * entries // mass_scaled, 0, entries - 1).astype(np.intp, copy=False)

    return address(scaled + offset), address(scaled - offset)


def _can_lookup(counts, mass):
    return (0 < mass <= 8192 and counts.dtype.kind in "iu"
            and (not counts.size or (counts.min() >= 0 and counts.max() <= mass)))


@lru_cache(maxsize=32)
def _count_addresses(mass, entries, radius=DEFAULT_SURROGATE_RADIUS):
    # Addresses depend on mass and resolution. Trainable table bits stay live.
    counts = np.arange(mass + 1, dtype=np.int64)
    # One flat index identifies the pair of probe addresses.
    positive, negative = _surrogate_addresses(counts, mass, entries, radius)
    result = cq_indices(counts, mass, entries), positive * entries + negative
    for addresses in result:
        addresses.setflags(write=False)
    return result


def cq_surrogate(tables, counts, mass, radius=DEFAULT_SURROGATE_RADIUS):
    """Central difference with radius expressed as a fraction of attainable mass."""
    entries = tables.shape[1]
    rows = np.arange(tables.shape[0])
    if not isinstance(mass, np.ndarray) and 0 < entries <= ENTRIES and _can_lookup(counts, mass):
        _, pairs = _count_addresses(mass, entries, radius)
        differences = tables[:, :, None].astype(np.int8) - tables[:, None, :]
        difference = differences.reshape(len(tables), entries * entries)[rows, pairs[counts]]
    else:
        upper, lower = _surrogate_addresses(counts, mass, entries, radius)
        difference = tables[rows, upper].astype(np.int8) - tables[rows, lower]
    inverse_span = .5 / radius
    scale = ((np.float32(inverse_span) / mass.astype(np.float32))[..., None]
             if isinstance(mass, np.ndarray) else np.float32(inverse_span / mass))
    return difference * scale, difference
