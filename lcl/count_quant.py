"""Fixed-resolution LUT addressing, directional credit, and surrogate credit."""

import numpy as np


ENTRIES = 16


def cq_indices(counts, mass, entries):
    """Return the unclipped address, including the exact upper endpoint."""
    if mass < 1 or entries < 1:
        raise ValueError("CQLUT requires positive mass and resolution")
    limit = np.iinfo(np.int64).max
    wide = counts.astype(np.int64 if mass * entries <= limit else object, copy=False)
    return ((wide * entries) // mass).astype(np.intp, copy=False)


def cq_read(tables, counts, mass):
    """Trace an attainable count, including the unclipped address for diagnostics."""
    entries = tables.shape[1]
    indices = cq_indices(counts, mass, entries) if mass else np.zeros(counts.shape, dtype=np.intp)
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


def cq_surrogate(tables, counts, mass):
    """Central difference with radius 1% of the attainable count mass."""
    entries = tables.shape[1]
    denominator = 100 * mass
    limit = np.iinfo(np.int64).max
    scaled = counts.astype(np.int64 if 101 * mass * entries <= limit else object,
                           copy=False) * 100

    def address(shifted):
        # Keep fractional counts through quantization, clipping to the endpoint bins.
        return np.clip(shifted * entries // denominator, 0, entries - 1).astype(np.intp, copy=False)

    rows = np.arange(tables.shape[0])
    difference = (tables[rows, address(scaled + mass)].astype(np.int8)
                  - tables[rows, address(scaled - mass)])
    return difference * np.float32(50 / mass), difference
