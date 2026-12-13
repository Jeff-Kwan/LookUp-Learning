"""Fixed-resolution LUT addressing and raw-count surrogate credit."""


def cq_indices(counts, mass, entries):
    """Return the unclipped address, including the exact upper endpoint."""
    import numpy as np

    if mass < 1 or entries < 1:
        raise ValueError("CQLUT requires positive mass and resolution")
    limit = np.iinfo(np.int64).max
    wide = counts.astype(np.int64 if mass * entries <= limit else object, copy=False)
    return ((wide * entries) // mass).astype(np.intp, copy=False)


def cq_surrogate(tables, counts, mass):
    """Central difference with radius 1% of the attainable count mass."""
    import numpy as np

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


def cq_sparse_bits(rng, shape):
    """Two Boolean entries per connection, with ten percent input dependence."""
    import numpy as np

    draw = rng.integers(20, size=shape, dtype=np.uint8)
    return np.stack(((draw < 9) | (draw == 18), (draw < 9) | (draw == 19)), axis=-1).astype(np.uint8)
