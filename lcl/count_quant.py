"""Integer addressing for a fixed-resolution vote domain."""

from operator import index


def count_quant(count, fan_in: int, entries: int):
    """Map integer counts in [0, fan_in] to addresses in [0, entries - 1]."""
    fan_in, entries = index(fan_in), index(entries)
    if fan_in < 1 or entries < 1:
        raise ValueError("CountQuant requires positive fan-in and resolution")
    try:
        scalar = index(count)
    except TypeError:
        # NumPy is optional for the packed scalar executor.
        import numpy as np

        counts = np.asarray(count)
        if counts.dtype.kind not in "iu":
            raise TypeError("CountQuant requires integer counts")
        if entries == fan_in + 1:
            return counts
        dtype = np.int64 if fan_in * entries <= np.iinfo(np.int64).max else object
        counts = counts.astype(dtype, copy=False)
        if (entries & (entries - 1)) == 0:
            scaled = counts << (entries.bit_length() - 1)
        else:
            scaled = counts * entries
        if (fan_in & (fan_in - 1)) == 0:
            addresses = scaled >> (fan_in.bit_length() - 1)
        else:
            addresses = scaled // fan_in
        return np.minimum(entries - 1, addresses)
    return min(entries - 1, scalar * entries // fan_in)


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
