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
