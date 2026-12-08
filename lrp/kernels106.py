"""NumPy kernels for ordinary dense Lookup–Count–Lookup receiver banks."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .dense import DenseReceiver


@dataclass(frozen=True)
class DenseBank:
    """Arrays belonging to one frozen forward trace, in example-major order."""

    sources: tuple[int, ...]
    inputs: np.ndarray
    u0: np.ndarray
    u1: np.ndarray
    tables: np.ndarray
    counts: np.ndarray
    outputs: np.ndarray
    d0: np.ndarray
    d1: np.ndarray


def unpack_words(words: Sequence[int], width: int) -> np.ndarray:
    """Read little-endian Python bit words into a contiguous word-by-bit array."""
    if width < 0:
        raise ValueError("bit width must be nonnegative")
    if any(word < 0 or word.bit_length() > width for word in words):
        raise ValueError("packed word exceeds the requested bit width")
    word_bytes = (width + 7) // 8
    buffer = b"".join(word.to_bytes(word_bytes, "little") for word in words)
    packed = np.frombuffer(buffer, dtype=np.uint8).reshape(len(words), word_bytes)
    return np.unpackbits(packed, axis=1, count=width, bitorder="little")


def unpack_columns(columns: Sequence[int], size: int) -> np.ndarray:
    """Read packed Boolean signals as contiguous examples by signals."""
    return np.ascontiguousarray(unpack_words(columns, size).T)


def pack_columns(matrix: np.ndarray) -> tuple[int, ...]:
    """Pack example-major Boolean signals, giving the first row bit zero."""
    bits = _bit_array(matrix, ndim=2)
    by_column = np.ascontiguousarray(np.packbits(bits, axis=0, bitorder="little").T)
    return tuple(int.from_bytes(row, "little") for row in by_column)


def _bit_array(array, *, ndim: int) -> np.ndarray:
    bits = np.asarray(array)
    if bits.ndim != ndim or bits.dtype.kind not in "bui" or _max_abs_integer(bits) > 1:
        raise ValueError("expected a Boolean array of the requested rank")
    if bits.dtype.kind == "i" and bits.size and int(bits.min()) < 0:
        raise ValueError("Boolean arrays must contain zero and one")
    return np.ascontiguousarray(bits, dtype=np.uint8)


def _max_abs_integer(array: np.ndarray) -> int:
    if not array.size:
        return 0
    return max(abs(int(array.min())), abs(int(array.max())))


def _int_dtype(bound: int):
    return np.int32 if bound <= np.iinfo(np.int32).max else np.int64


def exact_matmul(left, right, *, use_blas: bool = True) -> np.ndarray:
    """Contract integers without rounding, independent of reduction order.

    The maximum possible absolute partial sum is the contracted width times
    both operand maxima. A product and every partial sum are integers
    representable exactly in binary32 or binary64 when that bound fits its
    significand. Larger bounds use integer arithmetic, including Python
    integers when an int64 accumulator cannot prove safety.
    """
    left, right = np.asarray(left), np.asarray(right)
    if left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[0]:
        raise ValueError("matrix contractions require aligned two-dimensional operands")
    if left.dtype.kind not in "bui" or right.dtype.kind not in "bui":
        raise TypeError("exact matrix contractions require Boolean or integer operands")
    partial_bound = left.shape[1] * _max_abs_integer(left) * _max_abs_integer(right)
    if partial_bound == 0:
        return np.zeros((left.shape[0], right.shape[1]), dtype=np.int32)
    if use_blas and partial_bound <= 2**53:
        compute = np.float32 if partial_bound <= 2**24 else np.float64
        return (left.astype(compute, copy=False) @ right.astype(compute, copy=False)).astype(
            _int_dtype(partial_bound)
        )
    compute = _int_dtype(partial_bound) if partial_bound <= np.iinfo(np.int64).max else object
    return left.astype(compute, copy=False) @ right.astype(compute, copy=False)


def _checked_counts(counts, addresses: int) -> np.ndarray:
    values = np.asarray(counts)
    if values.ndim != 2 or values.dtype.kind not in "iu":
        raise ValueError("count addresses must be a two-dimensional integer array")
    if addresses < 1 or (values.size and (int(values.min()) < 0 or int(values.max()) >= addresses)):
        raise ValueError("count address is outside its activation table")
    return values


def adjacent(counts, tables) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate output and both shared adjacent-count differences."""
    table_bits = _bit_array(tables, ndim=2).view(np.int8)
    last = table_bits.shape[1] - 1
    address = _checked_counts(counts, last + 1).astype(np.intp, copy=False)
    if address.shape[1] != table_bits.shape[0]:
        raise ValueError("count and activation matrices must agree on receiver width")
    receiver = np.arange(address.shape[1])
    here = table_bits[receiver, address]
    above = table_bits[receiver, np.minimum(address + 1, last)]
    below = table_bits[receiver, np.maximum(address - 1, 0)]
    return here, above - here, here - below


def trace_bank(inputs, mixer, activation, *, method="float", counts=None, sources=None) -> DenseBank:
    """Evaluate a bank from contiguous executable bits and frozen input rows.

    The optional known counts support hybrid use with packed execution.
    """
    examples = _bit_array(inputs, ndim=2)
    words = _bit_array(mixer, ndim=3)
    tables = _bit_array(activation, ndim=2).view(np.int8)
    width, fan_in, unary_width = words.shape
    if unary_width != 2 or not width or not fan_in or examples.shape[1] != fan_in:
        raise ValueError("mixer must have one two-bit unary instruction per receiver and input")
    if tables.shape != (width, fan_in + 1):
        raise ValueError("activation must have one entry for every count")
    if method not in ("float", "integer"):
        raise ValueError("count method must be 'float' or 'integer'")
    sources = tuple(range(fan_in)) if sources is None else tuple(sources)
    if len(sources) != fan_in:
        raise ValueError("source identifiers must cover the input matrix columns")
    u0, u1 = words[:, :, 0], words[:, :, 1]
    if counts is None:
        coefficient = u1.astype(np.int8) - u0.astype(np.int8)
        counts = exact_matmul(examples, coefficient.T, use_blas=method == "float")
        counts += u0.sum(axis=1, dtype=counts.dtype)
    else:
        counts = _checked_counts(counts, fan_in + 1)
        if counts.shape != (examples.shape[0], width):
            raise ValueError("known counts must cover every example and receiver")
    here, d0, d1 = adjacent(counts, tables)
    return DenseBank(sources, examples, u0, u1, tables, counts, here, d0, d1)


def dense_bank(cells: Sequence[DenseReceiver], inputs, *, method="float", counts=None) -> DenseBank:
    """Build a frozen trace for ordinary receivers sharing fixed source order."""
    if not cells:
        raise ValueError("a bank must contain at least one receiver")
    sources = cells[0].sources
    if any(cell.sources != sources or cell.centered_offset is not None for cell in cells):
        raise ValueError("array banks require ordinary receivers with shared source order")
    mixer = unpack_words(tuple(cell.mixer for cell in cells), 2 * len(sources))
    activation = unpack_words(tuple(cell.activation for cell in cells), len(sources) + 1)
    return trace_bank(inputs, mixer.reshape(len(cells), len(sources), 2), activation,
                      method=method, counts=counts, sources=sources)


def _fitting_weights(weights, shape: tuple[int, int]) -> np.ndarray:
    array = np.asarray(weights)
    if array.shape != shape or array.dtype.kind not in "iuf":
        raise ValueError("fitting weights must be real numbers aligned with the trace")
    if array.dtype.kind == "f":
        if array.dtype != np.float32:
            array = array.astype(np.float64, copy=False)
        if not np.isfinite(array).all():
            raise ValueError("fitting weights must be finite")
    return array


def mixer_evidence(inputs, u0, u1, d0, d1, weights) -> np.ndarray:
    """Reduce signed entry evidence for both unary rows without a 3-D trace."""
    inputs, u0, u1, d0, d1 = map(np.asarray, (inputs, u0, u1, d0, d1))
    if inputs.ndim != 2 or d0.ndim != 2 or d1.shape != d0.shape or inputs.shape[0] != d0.shape[0]:
        raise ValueError("input and adjacent sensitivities must be example-major matrices")
    if u0.shape != (d0.shape[1], inputs.shape[1]) or u1.shape != u0.shape:
        raise ValueError("mixer bits must be receiver by input matrices")
    rho = _fitting_weights(weights, d0.shape)
    fixed = rho.dtype.kind != "f"
    if fixed:
        work_dtype = np.int64 if _max_abs_integer(rho) <= np.iinfo(np.int64).max else object
        rho = rho.astype(work_dtype, copy=False)
    joined = np.concatenate((rho * d0, rho * d1), axis=1)
    if not fixed:
        input_one = joined.T @ inputs.astype(rho.dtype, copy=False)
        totals = joined.sum(axis=0)
    elif joined.dtype.kind == "O":
        input_one = joined.T @ inputs.astype(object)
        totals = joined.sum(axis=0)
    else:
        input_one = exact_matmul(joined.T, inputs)
        bound = joined.shape[0] * _max_abs_integer(joined)
        dtype = _int_dtype(bound) if bound <= np.iinfo(np.int64).max else object
        totals = joined.sum(axis=0, dtype=dtype)
    input_zero0, input_zero1 = np.split(totals[:, None] - input_one, 2, axis=0)
    input_one0, input_one1 = np.split(input_one, 2, axis=0)
    return np.stack((np.where(u0, input_zero1, input_zero0), np.where(u1, input_one1, input_one0)), axis=2)


def activation_evidence(counts, weights, naddresses: int) -> np.ndarray:
    """Group fitting evidence by receiver and visited count address."""
    addresses = _checked_counts(counts, naddresses)
    rho = _fitting_weights(weights, addresses.shape)
    row_offsets = np.arange(addresses.shape[1], dtype=np.intp) * naddresses
    indices = addresses.astype(np.intp, copy=False) + row_offsets
    shape = (addresses.shape[1], naddresses)
    fixed = rho.dtype.kind != "f"
    bound = rho.shape[0] * _max_abs_integer(rho) if fixed else 0
    if rho.dtype == np.float32:
        result = np.zeros(shape, dtype=np.float32)
        np.add.at(result.ravel(), indices.ravel(), rho.ravel())
        return result
    if not fixed or bound <= 2**53:
        result = np.bincount(indices.ravel(), weights=rho.ravel(), minlength=shape[0] * shape[1]).reshape(shape)
        return result.astype(_int_dtype(bound), copy=False) if fixed else result
    dtype = np.int64 if bound <= np.iinfo(np.int64).max else object
    result = np.zeros(shape, dtype=dtype)
    np.add.at(result.ravel(), indices.ravel(), rho.astype(dtype, copy=False).ravel())
    return result
