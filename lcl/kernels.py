"""NumPy kernels for ordinary dense Lookup–Count–Lookup receiver banks."""

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from .count_quant import count_quant


@dataclass(frozen=True)
class DenseBank:
    """Arrays belonging to one frozen forward trace, in example-major order."""

    inputs: np.ndarray
    u0: np.ndarray
    u1: np.ndarray
    counts: np.ndarray
    outputs: np.ndarray
    d0: np.ndarray
    d1: np.ndarray
    normalized_addresses: np.ndarray | None = field(default=None, kw_only=True)

    @property
    def addresses(self):
        return self.counts if self.normalized_addresses is None else self.normalized_addresses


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


def exact_matmul(left, right) -> np.ndarray:
    """Contract integers without rounding, independent of reduction order.

    The maximum possible absolute partial sum is the contracted width times
    both operand maxima. A product and every partial sum are integers
    representable exactly in binary32 when that bound fits its significand.
    Larger bounds use integer arithmetic, including Python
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
    if partial_bound <= 2**24:
        return (left.astype(np.float32, copy=False) @ right.astype(np.float32, copy=False)).astype(np.int32)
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


def unary_counts(examples, zero, one, *, integer_only=False):
    """Count unary LUT contributions without materializing example-by-entry votes."""
    if integer_only:
        return _packed_unary_counts(examples, zero, one)
    coefficients = one.astype(np.int8) - zero.astype(np.int8)
    counts = exact_matmul(examples, coefficients.T)
    return counts + zero.sum(axis=1, dtype=counts.dtype)


class PackedUnaryCount:
    """Packed activity, negation and constant-one tables for immutable LUTs."""

    def __init__(self, zero, one):
        self.inputs = zero.shape[1]
        self.padding = (-((self.inputs + 7) // 8)) % 8
        self.negation = self._pack(zero)
        self.activity = self._pack(zero ^ one)
        self.constant = (zero & one).sum(axis=1, dtype=_int_dtype(self.inputs))

    def _pack(self, bits):
        packed = np.packbits(bits, axis=1)
        if self.padding:
            packed = np.pad(packed, ((0, 0), (0, self.padding)))
        if hasattr(np, "bitwise_count"):
            return packed.view(np.uint64)
        return packed

    def __call__(self, examples):
        dtype = self.constant.dtype
        result = np.empty((len(examples), len(self.constant)), dtype=dtype)
        if not self.inputs:
            result.fill(0)
            return result
        packed = self._pack(examples)
        if hasattr(np, "bitwise_count"):
            count_bits = np.bitwise_count
        else:
            table = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(axis=1, dtype=np.uint8)
            count_bits = table.__getitem__
        for start in range(0, len(self.constant), 64):
            columns = slice(start, start + 64)
            selected = packed[:, None, :] ^ self.negation[None, columns, :]
            selected &= self.activity[None, columns, :]
            result[:, columns] = count_bits(selected).sum(axis=-1, dtype=dtype) + self.constant[columns]
        return result


def _packed_unary_counts(examples, zero, one):
    return PackedUnaryCount(zero, one)(examples)


def trace_bank(inputs, mixer, activation, *, normalized=False, integer_only=False) -> DenseBank:
    """Evaluate a bank from contiguous executable bits and frozen input rows."""
    examples = _bit_array(inputs, ndim=2)
    words = _bit_array(mixer, ndim=3)
    tables = _bit_array(activation, ndim=2).view(np.int8)
    width, fan_in, unary_width = words.shape
    if unary_width != 2 or not width or not fan_in or examples.shape[1] != fan_in:
        raise ValueError("mixer must have one two-bit unary instruction per receiver and input")
    if tables.shape[0] != width or (not normalized and tables.shape[1] != fan_in + 1):
        raise ValueError("activation must have one entry for every count")
    u0, u1 = words[:, :, 0], words[:, :, 1]
    # Share the trainable Unary–Count forward; retain explicit packed execution.
    from .unary_count import UnaryCount
    counts = (unary_counts(examples, u0, u1, integer_only=True) if integer_only
              else UnaryCount(words).forward(examples))
    if normalized:
        entries = tables.shape[1]
        addresses = count_quant(counts, fan_in, entries)
        receivers = np.arange(width)
        here = tables[receivers, addresses]
        above = tables[receivers, count_quant(np.minimum(counts + 1, fan_in), fan_in, entries)]
        below = tables[receivers, count_quant(np.maximum(counts - 1, 0), fan_in, entries)]
        return DenseBank(examples, u0, u1, counts, here, above - here, here - below,
                         normalized_addresses=addresses)
    here, d0, d1 = adjacent(counts, tables)
    return DenseBank(examples, u0, u1, counts, here, d0, d1)


def _fitting_weights(weights, shape: tuple[int, int]) -> np.ndarray:
    array = np.asarray(weights, dtype=np.float32)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError("fitting weights must be finite and aligned with the trace")
    return array


def mixer_evidence(inputs, u0, u1, d0, d1, weights) -> np.ndarray:
    """Reduce signed entry evidence for both unary rows without a 3-D trace."""
    inputs, u0, u1, d0, d1 = map(np.asarray, (inputs, u0, u1, d0, d1))
    if inputs.ndim != 2 or d0.ndim != 2 or d1.shape != d0.shape or inputs.shape[0] != d0.shape[0]:
        raise ValueError("input and adjacent sensitivities must be example-major matrices")
    if u0.shape != (d0.shape[1], inputs.shape[1]) or u1.shape != u0.shape:
        raise ValueError("mixer bits must be receiver by input matrices")
    rho = _fitting_weights(weights, d0.shape)
    joined = np.concatenate((rho * d0, rho * d1), axis=1)
    input_one = joined.T @ inputs.astype(np.float32, copy=False)
    totals = joined.sum(axis=0)
    input_zero0, input_zero1 = np.split(totals[:, None] - input_one, 2, axis=0)
    input_one0, input_one1 = np.split(input_one, 2, axis=0)
    return np.stack((np.where(u0, input_zero1, input_zero0), np.where(u1, input_one1, input_one0)), axis=2)


def _address_indices(counts, weights, naddresses):
    addresses = _checked_counts(counts, naddresses)
    fitting = _fitting_weights(weights, addresses.shape)
    row_offsets = np.arange(addresses.shape[1], dtype=np.intp) * naddresses
    return addresses.astype(np.intp, copy=False) + row_offsets, fitting


def _group_addresses(indices, evidence, naddresses):
    result = np.zeros((indices.shape[1], naddresses), dtype=np.float32)
    np.add.at(result.ravel(), indices.ravel(), evidence.ravel())
    return result


def activation_evidence(counts, weights, naddresses: int) -> np.ndarray:
    """Group FP32 fitting evidence by receiver and visited count address."""
    indices, fitting = _address_indices(counts, weights, naddresses)
    return _group_addresses(indices, fitting, naddresses)


def activation_moments(counts, weights, naddresses: int) -> tuple[np.ndarray, np.ndarray]:
    """Group the sum of wishes and the sum of example-wise squared wishes."""
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        indices, fitting = _address_indices(counts, weights, naddresses)
        first = _group_addresses(indices, fitting, naddresses)
        second = _group_addresses(indices, np.square(fitting), naddresses)
    return first, second


def unary_address_reduce(inputs, cases):
    """Reduce example × channel cases at the two visited unary addresses.

    The result axes are case, channel, input, and address. Each address
    is reduced directly so the complement is not obtained by subtraction.
    """
    features = np.asarray(inputs, dtype=np.float32)
    visitation = np.concatenate((np.float32(1) - features, features), axis=1)
    values = np.concatenate(cases, axis=1).T @ visitation
    return values.reshape(len(cases), cases[0].shape[1], 2, features.shape[1]).transpose(0, 1, 3, 2)
