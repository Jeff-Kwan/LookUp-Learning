"""Integer affine, packed counting, and grouped evidence kernels."""

from collections.abc import Sequence

import numpy as np


def pack_words(bits):
    """Pack rows into little-endian Python bit words."""
    return tuple(int.from_bytes(row, "little") for row in np.packbits(bits, axis=1, bitorder="little"))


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


def unary_counts(examples, zero, one, *, integer_only=False):
    """Count unary LUT contributions without materializing example-by-entry votes."""
    if integer_only:
        return PackedUnaryCount(zero, one)(examples)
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


def address_indices(counts, entries):
    """Map receiver addresses into the flat grouped accumulator."""
    addresses = _checked_counts(counts, entries)
    return addresses.astype(np.intp, copy=False) + entries * np.arange(addresses.shape[1], dtype=np.intp)


def group_addresses(indices, evidence, entries):
    """Accumulate in example order with the original FP32 rounding."""
    result = np.zeros((indices.shape[1], entries), dtype=np.float32)
    np.add.at(result.ravel(), indices.ravel(), evidence.ravel())
    return result


def unary_address_reduce(inputs, cases):
    """Reduce example × channel cases at the two visited unary addresses.

    The result axes are case, channel, input, and address. Each address
    is reduced directly so the complement is not obtained by subtraction.
    """
    features = np.asarray(inputs, dtype=np.float32)
    visitation = np.concatenate((np.float32(1) - features, features), axis=1)
    values = np.concatenate(cases, axis=1).T @ visitation
    return values.reshape(len(cases), cases[0].shape[1], 2, features.shape[1]).transpose(0, 1, 3, 2)


def linear_reference_gains(utility, candidate_words, candidate_features, reference_words, reference_features):
    """Project actual vote differences at the observed receiver state pair."""
    shared_features = candidate_features is reference_features
    states = ((0, 0), (1, 1)) if shared_features else ((0, 0), (0, 1), (1, 0), (1, 1))
    differences = [((candidate_words >> candidate) & 1).astype(np.float32) - ((reference_words >> reference) & 1)
                   for reference, candidate in states]
    coefficients = np.stack(differences, axis=-1).reshape(utility.shape[1], -1)
    gains = (utility @ coefficients).reshape(*candidate_features.shape, len(states))
    addresses = candidate_features if shared_features else candidate_features + 2 * reference_features
    return np.take_along_axis(gains, addresses[..., None], axis=-1)[..., 0]
