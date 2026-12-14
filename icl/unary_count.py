"""Unary–Count execution, input wishes, and addressed bit evidence."""

from functools import cached_property

import numpy as np

from .adaptation import ScaledMoments, addressed_evidence, reduce_moments, zero_moments
from .kernels import PackedUnaryCount, unary_counts


def sparse_unary_bits(rng, shape):
    """Initialize ten percent of connections to input-dependent LUTs."""
    draw = rng.integers(20, size=shape, dtype=np.uint8)
    zero = (draw < 9) | (draw == 18)
    one = (draw < 9) | (draw == 19)
    return np.stack((zero, one), axis=-1).astype(np.uint8)


class UnaryCount:
    """Immutable unary LUTs with cached affine and packed execution coefficients."""

    def __init__(self, bits):
        self.bits = bits
        self.bits.setflags(write=False)

    @classmethod
    def initialize(cls, rng, inputs, outputs, *, sparse=False):
        shape = (outputs, inputs)
        bits = (sparse_unary_bits(rng, shape) if sparse else
                rng.integers(2, size=(*shape, 2), dtype=np.uint8))
        return cls(bits)

    @property
    def input_width(self):
        return self.bits.shape[1]

    @property
    def output_width(self):
        return self.bits.shape[0]

    @cached_property
    def weights(self):
        zero, one = self.bits[..., 0], self.bits[..., 1]
        return (one.astype(np.int8) - zero.astype(np.int8)).astype(np.float32)

    @cached_property
    def bias(self):
        return self.bits[..., 0].sum(axis=1, dtype=np.int64)

    @cached_property
    def packed(self):
        return PackedUnaryCount(self.bits[..., 0], self.bits[..., 1])

    @cached_property
    def words(self):
        return self.bits[..., 0] | (self.bits[..., 1] << 1)

    @cached_property
    def vote_change(self):
        zero, one = self.bits.sum(axis=0, dtype=np.int64).T
        return one - zero

    def forward(self, inputs, *, packed=False):
        if inputs.ndim != 2 or inputs.shape[1] != self.input_width:
            raise ValueError("input width differs from the Unary–Count layer")
        if packed:
            return self.packed(inputs).astype(np.int64, copy=False)
        if self.input_width <= 2**24:  # Every FP32 partial sum is exact.
            return (inputs.astype(np.float32, copy=False) @ self.weights.T).astype(np.int64) + self.bias
        return unary_counts(inputs, self.bits[..., 0], self.bits[..., 1])

    def backward(self, utility):
        return utility @ self.weights

    def evidence(self, inputs, utility):
        return self.addressed_evidence(inputs, complement_moments(inputs, utility))

    def addressed_evidence(self, inputs, moments):
        return addressed_evidence(self.bits, moments, unary_visits(inputs))


def unary_visits(features):
    ones = np.count_nonzero(features, axis=0)
    return np.stack((len(features) - ones, ones), axis=-1)


def complement_moments(features, utility):
    """Visited moments using two contractions and row-total complements."""
    if not utility.any():
        return zero_moments((utility.shape[1] * features.shape[1], 2))
    x = features.astype(np.float32, copy=False)

    def group(values, _columns):
        g = values[:, :, 0]
        g2 = np.square(g)
        reduced = np.concatenate((g, g2), axis=1).T @ x
        p1, q1 = np.split(reduced, 2, axis=0)
        qtotal = g2.sum(axis=0)[:, None]
        p0 = g.sum(axis=0)[:, None] - p1
        q0 = qtotal - q1
        # Recover sparse complements whose squared mass was lost to subtraction.
        near_zero = (qtotal > 0) & (q0 < qtotal * 1e-4)
        cols = np.flatnonzero(near_zero.any(axis=1))
        if len(cols):
            inverse = 1 - x
            p0[cols] = g[:, cols].T @ inverse
            q0[cols] = g2[:, cols].T @ inverse
        return np.stack((p0, p1), axis=-1), np.stack((q0, q1), axis=-1)

    result = reduce_moments(utility[..., None], group)
    return ScaledMoments(*(part.reshape(-1, 2) for part in (result.signed, result.squared, result.exponent)))
