"""Trainable unary LUT sums with batched affine execution and moment credit."""

from functools import cached_property

import numpy as np

from .adaptation import addressed_evidence, linear_output_moments, step_bit_readiness, unary_visits
from .kernels import PackedUnaryCount, _bit_array, pack_words, unary_counts, unpack_words


def unary_weights(bits):
    return bits[..., 1].astype(np.int8) - bits[..., 0].astype(np.int8)


def affine_counts(inputs, bits, weights, bias):
    """Use cached FP32 coefficients where all partial sums are exact."""
    width = bits.shape[1]
    if inputs.shape[1] != width:
        raise ValueError("input width differs from the projection")
    if width <= 2**24:
        return (inputs.astype(np.float32, copy=False) @ weights.T).astype(np.int64) + bias
    return unary_counts(inputs, bits[..., 0], bits[..., 1])


def directional_input_wish(inputs, weights, abs_weights, plus, minus):
    """Sum the exact local 0-to-1 interventions without an edge tensor."""
    half = np.float32(.5)
    oriented = np.float32(1) - np.float32(2) * inputs
    return ((half * (plus + minus)) @ weights
            + oriented * ((half * (plus - minus)) @ abs_weights))


class UnaryCount:
    """Independent two-bit LUTs, stored as (outputs, inputs, address).

    Integer affine coefficients are derived from the Boolean parameters, never
    trained separately. Utility arrays are example-major. Moment arrays use
    the existing power-of-two scaled representation to preserve small signals;
    those scales cancel in RMS normalization.
    """

    def __init__(self, bits):
        self.bits = _bit_array(bits, ndim=3)
        if self.bits.shape[-1] != 2 or not all(self.bits.shape[:2]):
            raise ValueError("UnaryCount requires nonempty two-entry unary LUTs")

    @classmethod
    def sparse(cls, rng, shape):
        """Initialize ten percent of connections to input-dependent LUTs."""
        draw = rng.integers(20, size=shape, dtype=np.uint8)
        zero = (draw < 9) | (draw == 18)
        one = (draw < 9) | (draw == 19)
        return cls(np.stack((zero, one), axis=-1))

    @property
    def weights(self):
        return unary_weights(self.bits)

    @property
    def bias(self):
        return self.bits[..., 0].sum(axis=1, dtype=np.int64)

    def _inputs(self, inputs):
        inputs = _bit_array(inputs, ndim=2)
        if inputs.shape[1] != self.bits.shape[1]:
            raise ValueError("UnaryCount input width differs from its LUTs")
        return inputs

    def _utility(self, utility):
        utility = np.asarray(utility, dtype=np.float32)
        if (utility.ndim != 2 or utility.shape[1] != self.bits.shape[0]
                or not np.isfinite(utility).all()):
            raise ValueError("UnaryCount requires finite example-major output utilities")
        return utility

    def forward(self, inputs):
        """Return exact integer counts X W.T + b, with no vote complement."""
        return unary_counts(self._inputs(inputs), self.bits[..., 0], self.bits[..., 1]).astype(np.int64, copy=False)

    def backward(self, utility):
        """Propagate Boolean input wishes G W, using the current frozen LUTs."""
        return self._utility(utility) @ self.weights.astype(np.float32)

    def moments(self, inputs, utility):
        """Return complete addressed first/second moments via matrix reductions."""
        inputs, utility = self._inputs(inputs), self._utility(utility)
        if len(inputs) != len(utility):
            raise ValueError("UnaryCount inputs and utilities must share a batch")
        if not len(inputs):
            raise ValueError("UnaryCount evidence requires a nonempty batch")
        return linear_output_moments(inputs, utility)

    def normalized_evidence(self, inputs, moments):
        """Apply flip signs and visit-normalized RMS, without batch edge tensors."""
        inputs = self._inputs(inputs)
        return addressed_evidence(self.bits, moments, unary_visits(inputs))

    def apply_evidence(self, readiness, evidence, *, threshold, decay_factor=1.):
        """Apply the existing accumulator, deterministic flips, and reset policy.

        All flips use the same frozen parameter state. Return new readiness and
        the flip mask; the LUT bits are updated in this projection.
        """
        if np.shape(readiness) != self.bits.shape or np.shape(evidence) != self.bits.shape:
            raise ValueError("UnaryCount readiness and evidence must match its LUTs")
        updated, flips = step_bit_readiness(
            readiness, evidence, threshold=threshold, decay_factor=decay_factor)
        self.bits = self.bits ^ flips
        return updated, flips

    def to_payload(self):
        inputs = self.bits.shape[1]
        return dict(inputs=inputs, words=pack_words(self.bits.reshape(-1, 2 * inputs)))

    @classmethod
    def from_payload(cls, payload):
        inputs = payload["inputs"]
        return cls(unpack_words(payload["words"], 2 * inputs).reshape(-1, inputs, 2))


class CompiledUnaryCount:
    """Cached affine and packed execution of an embedding between updates."""

    def __init__(self, projection):
        self.bits = projection.bits
        self.weights = projection.weights.astype(np.float32)
        self.bias = projection.bias

    @cached_property
    def abs_weights(self):
        return np.abs(self.weights)

    @cached_property
    def packed(self):
        return PackedUnaryCount(self.bits[..., 0], self.bits[..., 1])

    def __call__(self, inputs, *, packed=False):
        if packed:
            if inputs.shape[1] != self.bits.shape[1]:
                raise ValueError("input width differs from the embedding")
            counts = self.packed(inputs)
        else:
            counts = affine_counts(inputs, self.bits, self.weights, self.bias)
        return counts.astype(np.int64, copy=False)
