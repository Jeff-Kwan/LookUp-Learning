"""Trainable unary LUT sums with batched affine execution and moment credit."""

import numpy as np

from .kernels import _bit_array, unary_counts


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

    @property
    def weights(self):
        return self.bits[..., 1].astype(np.int8) - self.bits[..., 0].astype(np.int8)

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
        from .adaptation import linear_output_moments

        inputs, utility = self._inputs(inputs), self._utility(utility)
        if len(inputs) != len(utility):
            raise ValueError("UnaryCount inputs and utilities must share a batch")
        if not len(inputs):
            raise ValueError("UnaryCount evidence requires a nonempty batch")
        return linear_output_moments(inputs, utility)

    def normalized_evidence(self, inputs, moments):
        """Apply flip signs and visit-normalized RMS, without batch edge tensors."""
        inputs = self._inputs(inputs)
        ones = inputs.sum(axis=0)
        visits = np.stack((len(inputs) - ones, ones), axis=-1).astype(np.float32)
        signed = (1 - 2 * self.bits.astype(np.int8)) * moments.signed.reshape(self.bits.shape)
        scale = np.sqrt(moments.squared.reshape(self.bits.shape) * visits)
        return np.divide(signed, scale, out=np.zeros_like(signed), where=scale > 0)

    def apply_evidence(self, readiness, evidence, *, threshold, decay_factor=1., tanh_scale=None):
        """Apply the existing accumulator, deterministic flips, and reset policy.

        All flips use the same frozen parameter state. Return new readiness and
        the flip mask; the LUT bits are updated in this projection.
        """
        from .constructive_scale import accumulate_evidence

        if np.shape(readiness) != self.bits.shape or np.shape(evidence) != self.bits.shape:
            raise ValueError("UnaryCount readiness and evidence must match its LUTs")
        updated = accumulate_evidence(readiness, evidence, decay_factor, tanh_scale=tanh_scale)
        flips = updated >= threshold
        self.bits = self.bits ^ flips
        return np.where(flips, np.float32(0), updated), flips
