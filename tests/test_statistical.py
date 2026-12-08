"""Check example-level receiving moments and their provisional transition."""

import json
import unittest

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("statistical evidence checks require NumPy") from None

from lcl.inertia import fit_dense
from lcl.kernels import activation_evidence, activation_moments, mixer_evidence, trace_bank
from lcl.statistical import StatisticalState, fit_statistical


def _stream(counts, wishes, splits, *, scale=1):
    state = StatisticalState.zeros((counts.shape[1], int(counts.max()) + 1))
    for batch, weights in zip(np.split(counts, splits), np.split(wishes, splits), strict=True):
        first, second = activation_moments(batch, weights * np.float32(scale), state.signed.shape[1])
        state = state.accumulate(first, second)
    return state


class StatisticalEvidenceTests(unittest.TestCase):
    def test_address_grouping_uses_the_sum_of_example_squares(self):
        counts = np.array([[0, 0], [2, 1], [0, 1], [0, 2], [2, 2]])
        wishes = np.array([[1, -2], [0.25, -0.5], [-1, 1.5], [2, 0], [0.5, -0.25]], dtype=np.float32)
        first, second = activation_moments(counts, wishes, 3)
        np.testing.assert_array_equal(first, [[2, 0, 0.75], [-2, 1, -0.25]])
        np.testing.assert_array_equal(second, [[6, 0, 0.3125], [4, 2.5, 0.0625]])
        np.testing.assert_array_equal(first, activation_evidence(counts, wishes, 3))
        self.assertEqual(first.dtype, np.float32)
        self.assertEqual(second.dtype, np.float32)

    def test_repartitioning_does_not_reset_negative_or_cancelling_evidence(self):
        counts = np.array([[0, 0], [1, 1], [1, 1], [0, 1], [0, 1], [1, 0]])
        wishes = np.array([[-3, -2], [2, -4], [0.25, 2], [1, 0], [2, 4], [-1, 0]], dtype=np.float32)
        whole = _stream(counts, wishes, ())
        for splits in ([1], [1, 3], [2, 4, 5], list(range(1, len(counts)))):
            with self.subTest(splits=splits):
                current = _stream(counts, wishes, splits)
                np.testing.assert_array_equal(whole.signed, current.signed)
                np.testing.assert_array_equal(whole.squared, current.squared)
                np.testing.assert_array_equal(whole.support(), current.support())
        self.assertEqual(whole.signed[0, 0], 0)
        self.assertEqual(whole.squared[0, 0], 14)
        self.assertEqual(whole.signed[1, 0], -2)

    def test_uniform_positive_rescaling_preserves_signed_support(self):
        rng = np.random.default_rng(121)
        counts = rng.integers(0, 9, (43, 3))
        wishes = rng.normal(size=counts.shape).astype(np.float32)
        whole = _stream(counts, wishes, [])
        for scale in (0.00390625, 0.31, 4):
            with self.subTest(scale=scale):
                current = _stream(counts, wishes, [1, 9, 23, 25], scale=scale)
                np.testing.assert_allclose(current.signed / scale, whole.signed, atol=1e-6)
                np.testing.assert_allclose(current.squared / scale**2, whole.squared, atol=2e-6, rtol=2e-6)
                np.testing.assert_allclose(current.support(), whole.support(), atol=5e-7)

    def test_zero_evidence_does_not_commit_and_only_live_edits_reset(self):
        prior = StatisticalState([[3, 4, -2]], [[3, 4, 4]])
        bits = np.array([[True, False, False]])
        fitted = fit_statistical(bits, [[-1, 0, -1]], [[1, 0, 1]], prior)
        np.testing.assert_array_equal(fitted.support[:, :2], [[2, 2]])
        np.testing.assert_array_equal(fitted.accepted, [[True, False, False]])
        np.testing.assert_array_equal(fitted.bits, [[False, False, False]])
        np.testing.assert_array_equal(fitted.state.signed, [[0, 4, -3]])
        np.testing.assert_array_equal(fitted.state.squared, [[0, 4, 5]])
        np.testing.assert_array_equal(prior.signed, [[3, 4, -2]])
        untouched = fitted.state.accumulate([[0, 0, 0]], [[0, 0, 0]])
        np.testing.assert_array_equal(untouched.signed, fitted.state.signed)
        np.testing.assert_array_equal(untouched.squared, fitted.state.squared)

    def test_underflow_returns_zero_support_without_discarding_signed_state(self):
        evidence = np.array([[1e-30], [-2e-30]], dtype=np.float32)
        with np.errstate(all="raise"):
            first, second = activation_moments(np.array([[0], [1]]), evidence, 3)
            state = StatisticalState.zeros((1, 3)).accumulate(first, second)
            np.testing.assert_array_equal(state.signed, [[evidence[0, 0], evidence[1, 0], 0]])
            np.testing.assert_array_equal(state.squared, [[0, 0, 0]])
            np.testing.assert_array_equal(state.support(), [[0, 0, 0]])

    def test_nonfinite_negative_second_moment_and_overflow_are_detected(self):
        counts = np.array([[0], [0]])
        bad = np.array([[np.nan], [0]], dtype=np.float32)
        with self.assertRaises(ValueError):
            activation_moments(counts, bad, 1)
        with self.assertRaises(ValueError):
            StatisticalState([[0]], [[np.inf]])
        with self.assertRaises(ValueError):
            StatisticalState.zeros((1, 1)).accumulate([[0]], [[-1]])
        with self.assertRaises(FloatingPointError):
            activation_moments(counts, np.array([[1e20], [0]], dtype=np.float32), 1)
        high = np.finfo(np.float32).max
        half_root = np.sqrt(high * np.float32(0.75))
        with self.assertRaises(FloatingPointError):
            activation_moments(counts, np.full((2, 1), half_root, dtype=np.float32), 1)
        state = StatisticalState([[0]], [[high]])
        with self.assertRaises(FloatingPointError):
            state.accumulate([[0]], [[high]])
        np.testing.assert_array_equal(state.squared, [[high]])

    def test_checkpoint_roundtrip_preserves_signed_and_squared_values(self):
        state = StatisticalState([[0, -3, 1.5]], [[14, 5, 3.25]])
        loaded = StatisticalState.from_payload(json.loads(json.dumps(state.to_payload())))
        first, second = [[0, -1, 1]], [[0, 1, 1]]
        np.testing.assert_array_equal(loaded.accumulate(first, second).support(),
                                      state.accumulate(first, second).support())
        self.assertEqual(loaded.signed.dtype, np.float32)
        self.assertEqual(loaded.squared.dtype, np.float32)
        with self.assertRaises(ValueError):
            StatisticalState.from_payload({"format": "lrp-self-normalized-lut-v1"})

    def test_conditional_fit_uses_example_moments_at_proposed_counts(self):
        inputs = np.array([[0]] * 288 + [[1]] * 224, dtype=np.uint8)
        mixer = np.zeros((1, 1, 2), dtype=np.bool_)
        activation = np.array([[False, True]])
        fitting = np.array([[0.25]] * 288 + [[-0.03125]] * 224, dtype=np.float32)
        trace = trace_bank(inputs, mixer, activation)
        g_mixer = mixer_evidence(inputs, trace.u0, trace.u1, trace.d0, trace.d1, fitting)
        g_lut = activation_evidence(trace.counts, fitting, 2)
        mixer_pressure = np.zeros_like(mixer, dtype=np.float32)
        activation_pressure = np.zeros_like(activation, dtype=np.float32)
        args = (inputs, trace.counts, mixer, activation, fitting, g_mixer)
        state = StatisticalState.zeros(activation.shape)
        ordinary = fit_dense(*args, g_lut, mixer_pressure, activation_pressure, threshold=32)
        statistical = fit_dense(*args, None, mixer_pressure, activation_pressure, threshold=32,
                               activation_statistics=state)
        expected = trace_bank(inputs, ordinary.mixer, activation)
        np.testing.assert_array_equal(statistical.activation_counts, expected.counts)
        np.testing.assert_array_equal(ordinary.activation_evidence, [[-7, 72]])
        np.testing.assert_array_equal(statistical.activation_evidence, ordinary.activation_evidence)
        np.testing.assert_array_equal(statistical.activation_statistics.state.signed, [[-7, -72]])
        np.testing.assert_array_equal(statistical.activation_statistics.state.squared, [[0.21875, 18]])
        np.testing.assert_array_equal(statistical.activation, activation)


if __name__ == "__main__":
    unittest.main()
