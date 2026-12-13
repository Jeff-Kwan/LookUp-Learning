"""Integer vote normalization and its tied-extrema backward convention."""

import unittest

import numpy as np

from lcl.count_quant import cq_surrogate
from lcl.unified import UnifiedPlasticity, UnifiedProgram
from lcl.zoom_norm import zoom_norm, zoom_norm_backward


class ZoomNormTests(unittest.TestCase):
    def test_forward_and_vote_mass_conservation(self):
        counts = np.array([[3, 1, 6, 4], [9, 9, 9, 9], [2, 5, 5, 2]], dtype=np.uint8)
        trace = zoom_norm(counts)
        np.testing.assert_array_equal(trace.counts, [[3, 1, 6, 4], [1, 1, 1, 1], [1, 4, 4, 1]])
        np.testing.assert_array_equal(trace.mass, [7, 2, 5])
        self.assertEqual(trace.counts.dtype.kind, "i")
        self.assertEqual(trace.mass.dtype.kind, "i")

        zero_votes = counts.max(axis=-1, keepdims=True) - counts + 1
        mass = np.broadcast_to(trace.mass[:, None], counts.shape)
        np.testing.assert_array_equal(trace.counts + zero_votes, mass)
        self.assertTrue(np.all((trace.counts >= 1) & (trace.counts < mass)))
        self.assertTrue(np.all(trace.mass >= 2))

    def test_translation_invariance_and_integer_widening(self):
        counts = np.array([[0, 7, 2], [9, 0, 0]], dtype=np.uint8)
        trace = zoom_norm(counts)
        shifted = zoom_norm(counts + np.array([[240], [246]], dtype=np.uint8))
        np.testing.assert_array_equal(shifted.counts, trace.counts)
        np.testing.assert_array_equal(shifted.mass, trace.mass)

        wide = zoom_norm(np.array([0, 255], dtype=np.uint8))
        np.testing.assert_array_equal(wide.counts, [1, 256])
        self.assertEqual(wide.mass, 257)

    def test_backward_with_tied_extrema_and_uniform_rows(self):
        trace = zoom_norm([[2, 5, 2, 3, 5], [0, 0, 0, 0, 0]])
        wish = np.array([[1, 2, 3, 4, 5], [1, -2, 3, -4, 7]], dtype=np.float32)
        mass_wish = np.array([5, 1e20], dtype=np.float32)
        credit, mass_credit = zoom_norm_backward(trace, wish, mass_wish)
        np.testing.assert_array_equal(credit, [[-9, 4.5, -7, 4, 7.5], [0, -3, 2, -5, 6]])
        np.testing.assert_array_equal(mass_credit, [0, 0])
        np.testing.assert_allclose(credit.sum(axis=-1), 0, atol=1e-6)
        self.assertEqual(credit.dtype, np.float32)
        self.assertEqual(mass_credit.dtype, np.float32)

    def test_backward_matches_finite_difference_at_unique_extrema(self):
        counts = np.array([5, 2, 7, 4])
        wish = np.array([0.3, -1.2, 0.7, 2.4])
        mass_wish = -0.25

        def utility(candidate):
            trace = zoom_norm(candidate)
            return wish @ trace.counts + mass_wish * trace.mass

        steps = np.eye(len(counts), dtype=int)
        expected = [(utility(counts + step) - utility(counts - step)) / 2 for step in steps]
        credit, mass_credit = zoom_norm_backward(zoom_norm(counts), wish, mass_wish)
        np.testing.assert_allclose(credit, expected, atol=1e-12)
        self.assertAlmostEqual(credit.sum(), 0)
        self.assertEqual(mass_credit, 0)

    def test_checkpoint_round_trip_uses_canonical_format(self):
        network = UnifiedPlasticity(31, 3, 3, width=16).network
        payload = network.payload()
        self.assertEqual(payload["format"], "unified-lcl-v2")
        self.assertEqual(UnifiedProgram.from_payload(payload).payload(), payload)

    def test_per_example_cq_surrogate_matches_scalar_mass(self):
        rng = np.random.default_rng(72)
        tables = rng.integers(2, size=(11, 16), dtype=np.uint8)
        mass = np.array([2, 15, 16, 101, 799])
        counts = rng.integers(0, mass[:, None] + 1, size=(len(mass), len(tables)))
        for denominator in (100, 1000, 64, 32, 16):
            radius = 1 / denominator
            slopes, differences = cq_surrogate(tables, counts, mass, radius)
            for row, attainable in enumerate(mass):
                scalar_slope, scalar_difference = cq_surrogate(tables, counts[row], int(attainable), radius)
                upper = np.clip(16 * (denominator * counts[row] + attainable) // (denominator * attainable), 0, 15)
                lower = np.clip(16 * (denominator * counts[row] - attainable) // (denominator * attainable), 0, 15)
                features = np.arange(len(tables))
                expected = tables[features, upper].astype(np.int8) - tables[features, lower]
                np.testing.assert_array_equal(differences[row], expected)
                np.testing.assert_array_equal(scalar_difference, expected)
                np.testing.assert_array_equal(slopes[row], scalar_slope)
