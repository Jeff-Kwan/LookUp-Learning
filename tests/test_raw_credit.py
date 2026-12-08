"""Independent CE evaluations over exact class counts and interventions."""

import math
import unittest

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("array credit checks require NumPy") from None

from lcl.behavior import contribution_credit, cross_entropy, dense_backward, fit_credit
from lcl.kernels import trace_bank
from lcl.program import Cell
from lcl.unary_head import UnaryHead


def scalar_ce(scores, label):
    offsets = [int(score) - int(scores[label]) for i, score in enumerate(scores) if i != label]
    if max(offsets) <= 0:
        return math.log1p(sum(math.exp(gap) for gap in offsets))
    peak = max(offsets)
    return peak + math.log(math.exp(-peak) + sum(math.exp(gap - peak) for gap in offsets))


class RawCreditTests(unittest.TestCase):
    def test_raw_ce_with_integer_offsets_and_saturated_fp32(self):
        rows = np.array([[128, 0, 123], [128, 0, 108], [45, 97, 128], [128, 0, 0], [0, 0, 0], [100, 0, 0]])
        labels = np.array([0, 0, 1, 0, 2, 0])
        with np.errstate(all="raise"):
            computed = cross_entropy(rows, labels)
            shifted = cross_entropy(rows + 2**40, labels)
        expected = [scalar_ce(row, label) for row, label in zip(rows, labels, strict=True)]
        self.assertEqual(computed.dtype, np.float32)
        np.testing.assert_allclose(computed, np.asarray(expected, dtype=np.float32), rtol=2e-6,
                                   atol=np.finfo(np.float32).smallest_subnormal)
        np.testing.assert_array_equal(computed, shifted)
        self.assertGreater(computed[1], 0)
        self.assertEqual(computed[3], 0)
        self.assertGreater(computed[5], 0)
        self.assertAlmostEqual(float(computed[2]), 31, places=5)

    def test_isolated_output_cases_include_confident_label_tails(self):
        rows = np.array([[40, 20, 18], [12, 18, 24], [18, 17, 18], [0, 128, 0]])
        labels = np.array([0, 2, 1, 0])
        _, _, zero, one = contribution_credit(rows, labels)
        for i, label in enumerate(labels):
            for c in range(rows.shape[1]):
                up, down = rows[i].copy(), rows[i].copy()
                up[c] += 1
                if down[c] == 0:
                    continue
                down[c] -= 1
                expect_zero = scalar_ce(rows[i], label) - scalar_ce(up, label)
                expect_one = scalar_ce(down, label) - scalar_ce(rows[i], label)
                with self.subTest(row=i, population=c):
                    self.assertLessEqual(abs(expect_zero - zero[i, c]), max(2e-7, abs(expect_zero) * 2e-6))
                    self.assertLessEqual(abs(expect_one - one[i, c]), max(2e-7, abs(expect_one) * 2e-6))
        self.assertGreater(zero[0, 0], 1e-10)
        self.assertLess(zero[0, 1], -1e-10)
        self.assertTrue(np.all(np.abs(zero) <= 1))
        self.assertTrue(np.all(np.abs(one) <= 1))

    def test_exact_head_feature_interventions_preserve_weak_gain_and_common_shift(self):
        # Feature zero raises every count equally. Feature one transfers a vote
        # from class 1 to class 0 while leaving class 2 unchanged.
        words = np.empty((3, 32), dtype=np.uint8)
        words[0], words[1], words[2] = (3,) * 32, (0,) * 32, (0,) * 32
        words[:, 0] = 2
        words[:, 1] = (2, 1, 0)
        words[1, 2:12] = 3
        cells = tuple(Cell(int(word), (j,)) for row in words for j, word in enumerate(row))
        readout = UnaryHead(cells, range(32), 3, 32)
        features = np.array([[0] * 32, [1] * 32, [0, 1] * 16, [1, 0] * 16], dtype=np.uint8)
        labels = np.array([0, 0, 1, 2])
        trace = readout.trace(features, words.ravel())
        got = readout.backward(trace, readout.direct(trace, labels))
        self.assertTrue(np.all(np.abs(got) <= 2))
        np.testing.assert_array_equal(got[:, 0], 0)
        self.assertGreater(got[0, 1], 0)
        self.assertLess(got[0, 1], 1e-7)
        for j in range(32):
            stages = []
            for bit in (0, 1):
                x = features.copy()
                x[:, j] = bit
                s = readout.trace(x, words.ravel()).scores
                stages.append(np.array([scalar_ce(row, label) for row, label in zip(s, labels, strict=True)]))
            np.testing.assert_allclose(got[:, j], stages[0] - stages[1], rtol=2e-6, atol=3e-7)

    def test_graded_backward_preserves_maximum_absolute_input_evidence(self):
        mixer = np.array([[[0, 1]], [[0, 1]], [[1, 0]]], dtype=np.uint8)
        receiving = np.tile([0, 1], (3, 1))
        layer = trace_bank(np.array([[0], [1]], dtype=np.uint8), mixer, receiving)
        outgoing = np.array([[1.9, 1.1, -1.5], [1.9, 1.1, -1.5]], dtype=np.float32)
        fitted = fit_credit(*dense_backward(layer, outgoing))
        np.testing.assert_array_equal(fitted, np.full((2, 1), 1.5, dtype=np.float32))
        self.assertLessEqual(np.max(np.abs(fitted)), np.max(np.abs(outgoing)))


if __name__ == "__main__":
    unittest.main()
