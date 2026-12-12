import unittest

import numpy as np

from lcl import UnaryCount


class UnaryCountTests(unittest.TestCase):
    def test_all_functions_and_independent_channels(self):
        bits = np.array([[[0, 0]], [[1, 0]], [[0, 1]], [[1, 1]]], dtype=np.uint8)
        layer = UnaryCount(bits)
        np.testing.assert_array_equal(layer.weights[:, 0], [0, -1, 1, 0])
        np.testing.assert_array_equal(layer.forward([[0], [1]]), [[0, 1, 0, 1], [0, 0, 1, 1]])
        self.assertEqual(layer.forward([[0], [1]]).dtype.kind, 'i')
        # Constant-zero entries are trainable parameters, not missing edges.
        moments = layer.moments([[0], [1]], np.ones((2, 4), dtype=np.float32))
        evidence = layer.normalized_evidence([[0], [1]], moments)
        r, flips = layer.apply_evidence(np.zeros_like(bits, dtype=np.float32), evidence, threshold=.5)
        np.testing.assert_array_equal(flips[0], [[True, True]])
        np.testing.assert_array_equal(r[flips], 0)

    def test_scalar_counts_wishes_moments_and_transitions(self):
        rng = np.random.default_rng(91)
        bits = rng.integers(2, size=(7, 9, 2), dtype=np.uint8)
        x = rng.integers(2, size=(23, 9), dtype=np.uint8)
        x[:, 0] = 0  # Includes never-visited entries.
        utility = rng.normal(size=(23, 7)).astype(np.float32)
        layer = UnaryCount(bits.copy())
        counts = np.zeros((23, 7), dtype=np.int64)
        wishes = np.zeros((23, 9), dtype=np.float64)
        m = np.zeros(bits.shape, dtype=np.float64)
        q = np.zeros(bits.shape, dtype=np.float64)
        visits = np.zeros((9, 2), dtype=int)
        for n in range(23):
            for i in range(9):
                a = x[n, i]
                visits[i, a] += 1
                for j in range(7):
                    counts[n, j] += int(bits[j, i, a])
                    wishes[n, i] += (int(bits[j, i, 1]) - int(bits[j, i, 0])) * float(utility[n, j])
                    m[j, i, a] += float(utility[n, j])
                    q[j, i, a] += float(utility[n, j]) ** 2
        np.testing.assert_array_equal(layer.forward(x), counts)
        np.testing.assert_allclose(layer.backward(utility), wishes, atol=1e-6, rtol=1e-6)
        moments = layer.moments(x, utility)
        powers = moments.exponent.reshape(bits.shape).astype(int)
        # Zero moments carry a sentinel exponent: avoid applying it to zero.
        powers = np.where(q > 0, powers, 0)
        np.testing.assert_allclose(np.ldexp(moments.signed.reshape(bits.shape).astype(float), powers), m,
                                   atol=2e-6, rtol=1e-6)
        np.testing.assert_allclose(np.ldexp(moments.squared.reshape(bits.shape).astype(float), 2 * powers), q,
                                   atol=3e-6, rtol=1e-6)
        expected = np.zeros_like(m)
        for j, i, a in np.ndindex(bits.shape):
            if q[j, i, a]:
                expected[j, i, a] = (1 - 2 * int(bits[j, i, a])) * m[j, i, a] / np.sqrt(q[j, i, a] * visits[i, a])
        evidence = layer.normalized_evidence(x, moments)
        np.testing.assert_allclose(evidence, expected, atol=1e-6)
        readiness = rng.uniform(-.5, .5, size=bits.shape).astype(np.float32)
        for _ in range(4):
            updated = .99 * readiness + expected
            flip = updated >= .5
            readiness, actual = layer.apply_evidence(readiness, evidence, threshold=.5, decay_factor=.99)
            bits = bits ^ flip
            np.testing.assert_array_equal(actual, flip)
            np.testing.assert_array_equal(layer.bits, bits)
            np.testing.assert_allclose(readiness, np.where(flip, 0, updated), atol=1e-6)
            # Fresh evidence uses the new transition sign.
            moments = layer.moments(x, utility)
            evidence = layer.normalized_evidence(x, moments)
            expected = np.where(flip, -expected, expected)

    def test_input_wish_matches_direct_integer_displacement(self):
        rng = np.random.default_rng(9)
        layer = UnaryCount(rng.integers(2, size=(8, 6, 2), dtype=np.uint8))
        x = rng.integers(2, size=(11, 6), dtype=np.uint8)
        g = rng.normal(size=(11, 8)).astype(np.float32)
        wish = layer.backward(g)
        for i in range(6):
            one, zero = x.copy(), x.copy()
            one[:, i], zero[:, i] = 1, 0
            direct = ((layer.forward(one) - layer.forward(zero)) * g).sum(axis=1)
            np.testing.assert_allclose(wish[:, i], direct, atol=1e-6)

    def test_validation_and_zero_utility(self):
        layer = UnaryCount(np.zeros((2, 3, 2), dtype=np.uint8))
        with self.assertRaises(ValueError):
            layer.forward([[0, 1]])
        with self.assertRaises(ValueError):
            layer.moments([[0, 1, 0]], [[np.nan, 0]])
        x = np.zeros((4, 3), dtype=np.uint8)
        evidence = layer.normalized_evidence(x, layer.moments(x, np.zeros((4, 2))))
        np.testing.assert_array_equal(evidence, 0)


if __name__ == '__main__':
    unittest.main()
