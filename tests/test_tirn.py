"""Scalar checks for integer TIRN execution and native discrete learning."""

from fractions import Fraction
import unittest

import numpy as np

from lcl.tirn import (
    Config, ConstructiveBlock, PackedAffine, TIRN, activation_backward, affine, bipolar,
    directional_evidence, l1_backward, l1_norm, pack_inputs, softmax_credit, structural_ce_gains, unit_steps,
)


def scalar_affine(x, w, b):
    return [sum(int(a) * int(c) for a, c in zip(x, row, strict=True)) + int(bias)
            for row, bias in zip(w, b, strict=True)]


def scalar_norm(row, k):
    limit = len(row) * k
    total = sum(map(abs, row))
    if total <= limit:
        return row
    return [(1 if count >= 0 else -1) * int(Fraction(abs(count) * limit, total) + Fraction(1, 2))
            for count in row]


def scalar_activation(row):
    return [1 if x > 0 else -1 for x in row]


def scalar_scores(model, data):
    outputs = []
    for x in data:
        stream = scalar_norm(scalar_affine(x, model.embedding.w, model.embedding.b), model.cfg.cap)
        for block in model.blocks:
            hidden = scalar_activation(scalar_affine(scalar_activation(stream), block.w, block.b))
            branch = scalar_affine(hidden, block.v.T, block.bias)
            stream = scalar_norm([a + b for a, b in zip(stream, branch, strict=True)], model.cfg.cap)
        outputs.append(scalar_affine(scalar_activation(stream), model.head.w, model.head.b))
    return outputs


class TirnTests(unittest.TestCase):
    def test_packed_affine_including_cache_update_and_padding(self):
        rng = np.random.default_rng(15)
        x = rng.choice([-1, 1], size=(7, 19)).astype(np.int8)
        w = rng.integers(-1, 2, size=(40, 19), dtype=np.int8)
        b = np.arange(40, dtype=np.int32) - 20
        packed = PackedAffine(w, b)
        np.testing.assert_array_equal(packed(pack_inputs(x)), [scalar_affine(row, w, b) for row in x])
        w[[0, 39]] = [np.zeros(19), np.ones(19)]
        packed.replace_rows([0, 39], w[[0, 39]])
        np.testing.assert_array_equal(packed.active_count[[0, 39]], [0, 19])
        np.testing.assert_array_equal(packed(pack_inputs(x)), affine(x, w, b))

    def test_rounding_ties_zero_and_wide_integer_arithmetic(self):
        values = np.array([[1, -1, 4], [0, 0, 0], [1, 0, -1],
                           [2**63 - 1, -2**63, 2]], dtype=np.int64)
        expected = [scalar_norm(row, 1) for row in values.tolist()]
        np.testing.assert_array_equal(expected[0], [1, -1, 2])
        np.testing.assert_array_equal(l1_norm(values, 1), expected)
        np.testing.assert_array_equal(bipolar(values)[1], [-1, -1, -1])

    def test_surrogate_derivatives_and_softmax_credit(self):
        x = np.array([[3, -4, 5], [1, -1, 0], [0, -4, 5]], dtype=np.int64)
        g = np.array([[.25, -.5, .75], [-.5, .25, .5], [.5, .25, -.5]])
        norm_wish = l1_backward(x, g, 2)
        np.testing.assert_allclose(norm_wish[1], g[1])
        for n, row in enumerate(x.tolist()):
            t = sum(map(abs, row))
            expected = g[n].copy()
            if t > 6:
                dot = sum(v * u for v, u in zip(row, g[n], strict=True))
                expected = [6 * (u - np.sign(v) * dot / t) / t for v, u in zip(row, g[n], strict=True)]
            np.testing.assert_allclose(norm_wish[n], expected, atol=1e-7)
        expected = [[u / (1 + abs(v))**2 for v, u in zip(row, wish, strict=True)]
                    for row, wish in zip(x, g, strict=True)]
        np.testing.assert_allclose(activation_backward(x, g), expected)
        ce, grad = softmax_credit(x, np.array([2, 0, 1]))
        for row, y, loss, util in zip(x, [2, 0, 1], ce, grad, strict=True):
            p = np.exp(row) / np.exp(row).sum()
            np.testing.assert_allclose(loss, -np.log(p[y]))
            np.testing.assert_allclose(util, np.eye(3)[y] - p, atol=1e-7)

    def test_head_replacement_gains_match_direct_cross_entropy(self):
        rng = np.random.default_rng(41)
        scores = rng.integers(-1000, 1000, size=(9, 3))
        labels = rng.integers(3, size=9)
        h, reference_h = (rng.choice([-1, 1], size=(9, 19)) for _ in range(2))
        v, reference_v = (rng.integers(-1, 2, size=(19, 3)) for _ in range(2))
        gains = structural_ce_gains(scores, labels, h, v, reference_h, reference_v)
        original, _ = softmax_credit(scores, labels)
        for slot in range(h.shape[1]):
            delta = h[:, slot, None] * v[slot] - reference_h[:, slot, None] * reference_v[slot]
            changed, _ = softmax_credit(scores + delta, labels)
            np.testing.assert_allclose(gains[:, slot], original - changed, atol=1e-6)

    def test_scalar_rms_and_boundary_transitions(self):
        x = np.array([[1, 1], [-1, 1], [1, -1], [-1, -1]], dtype=np.int8)
        g = np.array([[1, 1, 0], [1, -2, 0], [1, 3, 0], [2, -4, 0]], dtype=np.float32)

        def rms(values):
            return sum(values) / (len(values) * sum(v * v for v in values))**.5 if any(values) else 0

        w, b = directional_evidence(x, g)
        np.testing.assert_allclose(w, [[rms(list(column * inputs)) for inputs in x.T] for column in g.T],
                                   atol=1e-7)
        np.testing.assert_allclose(b, [rms(list(column)) for column in g.T], atol=1e-7)
        params = np.array([-1, 0, 1, 1, 0, -1], dtype=np.int8)
        r = np.array([0, 0, 0, -.3, .2, 0], dtype=np.float32)
        evidence = np.array([-1, -.6, 1, -.3, .3, .2], dtype=np.float32)
        self.assertEqual(unit_steps(params, r, evidence, .5, 1, lower=-1, upper=1), 3)
        np.testing.assert_array_equal(params, [-1, -1, 1, 0, 1, -1])
        np.testing.assert_allclose(r, [0, 0, 0, 0, 0, .2])

    def test_structural_actions_against_scalar_contribution(self):
        cfg = Config(hidden_dim=2, population=4)
        model = TIRN(2, 2, 1, cfg)
        block: ConstructiveBlock = model.blocks[0]
        block.w = np.zeros((2, 2), dtype=np.int8)
        block.b = np.ones(2, dtype=np.int32)
        block.v = np.array([[1, 0], [-1, 0]], dtype=np.int8)
        block.identities = np.array([4, 7])
        block.next_identity = 8
        block.retirement = np.zeros(2, dtype=np.float32)
        block.references[:] = [4, -1, 7, -1]
        block.pw[:] = 0
        block.pb[:] = 1
        block.pv[:] = [[1, 1], [0, 1], [-1, 0], [0, 0]]
        stream = np.array([[1, -1], [-1, 1]], dtype=np.int64)
        g = np.ones_like(stream, dtype=np.float32)
        before = block.trace(stream)
        # In scalar utility units, refinement and acquisition both gain one.
        # The negative published module also gains one upon removal.
        event = block.train(before, g, update=3)
        for action in ('admitted', 'refined', 'retired', 'recycled'):
            self.assertEqual(event[action], 1)
        np.testing.assert_array_equal(block.identities, [4, 8])
        np.testing.assert_array_equal(block.references, [4, 8, -1, -1])
        np.testing.assert_array_equal(block.pv[2], [-1, 0])
        np.testing.assert_array_equal(block.trace(stream).combined - before.combined - block.bias, [[1, 2], [1, 2]])
        digits = np.array([[1, 1], [-1, 1], [1, -1]], dtype=np.int8)
        np.testing.assert_array_equal(model.forward(digits)[-1], scalar_scores(model, digits))
        np.testing.assert_array_equal(model.executable().scores(digits), scalar_scores(model, digits))


if __name__ == '__main__':
    unittest.main()
