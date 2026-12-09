"""Independent packed and scalar checks of the Step 12.6 finite analysis."""

from dataclasses import replace
from itertools import combinations, product
from math import fsum, log, prod
import unittest

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("finite one-bank intervention checks require NumPy") from None

from experiments.step126_geometry import (
    Interventions, duplicate_model, flip_model, packed_scores, probabilities_after, probability,
)
from lcl.architecture import build_programmable_classifier
from lcl.learner import ArrayTrainer


def _scalar_loss(scores, target):
    total = sum(map(int, scores)) + len(scores)
    return -fsum(float(q) * log((int(s) + 1) / total) for s, q in zip(scores, target, strict=True))


class Step126GeometryTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.inputs = np.array(list(product((0, 1), repeat=3)), dtype=np.uint8)
        cls.model = build_programmable_classifier(3, (8,), 2, 42, receiving_init="parity")
        cls.labels = np.bitwise_xor.reduce(cls.inputs, axis=1)
        p = np.array([0, .3, .5, .1, .9, .5, .7, 1])
        cls.soft = np.column_stack((1 - p, p))

    def test_exact_elementary_evidence_on_hard_and_soft_targets(self):
        trainer = ArrayTrainer(self.model, objective="count", policy="statistical", threshold=2, eta=1)
        for target in (self.labels, self.soft):
            geometry = Interventions(trainer, self.inputs, target)
            frozen, fitting, direct, timing = trainer._learning_trace((self.inputs, target))
            families, _ = trainer._global_evidence(frozen, fitting, direct, timing)
            for column, key in enumerate(geometry.parameters):
                family, flat = key
                unit = geometry.units[column]
                h, s = packed_scores(flip_model(self.model, (key,)), self.inputs)
                loss = [_scalar_loss(row, q) for row, q in zip(s, geometry.targets, strict=True)]
                old_hidden = geometry.hidden[:, unit]
                np.testing.assert_array_equal(geometry.hidden_delta[:, column], h[:, unit].astype(np.int8) - old_hidden)
                np.testing.assert_array_equal(geometry.score_jacobian[:, column], s - geometry.scores)
                np.testing.assert_allclose(geometry.probability_jacobian[:, column],
                                           probability(s) - geometry.probabilities, rtol=0, atol=2e-16)
                np.testing.assert_allclose(geometry.loss_jacobian[:, column], loss - geometry.loss, rtol=0, atol=5e-16)
                bits, local_moments = families[family]
                bit = int(bits.flat[flat])
                if family == "head":
                    c = flat // (2 * geometry.width)
                    wish = direct.zero[:, c] if not bit else -direct.one[:, c]
                    e = (old_hidden == flat % 2) * wish
                else:
                    e = fitting[0][:, unit] * geometry.hidden_delta[:, column]
                np.testing.assert_allclose(e, -geometry.loss_jacobian[:, column], rtol=1e-6, atol=6e-8)
                exponent = local_moments.exponent.flat[flat]
                signed = (1 - 2 * bit) * np.ldexp(local_moments.signed.flat[flat], exponent)
                squared = np.ldexp(local_moments.squared.flat[flat], 2 * int(exponent))
                self.assertAlmostEqual(signed, sum(map(float, e)), places=6)
                self.assertAlmostEqual(squared, sum(float(v)**2 for v in e), places=6)
            self.assertEqual(trainer.snapshot()[0], self.model)
            self.assertEqual(trainer.adaptation.states, {})

    def test_every_pair_against_packed_program(self):
        geometry = Interventions(ArrayTrainer(self.model), self.inputs, self.soft)
        recovered_types = set()
        for left, right in combinations(geometry.parameters, 2):
            p, r = geometry.index[left], geometry.index[right]
            h_both, s_both = packed_scores(flip_model(self.model, (left, right)), self.inputs)
            hidden = h_both.astype(np.int8) - geometry.hidden
            hidden[:, geometry.units[p]] -= geometry.hidden_delta[:, p]
            hidden[:, geometry.units[r]] -= geometry.hidden_delta[:, r]
            scores = s_both - geometry.scores - geometry.score_jacobian[:, p] - geometry.score_jacobian[:, r]
            loss = geometry.losses(s_both) - geometry.loss - geometry.loss_jacobian[:, p] - geometry.loss_jacobian[:, r]
            kh, ks, kl = hidden, scores, loss
            pred_s, pred_l, pred_h = geometry.pair(left, right)
            np.testing.assert_array_equal(pred_s, ks)
            np.testing.assert_array_equal(pred_h, kh)
            np.testing.assert_allclose(pred_l, kl, rtol=0, atol=8e-16)
            self.assertLessEqual(int(np.abs(pred_h).max()), 2)
            if not ks.any() and np.abs(kl).max() > 1e-9:
                recovered_types.add((left[0], right[0]))
        self.assertIn(("head", "head"), recovered_types)
        self.assertIn(("bank0.receiving", "head"), recovered_types)

    def test_two_increments_attain_parity_curvature_bound(self):
        model = self.model
        cells = list(model.program.cells)
        cells[0] = replace(cells[0], mixer=2 | 2 << 2 | 2 << 4, activation=0b1010)
        model = replace(model, program=replace(model.program, cells=tuple(cells)))
        geometry = Interventions(ArrayTrainer(model), self.inputs, self.labels)
        a, b = ("bank0.mixer", 0), ("bank0.mixer", 2)
        # At the all-zero input, either flip changes count to one and yields
        # one. Both flips change it to two and yield zero.
        self.assertEqual(geometry.hidden_delta[0, geometry.index[a]], 1)
        self.assertEqual(geometry.hidden_delta[0, geometry.index[b]], 1)
        self.assertEqual(geometry.pair(a, b)[2][0, 0], -2)

    def test_multilinearity_and_curvature_bound_over_all_intermediate_states(self):
        edits = (("bank0.mixer", 0), ("bank0.mixer", 2), ("bank0.receiving", 2),
                 ("head", 0), ("head", 19))
        subsets = range(1 << len(edits))
        values = {}
        for subset in subsets:
            _, s = packed_scores(flip_model(self.model, (
                edit for i, edit in enumerate(edits) if subset & (1 << i)
            )), self.inputs)
            values[subset] = fsum(_scalar_loss(row, q) for row, q in zip(s, self.soft, strict=True)) / len(s)
        coefficients = {s: fsum((-1)**(s ^ t).bit_count() * values[t] for t in subsets if t & s == t) for s in subsets}
        geometry = Interventions(ArrayTrainer(self.model), self.inputs, self.soft)
        for i, edit in enumerate(edits):
            self.assertAlmostEqual(coefficients[1 << i], geometry.loss_jacobian[:, geometry.index[edit]].mean())
        for i, j in combinations(range(len(edits)), 2):
            self.assertAlmostEqual(coefficients[(1 << i) | (1 << j)], geometry.pair(edits[i], edits[j])[1].mean())
        z = [.9, .35, 0, .6, .2]
        polynomial = fsum(a * prod(z[i] for i in range(len(z)) if s & (1 << i)) for s, a in coefficients.items())
        expected = fsum(y * prod(q if s & (1 << i) else (1 - q) for i, q in enumerate(z))
                        for s, y in values.items())
        self.assertAlmostEqual(polynomial, expected, places=14)
        for p in subsets:
            per_pair = []
            for i, j in combinations(range(len(edits)), 2):
                a, b = 1 << i, 1 << j
                pair = a | b
                if pair & p == pair:
                    per_pair.append(max(abs(values[s | pair] - values[s | a] - values[s | b] + values[s])
                                        for s in subsets if s & p == s and not s & pair))
            residual = abs(values[p] - values[0] - fsum(coefficients[1 << i] for i in range(len(edits)) if p & (1 << i)))
            self.assertLessEqual(residual, sum(per_pair) + 1e-15)
            self.assertLessEqual(residual, len(per_pair) * max(per_pair, default=0) + 1e-15)

    def test_count_tv_bounds_exhaustively_and_duplicate_score_equivalence(self):
        all_scores = np.array(list(product(range(4), repeat=3)), dtype=np.int64)
        s, t = all_scores[:, None, :], all_scores[None, :, :]
        p, q = probability(s), probability(t)
        delta = probabilities_after(s, t - s)
        tv = .5 * np.abs(delta).sum(axis=-1)
        bound = np.abs(t - s).sum(axis=-1) / np.maximum(s.sum(axis=-1) + 3, t.sum(axis=-1) + 3)
        np.testing.assert_allclose(delta, q - p, rtol=0, atol=1.5e-16)
        self.assertTrue(np.all(tv <= bound + 1e-15))
        for i in range(3):
            e = np.eye(3, dtype=np.int64)[i]
            vote_move = .5 * np.abs(probabilities_after(all_scores, e)).sum(axis=-1)
            exact = (1 - probability(all_scores)[:, i]) / (all_scores.sum(axis=-1) + 4)
            np.testing.assert_allclose(vote_move, exact, rtol=0, atol=1e-16)

        orig = Interventions(ArrayTrainer(self.model), self.inputs, self.labels)
        factor = 4
        dup = Interventions(ArrayTrainer(duplicate_model(self.model, factor)), self.inputs, self.labels)
        np.testing.assert_array_equal(dup.scores, factor * orig.scores)
        np.testing.assert_array_equal(dup.hidden, np.repeat(orig.hidden, factor, axis=1))
        np.testing.assert_array_equal(dup.scores.argmax(axis=1), orig.scores.argmax(axis=1))
        self.assertFalse(np.array_equal(dup.probabilities, orig.probabilities))
        for family, per_unit in (("bank0.mixer", 6), ("bank0.receiving", 4), ("head", 2)):
            baseline = orig.score_jacobian[:, orig.family_slices[family]].reshape(len(self.inputs), -1, per_unit, 2)
            repeated = dup.score_jacobian[:, dup.family_slices[family]].reshape(len(self.inputs), -1, per_unit, 2)
            np.testing.assert_array_equal(np.repeat(baseline, factor, axis=1), repeated)


if __name__ == "__main__":
    unittest.main()
