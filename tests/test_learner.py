"""Correctness of the active FP32 learner and frozen proposal interface."""

import unittest
from dataclasses import replace

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("the array learner requires NumPy") from None

from lrp.behavior import ArrayHead, assess_outputs, direct_ce, fit_credit
from lrp.inertia import OptimizerState, fit_dense
from lrp.kernels import exact_matmul, pack_columns
from lrp.learner import CompositionTrainer, build_learner
from lrp.program import Cell, forward


def _ce(scores, label):
    logits = np.asarray(scores, dtype=np.float64) / 32
    return np.logaddexp.reduce(logits) - logits[label]


class LearnerTests(unittest.TestCase):
    def test_exact_contraction_keeps_integers_beyond_fp32_precision(self):
        for value in (2**24, 2**32, 2**62):
            with self.subTest(value=value):
                result = exact_matmul([[value, 1]], [[1], [1]])
                self.assertEqual(int(result[0, 0]), value + 1)

    def test_direct_ce_matches_scalar_for_both_vote_states(self):
        for scores, label in (([98, 112, 117], 1), ([153, 2, 8], 0)):
            with self.subTest(scores=scores):
                votes = (np.arange(200) < np.asarray(scores)[:, None]).reshape(1, -1)
                actual = direct_ce(np.asarray([scores]), (label,), votes)
                self.assertEqual(actual.dtype, np.float32)
                for population in range(len(scores)):
                    for bit in (0, 1):
                        zero, one = scores.copy(), scores.copy()
                        zero[population] -= bit
                        one[population] += 1 - bit
                        index = 200 * population + (0 if bit else scores[population])
                        expected = 32 * (_ce(zero, label) - _ce(one, label))
                        self.assertAlmostEqual(actual[0, index].item(), expected, delta=2e-7)

    def test_behavioral_gain_equals_weighted_disagreement_reduction(self):
        old = np.array([1, 0, 0, 1, 0], dtype=np.uint8)
        new = np.array([0, 0, 1, 0, 1], dtype=np.uint8)
        wish = np.array([-0.3, 0.5, 0.0, 0.25, 0.4], dtype=np.float32)
        desired = wish > 0
        before = np.abs(wish)[old != desired].sum()
        after = np.abs(wish)[new != desired].sum()
        measured = assess_outputs(old, new, wish)
        self.assertAlmostEqual(measured.gain.item(), float(before - after), places=7)
        self.assertAlmostEqual(measured.gain.item(), measured.benefit.item() - measured.harm.item(), places=7)
        self.assertAlmostEqual(measured.weighted_distance.item(), measured.benefit.item() + measured.harm.item(), places=7)
        self.assertEqual(measured.out_distance.item(), 4)

    def test_repeated_source_credit_can_disagree_with_global_ce(self):
        zero, one, identity, inverse = (0, 255, 128, 127)
        words = ((one,) * 8 + (zero,) * 8
                 + (one,) * 8 + (identity,) * 6 + (zero,) * 2
                 + (one,) * 6 + (inverse,) * 6 + (zero,) * 4)
        cells = tuple(Cell(word, (0, 0, 0)) for word in words)
        head = ArrayHead(cells, (0,), 3, 16)
        initial = head.trace(np.array([[0]], dtype=np.uint8), np.asarray(words))
        changed = head.trace(np.array([[1]], dtype=np.uint8), np.asarray(words))
        np.testing.assert_array_equal(initial.scores, [[8, 8, 12]])
        np.testing.assert_array_equal(changed.scores, [[8, 14, 6]])
        direct = direct_ce(initial.scores, (0,), initial.votes)
        numer, mass = head.backward(initial, direct)
        np.testing.assert_array_equal(mass, [[12]])  # Each LUT has just one distinct source.
        credit = fit_credit(numer, mass)
        self.assertGreater(assess_outputs([0], [1], credit[:, 0]).gain.item(), 0)
        self.assertGreater(_ce(changed.scores[0], 0), _ce(initial.scores[0], 0))

    def test_same_replacement_can_fail_on_another_batch(self):
        words = (127,) * 4 + (128,) * 4
        head = ArrayHead(tuple(Cell(word, (0, 0, 0)) for word in words), (0,), 2, 4)
        old = head.trace(np.array([[0]], dtype=np.uint8), np.asarray(words))
        new = head.trace(np.array([[1]], dtype=np.uint8), np.asarray(words))
        evaluations = []
        for label in (1, 0):
            direct = direct_ce(old.scores, (label,), old.votes)
            credit = fit_credit(*head.backward(old, direct)).ravel()
            gain = assess_outputs([0], [1], credit).gain.item()
            evaluations.append((gain, _ce(new.scores[0], label) - _ce(old.scores[0], label)))
        self.assertGreater(evaluations[0][0], 0)
        self.assertLess(evaluations[0][1], 0)
        self.assertLess(evaluations[1][0], 0)
        self.assertGreater(evaluations[1][1], 0)

    def test_packed_and_array_outputs_and_pressure_resume(self):
        rng = np.random.default_rng(11)
        for depth in (1, 4):
            with self.subTest(depth=depth):
                active = build_learner(input_bits=24, width=16, depth=depth, classes=3, votes_per_class=8)
                x = rng.integers(0, 2, size=(216, 24), dtype=np.uint8)
                y = rng.integers(0, 3, size=len(x), dtype=np.uint8)
                model, initial = active.snapshot()
                initial = replace(initial, pressures=tuple((31.9375,) * len(p) for p in initial.pressures))
                trainer_type = type(active)
                active = trainer_type(model, state=initial)
                self.assertEqual(active.forward(x).packed(), forward(model.program, pack_columns(x), len(x)))
                changed = active.step((x, y), audit=True)
                model, saved = active.snapshot()
                resumed = trainer_type(model, state=saved)
                self.assertGreater(sum(c.metrics["mixer"]["committed"] for c in changed.dense_results), 0)
                step = active.step((x, y), audit=True)
                replay = resumed.step((x, y), audit=True)
                self.assertEqual(step.forward.packed(), replay.forward.packed())
                for want, actual in zip(step.fitting, replay.fitting, strict=True):
                    self.assertEqual(actual.dtype, np.float32)
                    np.testing.assert_array_equal(want, actual)
                self.assertEqual(active.snapshot(), resumed.snapshot())

    def test_bank_proposals_share_frozen_global_state(self):
        model = build_learner(input_bits=12, width=8, depth=2, classes=3, votes_per_class=8).model
        calls = []

        def transition(*args, **kwargs):
            self.assertEqual(before, trainer.snapshot()[1])
            calls.append(len(calls))
            return fit_dense(*args, **kwargs)

        pressure = tuple((31.875,) * model.program.cells[signal - model.program.n_inputs].parameter_bits
                         for signal in model.program.trainable_signals)
        before = OptimizerState(model.program, pressure)
        trainer = CompositionTrainer(model, state=before, bank_transition=transition)
        r = np.random.default_rng(2)
        inputs = r.integers(0, 2, size=(512, 12), dtype=np.uint8)
        labels = r.integers(0, 3, size=512, dtype=np.uint8)
        update = trainer.step((inputs, labels))
        self.assertEqual(calls, [0, 1])
        self.assertEqual(update.forward.packed(), forward(before.program, pack_columns(inputs), len(inputs)))
        self.assertNotEqual(before, trainer.snapshot()[1])


if __name__ == "__main__":
    unittest.main()
