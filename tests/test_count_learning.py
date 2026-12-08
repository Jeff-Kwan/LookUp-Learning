"""Exact finite interventions and initialization for count-normalized learning."""

import math
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("count learning checks require NumPy") from None

from lcl.architecture import build_programmable_classifier
from lcl.adaptation import mixer_moments, output_moments, receiving_moments
from lcl.behavior import class_probabilities, contribution_credit, cross_entropy
from lcl.learner import ArrayTrainer


def scalar_loss(scores, label):
    return math.log1p(sum(int(s) + 1 for j, s in enumerate(scores) if j != label) / (int(scores[label]) + 1))


class CountLearningTests(unittest.TestCase):
    def test_smoothed_probabilities_and_exact_contribution_cases(self):
        scores = np.array([[0, 0, 0], [128, 0, 1], [2, 2, 1], [1, 128, 127]])
        labels = np.array([0, 1, 2, 0])
        probs = class_probabilities(scores, "count")
        np.testing.assert_allclose(probs.sum(axis=1), 1, atol=1e-7)
        np.testing.assert_array_equal(probs[0], np.full(3, 1 / 3, dtype=np.float32))
        self.assertFalse(np.allclose(probs, class_probabilities(scores + 16, "count")))
        ce = cross_entropy(scores, labels, "count")
        np.testing.assert_allclose(ce, [scalar_loss(x, y) for x, y in zip(scores, labels, strict=True)], rtol=2e-7)
        confident = cross_entropy([[2**62, 0, 0]], [0], "count")
        self.assertGreater(confident[0], 0)
        np.testing.assert_allclose(confident, [scalar_loss([2**62, 0, 0], 0)], rtol=1e-6)
        _, _, zero, one = contribution_credit(scores, labels, "count")
        for i, label in enumerate(labels):
            for c in range(scores.shape[1]):
                plus_one = scores[i].copy()
                plus_one[c] += 1
                expected = scalar_loss(scores[i], label) - scalar_loss(plus_one, label)
                self.assertAlmostEqual(float(zero[i, c]), expected, places=6)
                if scores[i, c] > 0:
                    minus_one = scores[i].copy()
                    minus_one[c] -= 1
                    expected = scalar_loss(minus_one, label) - scalar_loss(scores[i], label)
                    self.assertAlmostEqual(float(one[i, c]), expected, places=6)

    def test_complete_feature_interventions_match_rerunning_class_count_readout(self):
        rng = np.random.default_rng(122)
        trainer = ArrayTrainer(build_programmable_classifier(23, (17,), 7, 42), objective="count")
        x = rng.integers(0, 2, size=(64, 23), dtype=np.uint8)
        labels = rng.integers(0, 7, size=64)
        trace = trainer.forward(x).head
        direct = trainer.head.direct(trace, labels, "count")
        observed = trainer.head.backward(trace, direct)
        for j in range(trace.features.shape[1]):
            losses = []
            for value in (0, 1):
                features = trace.features.copy()
                features[:, j] = value
                scores = trainer.head.trace(features, trace.tables).scores
                losses.append([scalar_loss(s, y) for s, y in zip(scores, labels, strict=True)])
            expected = np.subtract(*losses)
            np.testing.assert_allclose(observed[:, j], expected, rtol=2e-6, atol=1e-8)

    def test_fixed_fanout_scales_addition_without_changing_the_frozen_trace(self):
        rng = np.random.default_rng(122)
        model = build_programmable_classifier(17, (5, 7, 9), 4, 41, receiving_init="random")
        fanout = ArrayTrainer(model, objective="count", backward="fanout")
        additive = ArrayTrainer(model, objective="count", backward="additive")
        x = rng.integers(0, 2, size=(64, 17), dtype=np.uint8)
        labels = rng.integers(0, 4, size=64)
        trace = fanout.forward(x)
        terminal = fanout.head.backward(trace.head, fanout.head.direct(trace.head, labels, "count"))
        normalized = fanout.backward_credit(trace, terminal)
        summed = additive.backward_credit(trace, terminal)
        np.testing.assert_array_equal(normalized[-1], summed[-1])
        for i, scale in enumerate((7 * 9, 9)):
            np.testing.assert_allclose(normalized[i] * scale, summed[i], rtol=1e-5, atol=5e-8)
        for evidence in normalized:
            self.assertLessEqual(np.max(np.abs(evidence)), np.max(np.abs(terminal)) + 1e-7)

    def test_receiver_initializations_leave_mixer_and_head_initial_state_fixed(self):
        seed = 42
        arguments = (20, (11, 11), 4, seed)
        threshold = ArrayTrainer(build_programmable_classifier(*arguments, initialization="identity"))
        for receiving_init in ("random", "parity", "runs"):
            kwargs = {"transition_probability": 0.25} if receiving_init == "runs" else {}
            model = build_programmable_classifier(
                *arguments, initialization="identity", receiving_init=receiving_init, **kwargs,
            )
            trainer = ArrayTrainer(model)
            for bank, reference in zip(trainer.banks, threshold.banks, strict=True):
                np.testing.assert_array_equal(bank.mixer, reference.mixer)
            np.testing.assert_array_equal(trainer.head_bits, threshold.head_bits)
            np.testing.assert_array_equal(trainer.banks[1].activation, threshold.banks[1].activation)
            self.assertFalse(np.array_equal(trainer.banks[0].activation, threshold.banks[0].activation))

    def test_global_entry_families_observe_one_frozen_executable(self):
        rng = np.random.default_rng(122)
        model = build_programmable_classifier(12, (8, 8), 3, 42, initialization="identity")
        trainer = ArrayTrainer(model, objective="count", backward="fanout", policy="statistical",
                               threshold=1, eta=1)
        x = rng.integers(0, 2, size=(64, 12), dtype=np.uint8)
        labels = rng.integers(0, 3, size=64)
        calls = []

        def capture(function):
            def record(*args):
                calls.append(function.__name__)
                self.assertEqual(trainer.snapshot()[0], model)
                self.assertFalse(trainer.adaptation.states)
                return function(*args)
            return record

        before = trainer.banks
        with (
            patch("lcl.adaptation.mixer_moments", side_effect=capture(mixer_moments)),
            patch("lcl.adaptation.receiving_moments", side_effect=capture(receiving_moments)),
            patch("lcl.adaptation.output_moments", side_effect=capture(output_moments)),
        ):
            update = trainer.step((x, labels))
        self.assertEqual(calls, ["mixer_moments", "receiving_moments"] * 2 + ["output_moments"])
        self.assertTrue(update.entries["head"].accepted.any())
        self.assertEqual(update.entries.keys(), trainer.adaptation.states.keys())
        for i, (prior, current) in enumerate(zip(before, trainer.banks, strict=True)):
            np.testing.assert_array_equal(prior.mixer ^ update.entries[f"bank{i}.mixer"].accepted, current.mixer)
            np.testing.assert_array_equal(prior.activation ^ update.entries[f"bank{i}.receiving"].accepted,
                                          current.activation)


if __name__ == "__main__":
    unittest.main()
