"""Checks for read-only threshold and head intervention diagnostics."""

import unittest

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("Step 12 diagnostics require NumPy") from None

from experiments.step12_diagnostics import assay, closest_step, closest_threshold, count_histograms, head_edit_effect
from lrp.learner import ArrayTrainer, build_programmable_classifier


class Step12DiagnosticsTests(unittest.TestCase):
    def test_threshold_projection_minimizes_only_weighted_boolean_disagreement(self):
        activation = np.array([[0, 1, 1, 0, 0], [1, 0, 1, 0, 1]], dtype=bool)
        initial = np.broadcast_to(np.arange(5) >= 2, activation.shape)
        counts = np.array([[0, 1], [1, 2], [1, 4], [2, 4], [4, 4]])
        hist = count_histograms(counts, activation.shape[1])
        projected, taus = closest_threshold(activation, hist, initial)
        either = closest_step(activation, hist, initial, projected)
        np.testing.assert_array_equal(hist, [[1, 2, 1, 0, 1], [0, 1, 1, 0, 3]])
        thresholds = np.arange(5) >= np.arange(6)[:, None]
        for bank in range(len(activation)):
            errors = np.sum((thresholds != activation[bank]) * hist[bank], axis=1)
            expected = min(range(6), key=lambda index: (errors[index], abs(index - 2), index))
            self.assertEqual(taus[bank], expected)
            np.testing.assert_array_equal(projected[bank], thresholds[expected])
            both = np.concatenate((thresholds, ~thresholds))
            either_errors = np.sum((both != activation[bank]) * hist[bank], axis=1)
            self.assertEqual(np.sum((either[bank] != activation[bank]) * hist[bank]), either_errors.min())

    def test_single_output_edit_isolated_gain_equals_joint_gain(self):
        rng = np.random.default_rng(32)
        batch = (rng.integers(0, 2, (32, 8), dtype=np.uint8),
                 rng.integers(0, 3, 32, dtype=np.uint8))
        for kind in ("dense-unary", "inherited"):
            with self.subTest(kind=kind):
                model = build_programmable_classifier(8, (8,), 3, 3, head=kind)
                trainer = ArrayTrainer(model)
                before = trainer.forward(batch[0])
                direct = trainer.head_direct(before, batch[1])
                trainer.head_bits = trainer.head_bits.copy()
                address = before.banks[-1].outputs[0, 0] if kind == "dense-unary" else before.head.addresses[0, 0]
                trainer.head_bits[0, address] ^= True
                effects = head_edit_effect(trainer, trainer.banks, before, direct, batch)
                self.assertGreater(effects["head_changed_contributions"], 0)
                self.assertAlmostEqual(effects["head_isolated_gain"], effects["head_joint_gain"], places=6)

    def test_restoration_leaves_state_intact_and_removes_actual_changes(self):
        from lrp.statistical import StatisticalState

        model = build_programmable_classifier(5, (6, 6), 3, 2, initialization="identity")
        initial = ArrayTrainer(model)
        trainer = ArrayTrainer(model, conditional=True, activation_states=tuple(
            StatisticalState.zeros(bank.activation.shape) for bank in initial.banks
        ))
        rng = np.random.default_rng(7)
        batch = (rng.integers(0, 2, (64, 5), dtype=np.uint8),
                 rng.integers(0, 3, 64, dtype=np.uint8))
        for _ in range(6):
            trainer.step(batch)
        state = trainer.snapshot()
        diagnostics = assay(trainer, initial, (batch,), (batch,), (batch,))
        suites = {row["scope"] for row in diagnostics["restorations"]}
        self.assertTrue({"initial_body", "new_dependencies", "closest_thresholds"} <= suites)
        self.assertLess(diagnostics["trained_terminal"]["maximum_absolute_error_to_exact_raw"], 2e-6)
        self.assertEqual(trainer.snapshot(), state)


if __name__ == "__main__":
    unittest.main()
