"""Independent checks of frozen exact parameter and collective interventions."""

from dataclasses import replace
from math import log
import unittest

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("frozen collective replay checks require NumPy") from None

from experiments.epoch_data import PreparedEpochs
from experiments.step123_diagnostics import _adaptation_fingerprint
from experiments.step125_replay import ReplayPair, flip_mask, freeze_proposal, paired_batches, replay
from lcl.architecture import build_programmable_classifier
from lcl.kernels import pack_columns
from lcl.learner import ArrayTrainer
from lcl.stability import count_gain


class Step125ReplayTests(unittest.TestCase):
    def test_gain_uses_smoothed_integer_probability_and_exact_ties(self):
        baseline = np.array([[1, 0], [0, 1]])
        tied = np.array([[3, 1], [0, 1]])
        labels = np.array([0, 1])
        self.assertEqual(count_gain(baseline, tied, labels), 0)
        changed = np.array([[0, 1], [0, 3]])
        expected = (log((1 / 3) / (2 / 3)) + log((4 / 5) / (2 / 3))) / 2
        self.assertAlmostEqual(count_gain(baseline, changed, labels), expected, places=14)

    def test_explicit_parity_changes_cancel_without_causing_harm(self):
        model = build_programmable_classifier(2, (1,), 2, 42)
        trainer = ArrayTrainer(model, objective="count", policy="statistical", threshold=1)
        bank = trainer.banks[0]
        trainer.banks[0] = replace(bank, mixer=np.zeros_like(bank.mixer),
                                   activation=np.array([[False, True, False]]))
        trainer.head_bits[:] = [[False, True], [True, False]]
        fit = np.array([[1, 1]], dtype=bool), np.array([0])
        separate = np.array([[1, 0]], dtype=bool), np.array([0])
        pair = ReplayPair(trainer, fit, separate)
        family = "bank0.mixer"
        shape = trainer.banks[0].mixer.shape
        left, right = flip_mask(shape, 1), flip_mask(shape, 3)
        fit_gains = [pair.evaluate({family: mask})["fitting"]["gain"] for mask in (left, right)]
        joint = pair.evaluate({family: left | right})
        for gain in fit_gains:
            self.assertAlmostEqual(gain, log(2), places=14)
        self.assertEqual(joint["fitting"]["gain"], 0)
        self.assertAlmostEqual(joint["separate"]["gain"], log(2), places=14)
        self.assertEqual(joint["fitting"]["movement"]["hidden_output_fractions"], [0.0])
        self.assertEqual(joint["fitting"]["movement"]["bank_count_change_fractions"], [1.0])
        self.assertEqual(joint["transfer"], "tie/positive")

    def test_coupling_replay_matches_actual_proposal_and_preserves_state(self):
        model = build_programmable_classifier(5, (6, 3, 3, 3), 3, 44,
                                              initialization="identity", connectivity="coupling")
        trainer = ArrayTrainer(model, objective="count", backward="additive", policy="statistical",
                               threshold=1, eta=1)
        values = ((np.arange(32)[:, None] >> np.arange(5)) & 1).astype(bool)
        labels = np.arange(len(values)) % 3
        fit, separate = (values[:16], labels[:16]), (values[16:], labels[16:])
        trainer.step(separate)
        before = trainer.snapshot(), _adaptation_fingerprint(trainer)
        proposals = freeze_proposal(trainer, fit)
        replayed = replay(trainer, fit, separate, recent={"bank0.mixer": [0, 1]}, sample=4,
                          thinning_repeats=2)
        self.assertEqual((trainer.snapshot(), _adaptation_fingerprint(trainer)), before)
        baselines = {key: trainer.forward(batch[0]).head.scores for key, batch in
                     (("fitting", fit), ("separate", separate))}
        step = trainer.step(fit)
        self.assertTrue(any(entry.accepted.any() for entry in step.entries.values()))
        for name, proposal in proposals.items():
            np.testing.assert_array_equal(proposal.eligible, step.entries[name].accepted)
        collective = replayed["collective"]
        self.assertEqual(set(collective["families"]), {"U", "T", "O", "UT", "UO", "TO", "UTO"})
        self.assertEqual(set(collective["banks"]), {"bank0", "bank1", "bank2", "bank3"})
        for key, batch in (("fitting", fit), ("separate", separate)):
            after = trainer.forward(batch[0]).head.scores
            actual = count_gain(baselines[key], after, batch[1])
            self.assertAlmostEqual(collective["families"]["UTO"][key]["gain"], actual, places=14)
        mixed = replayed["same_mask_interactions"]["eligible_mixed"]
        self.assertEqual(mixed["joint"]["edits"], len(replayed["isolated"]["eligible"]["samples"]))
        for key in ("fitting", "separate"):
            self.assertAlmostEqual(mixed["interaction"][key],
                                   mixed["joint"][key]["gain"] - mixed["isolated_sum"][key], places=14)
        self.assertEqual(replayed["isolated"]["recently_committed"]["parameters"], 2)
        self.assertEqual(len(replayed["thinning"]["1/4"]), 2)
        self.assertEqual(replayed["thinning"]["1"], [collective["families"]["UTO"]])

    def test_same_epoch_independent_batch_skips_short_tail_and_wraps(self):
        def packed(rows):
            return pack_columns(np.asarray(rows, dtype=bool)), bytes(len(rows))
        batches = (packed([[0, 0], [0, 1]]), packed([[1, 0], [1, 1]]), packed([[1, 1]]))
        data = PreparedEpochs(train=(batches,), validation=(), metadata={"nominal_batch_size": 2})
        fitting, separate, index = paired_batches(data, 1, 2)
        self.assertEqual(index, 1)
        np.testing.assert_array_equal(fitting[0], [[True, False], [True, True]])
        np.testing.assert_array_equal(separate[0], [[False, False], [False, True]])
        fitting, separate, index = paired_batches(data, 1, 3)
        self.assertEqual((len(fitting[1]), len(separate[1]), index), (1, 2, 1))
        with self.assertRaises(ValueError):
            paired_batches(data, 1, 2, 2)


if __name__ == "__main__":
    unittest.main()
