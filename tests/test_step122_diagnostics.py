"""Controlled frozen interactions and score diagnostics."""

from dataclasses import replace
import math
from types import SimpleNamespace
import unittest

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("diagnostics require NumPy") from None

from experiments.step122_diagnostics import evaluate_scores, probe_update, representation, restore_identity
from lcl.architecture import build_programmable_classifier
from lcl.learner import ArrayTrainer


class Step122DiagnosticsTests(unittest.TestCase):
    def test_zero_mass_distribution_and_softmax_offset(self):
        labels = np.array([0, 1], dtype=np.uint8)
        original = evaluate_scores(np.array([[0, 0], [1, 5]]), labels)
        shifted = evaluate_scores(np.array([[2, 2], [3, 7]]), labels)
        self.assertEqual(original["all_zero_examples"], 1)
        self.assertEqual(original["tie_rate"], 0.5)
        self.assertEqual(original["accuracy"], 1)
        self.assertEqual(original["raw_ce"], shifted["raw_ce"])
        self.assertLess(original["count_ce"], shifted["count_ce"])
        self.assertAlmostEqual(original["count_ce"], (-math.log(0.5) - math.log(0.75)) / 2, places=6)

    def test_complementary_and_redundant_frozen_mixer_edits(self):
        inputs = np.zeros((3, 2), dtype=np.uint8)
        batch = (inputs, np.zeros(len(inputs), dtype=np.uint8))
        for table, relationship in ((0b100, "complementary"), (0b110, "redundant")):
            with self.subTest(relationship=relationship):
                model = build_programmable_classifier(2, (1,), 2, 42)
                receiver, true_cell, rival_cell = model.program.cells
                model = replace(model, program=replace(model.program, cells=(
                    replace(receiver, mixer=0, activation=table),
                    replace(true_cell, table=2),
                    replace(rival_cell, table=3),
                )))
                trainer = ArrayTrainer(model)
                mask = np.zeros_like(trainer.banks[0].mixer, dtype=np.bool_)
                mask[:, :, 0] = True
                before = (tuple(trainer.banks), trainer.head_bits)
                trainer.banks[0] = replace(trainer.banks[0], mixer=np.logical_xor(trainer.banks[0].mixer, mask))
                update = SimpleNamespace(
                    entries={"bank0.mixer": SimpleNamespace(eligible=mask)},
                    head_result=SimpleNamespace(eligible=None), dense_results=(),
                )
                snapshot = trainer.snapshot()
                recorded = probe_update(trainer, before, update, batch, batch, objective="count")
                self.assertEqual(trainer.snapshot(), snapshot)
                effect = recorded["update_batch"]
                target_gain = math.log(1.5)
                self.assertAlmostEqual(effect["actual_gain"]["count"], target_gain, places=6)
                self.assertEqual(effect["actual_movement"]["hidden_output_fractions"], [1.0])
                signed_interaction = 1 if relationship == "complementary" else -1
                self.assertAlmostEqual(effect["interaction"]["sampled_interaction"]["count"],
                                       signed_interaction * target_gain, places=6)

    def test_restoring_identity_and_representation_are_read_only(self):
        model = build_programmable_classifier(2, (2, 2), 2, 42, initialization="identity")
        batch = (np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.uint8), np.array([0, 1, 0, 1]))
        trainer = ArrayTrainer(model)
        snapshot = trainer.snapshot()
        assessment = restore_identity(trainer, model, (batch,))
        self.assertEqual(assessment["accuracy_drop"], 0)
        self.assertEqual(assessment["count_ce_increase"], 0)
        self.assertEqual(assessment["bank2_mixer_edits_relative_to_identity"], 0)
        current = representation(trainer, batch)
        self.assertEqual(current["banks"][0]["distinct_representations"],
                         current["banks"][1]["distinct_representations"])
        self.assertEqual(trainer.snapshot(), snapshot)
