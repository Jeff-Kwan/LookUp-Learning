"""Verify exact defects, constructive changes, and retention at a planted bit."""

from types import SimpleNamespace
import unittest

try:
    import numpy as np
except ModuleNotFoundError:
    np = None

if np is not None:
    from experiments.step126_geometry import Interventions, flip_model, packed_scores
    from experiments.step126_learning import trainer_for
    from experiments.step126_repair import FAMILIES, _measurement, _retained_state, _score_outcome, plant
    from experiments.step126_tasks import tasks


@unittest.skipUnless(np is not None, "NumPy is required for synthetic repair tests")
class RepairTests(unittest.TestCase):

    def setUp(self):
        self.task = tasks()["teacher"]
        self.model = self.task.teacher
        self.assay = Interventions(trainer_for(self.model, threshold=2), self.task.inputs, self.task.targets)

    def test_constructive_defects_and_target_change(self):
        labels = self.task.targets
        for family in FAMILIES:
            with self.subTest(family=family):
                address, region, predictions = plant(self.assay, labels, family=family)
                damaged = flip_model(self.model, [address])
                damaged_scores = packed_scores(damaged, self.task.inputs)[1]
                np.testing.assert_array_equal(damaged_scores.argmax(axis=1), predictions)
                np.testing.assert_array_equal(region, predictions != labels)
                self.assertGreater(region.sum(), 0)
                self.assertLess(region.sum(), len(labels))
                self.assertEqual(flip_model(damaged, [address]), self.model)
                initial = _score_outcome(damaged_scores, labels)
                inverse = _measurement(_score_outcome(self.assay.scores, labels), initial, labels, region)
                self.assertAlmostEqual(inverse["gain"], inverse["improvement"] - inverse["harm"], places=15)
                self.assertEqual(inverse["repair_accuracy"], 1)
                self.assertEqual(inverse["preservation_new_errors"], 0)
        key, region, labels = plant(self.assay, labels, family="bank0.receiving", specification=True)
        revised_scores = packed_scores(flip_model(self.model, [key]), self.task.inputs)[1]
        np.testing.assert_array_equal(revised_scores.argmax(axis=1), labels)
        np.testing.assert_array_equal(region, labels != self.task.targets)

    def test_external_edit_resets_only_same_address(self):
        trainer = trainer_for(self.model, threshold=2)
        trainer.step((self.task.inputs, self.task.targets))
        model, state = trainer.snapshot()
        payload = trainer.adaptation.to_payload(arrays=True)
        key = ("bank0.receiving", 2)
        revised = flip_model(model, [key])
        checkpoint = SimpleNamespace(state=state, adaptation=payload)
        pressure, retained = _retained_state(checkpoint, revised, key)
        self.assertEqual(pressure.program, revised.program)
        self.assertEqual(pressure.pressures, state.pressures)
        for name, memory in payload["families"].items():
            for part, values in memory.items():
                after = retained["families"][name][part]
                expected = values.flatten()
                if name == key[0]:
                    expected[key[1]] = -512 if part == "exponent" else 0
                    self.assertFalse(np.shares_memory(after, values))
                np.testing.assert_array_equal(after.flatten(), expected)
