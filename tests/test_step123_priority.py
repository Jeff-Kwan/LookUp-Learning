"""Probability, current gating, and deterministic continuation for support priority."""

from dataclasses import asdict
import json
from math import expm1
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("evidence-priority tests require NumPy") from None

from experiments.step122_checkpoint import load_checkpoint, save_checkpoint
from experiments.step123_priority import PriorityCondition, _factory, calibrate, validate_deterministic_reference
from lcl.adaptation import GlobalAdaptation, ScaledMoments, evidence_priority_probability
from lcl.architecture import build_programmable_classifier


class EvidencePriorityTests(unittest.TestCase):
    def test_reference_validation_rejects_unmatched_order_or_prefix(self):
        condition = {"name": "deterministic-fixture", "batch": 128}
        dataset = {"order_seeds": [0, 1, 2, 3, 4], "train_order_sha256": ["a", "b", "c", "d", "e"]}
        epoch = {"validation": {}, "training": {}, "representation": {}, "batches": []}
        calibration = SimpleNamespace(configuration=condition, history=[epoch.copy()])
        archive = {"datasets": {"128": dataset}, "runs": [{"configuration": condition, "history": [epoch] * 5}]}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "reference.json"
            path.write_text(json.dumps(archive), encoding="utf-8")
            self.assertTrue(validate_deterministic_reference(path, calibration, dataset)["first_epoch_replay_exact"])
            with self.assertRaisesRegex(ValueError, "different data schedule"):
                validate_deterministic_reference(path, calibration, {**dataset, "order_seeds": [0, 1, 2, 3, 5]})
            calibration.history[0]["validation"] = {"accuracy": 0}
            with self.assertRaisesRegex(ValueError, "archived validation"):
                validate_deterministic_reference(path, calibration, dataset)

    def test_expected_mask_uses_shared_gate_and_resets_only_committed_entries(self):
        before = ScaledMoments(np.array([0, 0, 0, 5, 5, 0], dtype=np.float32),
                              np.array([0, 0, 0, 1, 1, 0], dtype=np.float32),
                              np.array([-512, -512, -512, 0, 0, -512], dtype=np.int16))
        current = ScaledMoments(np.array([2, 3, 7, -1, 0, 1], dtype=np.float32),
                               np.array([1, 1, 1, 1, 0, 1], dtype=np.float32),
                               np.array([0, 0, 0, 0, -512, 0], dtype=np.int16))
        bits = np.zeros(6, dtype=np.uint8)
        seed = 123
        adapter = GlobalAdaptation(threshold=2, eta=1, seed=seed, commitment="evidence")
        adapter.states = {"LUT": before}
        fit = adapter.step({"LUT": (bits, current)})["LUT"]
        draws = np.random.default_rng(seed).random(bits.shape, dtype=np.float32)
        expected_probability = [0, -expm1(-1), -expm1(-5), 0, 0, 0]
        expected_acceptance = draws < expected_probability
        np.testing.assert_array_equal(fit.eligible, [True, True, True, False, False, False])
        np.testing.assert_array_equal(fit.accepted, expected_acceptance)
        self.assertTrue(expected_acceptance.any())
        np.testing.assert_array_equal(fit.bits, bits ^ expected_acceptance)
        np.testing.assert_array_equal(fit.moments.signed, np.where(expected_acceptance, 0, before.signed + current.signed))
        np.testing.assert_array_equal(fit.moments.squared, np.where(expected_acceptance, 0, before.squared + current.squared))
        np.testing.assert_allclose(evidence_priority_probability(np.array([1, 2, 3, 7], dtype=np.float32), 2),
                                   [0, 0, -expm1(-1), -expm1(-5)], rtol=2e-7)

    def test_payload_preserves_default_format_and_resumes_evidence_draws(self):
        configuration = PriorityCondition("priority-test", depth=2, width=6, threshold=1, commitment="evidence")
        model = build_programmable_classifier(10, (6, 6), 3, 42, initialization="identity")
        a = _factory(configuration, model)
        rng = np.random.default_rng(123)
        batches = [(rng.integers(0, 2, (48, 10), dtype=np.uint8), rng.integers(0, 3, 48, dtype=np.intp))
                   for _ in range(4)]
        a.step(batches[0])
        match = calibrate(a, batches[1:3])
        self.assertTrue(match["checkpoint_unchanged"])
        self.assertAlmostEqual(match["expected_commits_per_arm"],
                               sum(row["fixed_expected_commits"] for row in match["batches"]))
        self.assertNotIn("commitment", GlobalAdaptation().to_payload())
        with TemporaryDirectory() as directory:
            path = Path(directory) / "priority.npz"
            save_checkpoint(path, a, asdict(configuration), {}, {}, [])
            saved = load_checkpoint(path, configuration=asdict(configuration))
        b = _factory(configuration, saved.model, state=saved.state, adaptation=saved.adaptation)
        self.assertEqual(saved.adaptation["commitment"], "evidence")
        for batch in batches[1:]:
            previous, resumed = a.step(batch), b.step(batch)
            for name in previous.entries:
                np.testing.assert_array_equal(previous.entries[name].accepted, resumed.entries[name].accepted)
        self.assertEqual(a.snapshot(), b.snapshot())
        self.assertEqual(a.adaptation.to_payload(), b.adaptation.to_payload())
