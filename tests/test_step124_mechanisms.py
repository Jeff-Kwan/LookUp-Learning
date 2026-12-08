"""Check exact switching and restart behavior in the healthy shallow controls."""

from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("mechanism checks require NumPy") from None

from experiments.step122_checkpoint import load_checkpoint, save_checkpoint
from experiments.step123_interference import _frozen_families
from experiments.step123_priority import calibrate
from experiments.step124_learning import Condition, trainer_for
from experiments.step124_mechanisms import (ForgettingCondition, PriorityCondition, TrackedCommitment,
                                             _forgetting_factory, _priority_factory, _stage_fork)
from lcl.adaptation import GlobalAdaptation, ScaledMoments
from lcl.architecture import build_programmable_classifier


class HealthyMechanismTests(unittest.TestCase):
    def test_expected_counts_leave_sampled_updates_and_resets_unchanged(self):
        family = {"entries": (np.zeros(3, dtype=bool), ScaledMoments(
            np.array([6, 4, -3], dtype=np.float32), np.full(3, 4, dtype=np.float32), np.zeros(3, dtype=np.int16)
        ))}
        for method, eta, expected in (("fixed", .3, .6), ("evidence", 1, -np.expm1(-1))):
            with self.subTest(method=method):
                original = GlobalAdaptation(threshold=2, eta=eta, commitment=method)
                tracked = TrackedCommitment(threshold=2, eta=eta, commitment=method)
                control_fit = original.step(family)["entries"]
                measured_fit = tracked.step(family)["entries"]
                self.assertAlmostEqual(measured_fit.metrics["expected_commits_given_current_trace"], expected)
                np.testing.assert_array_equal(measured_fit.accepted, control_fit.accepted)
                self.assertEqual(tracked.to_payload(), original.to_payload())
                restored = TrackedCommitment.from_payload(tracked.to_payload(arrays=True))
                np.testing.assert_array_equal(restored.step(family)["entries"].accepted,
                                              tracked.step(family)["entries"].accepted)

    def test_exposure_fork_preserves_starting_history_and_exact_continuation_at_h2(self):
        control = Condition("shallow5-42", width=5)
        case = ForgettingCondition("shallow5-forgetting-42", width=5)
        model = build_programmable_classifier(6, (5,), 3, 42)
        trainer = trainer_for(control, model)
        rng = np.random.default_rng(124)
        data = [(rng.integers(0, 2, (n, 6), dtype=np.uint8), rng.integers(0, 3, n, dtype=np.uint8))
                for n in (23, 19, 5)]
        trainer.step(data[0])
        before = trainer.snapshot(), trainer.adaptation.to_payload()
        with TemporaryDirectory() as directory:
            source, branch = (Path(directory, f"{name}.npz") for name in ("source", "branch"))
            save_checkpoint(source, trainer, asdict(control), {}, {"source": 1}, ({"examples": 23},))
            saved = load_checkpoint(source, configuration=asdict(control))
            _stage_fork(case, saved, SimpleNamespace(metadata={}), branch, resume=False)
            fork = load_checkpoint(branch, configuration=asdict(case))
            continuous = _forgetting_factory(case, fork.model, state=fork.state, adaptation=fork.adaptation)
            continuous.step(data[1])
            save_checkpoint(branch, continuous, asdict(case), {}, fork.initial, (*fork.history, {"examples": 19}))
            restored = load_checkpoint(branch, configuration=asdict(case))
            resumed = _forgetting_factory(case, restored.model, state=restored.state, adaptation=restored.adaptation)
            live, resumed_fit = continuous.step(data[2]), resumed.step(data[2])
        for family in live.entries:
            np.testing.assert_array_equal(live.entries[family].accepted, resumed_fit.entries[family].accepted)
        self.assertEqual(continuous.snapshot(), resumed.snapshot())
        self.assertEqual(continuous.adaptation.to_payload(), resumed.adaptation.to_payload())
        self.assertEqual(resumed.adaptation.examples_processed, 47)
        self.assertEqual(before, (trainer.snapshot(), trainer.adaptation.to_payload()))

    def test_basis_calibration_uses_coefficient_interventions_and_preserves_state(self):
        control = Condition("threshold5-42", width=5, basis="threshold")
        model = build_programmable_classifier(6, (5,), 3, 42)
        trainer = trainer_for(control, model)
        rng = np.random.default_rng(12)
        batch = (rng.integers(0, 2, (50, 6), dtype=np.uint8), rng.integers(0, 3, 50, dtype=np.uint8))
        trainer.step(batch)
        entries, _ = next((bits, moments) for key, bits, moments in _frozen_families(trainer, batch)
                          if key == "bank0.receiving")
        np.testing.assert_array_equal(entries, trainer.banks[0].activation ^ np.pad(
            trainer.banks[0].activation[:, :-1], ((0, 0), (1, 0))
        ))
        start = trainer.snapshot(), trainer.adaptation.to_payload()
        estimate = calibrate(trainer, (batch,))
        self.assertGreater(estimate["fixed_probability"], 0)
        self.assertLess(estimate["fixed_probability"], 1)
        self.assertEqual(start, (trainer.snapshot(), trainer.adaptation.to_payload()))
        priority = PriorityCondition("threshold5-priority-42", width=5, basis="threshold", commitment="evidence")
        armed = _priority_factory(priority, model)
        self.assertEqual(armed.basis, "threshold")
        self.assertIsInstance(armed.adaptation, TrackedCommitment)


if __name__ == "__main__":
    unittest.main()
