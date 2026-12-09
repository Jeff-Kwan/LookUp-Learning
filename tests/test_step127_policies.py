"""Reference, proposal, and behavior-memory checks for Step 12.7 controls."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

try:
    import numpy as np
except ModuleNotFoundError:
    np = None

if np is not None:
    from experiments.step122_checkpoint import load_checkpoint, save_checkpoint
    from experiments.step123_diagnostics import _adaptation_fingerprint
    from experiments.step126_geometry import Interventions
    from experiments.step126_learning import _phase, losses, trainer_for
    from experiments.step126_tasks import initial_model, tasks
    from experiments.step127_policies import BehaviorHistory, StudyTrainer, elementary_changes, score_gains


@unittest.skipUnless(np is not None, "NumPy is required for Step 12.7 policies")
class BehaviorPolicyTests(unittest.TestCase):
    def test_selected_score_geometry_agrees_with_complete_execution(self):
        for name in ("teacher", "triangle"):
            task = tasks()[name]
            learner = StudyTrainer(initial_model(task, 8, 42))
            assay = Interventions(learner, task.inputs, task.targets)
            keys = assay.parameters[::5]
            changes, hidden, units = elementary_changes(learner, assay.trace, keys)
            pick = [assay.index[key] for key in keys]
            np.testing.assert_array_equal(changes, assay.score_jacobian[:, pick])
            np.testing.assert_array_equal(hidden, assay.hidden_delta[:, pick])
            np.testing.assert_array_equal(units, assay.units[pick])
            exact = [(assay.loss - assay.apply([key]).loss).mean() for key in keys]
            np.testing.assert_allclose(score_gains(assay.scores, changes, task.targets), exact, atol=2e-16)

    def test_simultaneous_matches_reference_on_every_update(self):
        for name in ("teacher", "triangle"):
            task = tasks()[name]
            model = initial_model(task, 16, 42)
            reference = trainer_for(model, threshold=2)
            learner = StudyTrainer(model, mode="simultaneous")
            for _ in range(15):
                r = reference.step((task.inputs, task.targets))
                u = learner.step((task.inputs, task.targets))
                for family in r.entries:
                    np.testing.assert_array_equal(r.entries[family].accepted, u.entries[family].accepted)
                self.assertEqual(_adaptation_fingerprint(learner), _adaptation_fingerprint(reference))
                self.assertEqual(learner.snapshot(), reference.snapshot())
                self.assertEqual(u.selection["objective_evaluations"], 0)

    def test_supported_selection_reset_and_strict_module_fallback(self):
        task = tasks()["triangle"]
        model = initial_model(task, 16, 42)
        for mode in ("serial", "module"):
            learner = StudyTrainer(model, mode=mode)
            fallback = False
            for _ in range(12):
                geometry = Interventions(learner, task.inputs, task.targets)
                u = learner.step((task.inputs, task.targets))
                current = learner.forward(task.inputs).head.scores
                np.testing.assert_array_equal(u.after_scores, current)
                for name, fit in u.entries.items():
                    self.assertFalse(np.any(fit.accepted & ~fit.eligible))
                    self.assertTrue(np.all(fit.moments.squared[fit.accepted] == 0))
                if u.accepted_keys:
                    actual = geometry.loss - losses(current, task.targets)
                    self.assertGreater(actual.mean(), 0)
                    modules = [geometry.units[geometry.index[key]] for key in u.accepted_keys]
                    self.assertEqual(len(set(modules)), len(modules))
                    if mode == "serial":
                        self.assertEqual(len(u.accepted_keys), 1)
                if u.selection["fallback"]:
                    fallback = True
                    self.assertGreater(len(u.proposed_keys), 1)
                    self.assertEqual(len(u.accepted_keys), 1)
                    self.assertLessEqual(u.selection["proposed_fitting_gain"], 0)
                    gains = [(geometry.loss - geometry.apply([key]).loss).mean() for key in u.proposed_keys]
                    self.assertAlmostEqual(u.selection["accepted_fitting_gain"], max(gains), places=14)
            if mode == "module":
                self.assertTrue(fallback)

    def test_oracle_selects_best_and_exports_compatible_phase_without_memory(self):
        task = tasks()["triangle"]
        module = StudyTrainer(initial_model(task, 8, 42), mode="oracle")
        assay = Interventions(module, task.inputs, task.targets)
        u = module.step((task.inputs, task.targets))
        phase = _phase(u, 1, 0, len(task.inputs), {})
        self.assertEqual(phase["committed"], 1)
        self.assertFalse(module.adaptation.states)
        self.assertEqual(u.selection["objective_evaluations"], len(assay.parameters))
        expected = -assay.loss_jacobian.mean(axis=0)
        self.assertAlmostEqual(expected.max(), u.selection["accepted_fitting_gain"], places=14)

    def test_square_before_accumulating_same_encoded_row(self):
        memory = BehaviorHistory.empty(2, 2)
        x = np.array([[0, 1], [0, 1], [1, 0], [0, 1]], dtype=np.uint8)
        q = np.array([[1., 2.], [-1., 3.], [.5, 0.], [3., -2.]])
        updated = memory.observe(x, q)
        np.testing.assert_array_equal(updated.signed, [[3, 3], [.5, 0]])
        np.testing.assert_array_equal(updated.squared, [[11, 17], [.25, 0]])
        m, v = updated.reconstruct(np.array([[1, -1], [-1, 0]]), np.array([0, 1]))
        np.testing.assert_array_equal(m, [2.5, -3])
        np.testing.assert_array_equal(v, [11.25, 17])
        np.testing.assert_array_equal(updated.reset([0]).signed, [[0, 3], [0, 0]])

    def test_behavior_resume_and_matched_reset_trajectory(self):
        task = tasks()["triangle"]
        model = initial_model(task, 16, 42)
        behavioral = StudyTrainer(model, history="behavior")
        matched = StudyTrainer(model, history="module_reset")
        for _ in range(10):
            a = behavioral.step((task.inputs, task.targets))
            b = matched.step((task.inputs, task.targets))
            self.assertEqual(a.accepted_keys, b.accepted_keys)
            self.assertEqual(a.selection["hidden_history_reset_modules"], b.selection["hidden_history_reset_modules"])
            for module in a.selection["hidden_history_reset_modules"]:
                self.assertFalse(np.any(behavioral.behavior_history.squared[:, module]))
                for name in ("bank0.mixer", "bank0.receiving"):
                    self.assertFalse(np.any(matched.adaptation.states[name].squared[module]))
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "behavior.npz"
            save_checkpoint(file, behavioral, {"policy": "statistical", "threshold": 2}, {}, {}, [])
            saved = load_checkpoint(file)
            resumed = StudyTrainer(saved.model, threshold=2, state=saved.state, adaptation=saved.adaptation,
                                   history="behavior")
            self.assertEqual(_adaptation_fingerprint(behavioral), _adaptation_fingerprint(resumed))
            for _ in range(5):
                left = behavioral.step((task.inputs, task.targets))
                right = resumed.step((task.inputs, task.targets))
                self.assertEqual(left.accepted_keys, right.accepted_keys)
                self.assertEqual(behavioral.snapshot(), resumed.snapshot())
                self.assertEqual(_adaptation_fingerprint(behavioral), _adaptation_fingerprint(resumed))
