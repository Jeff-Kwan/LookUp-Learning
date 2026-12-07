from dataclasses import replace
import unittest

from experiments.step02_learning import METHODS, _train
from experiments.step02_tasks import tasks


class LearningProtocolTests(unittest.TestCase):
    def test_holdout_labels_never_change_training_or_model_selection(self):
        task = next(task for task in tasks() if task.name == "random9_partial")
        relabeled = replace(task, target=task.target ^ task.held_out)
        for method in METHODS:
            with self.subTest(method=method):
                a = _train(task, method, "accepted", 20262000, 3, 200)
                b = _train(relabeled, method, "accepted", 20262000, 3, 200)
                for key in (
                    "initial_loss", "final_training_loss_steps", "best_training_loss_steps",
                    "final_training_loss_work", "best_training_loss_work",
                    "sweeps_to_zero", "work", "metrics", "curve",
                ):
                    self.assertEqual(a[key], b[key])
                for key in ("held_out_loss_steps", "held_out_loss_work"):
                    self.assertEqual(a[key] + b[key], task.held_out.bit_count())

    def test_over_budget_candidate_cannot_improve_work_endpoint(self):
        task = next(task for task in tasks() if task.name == "xor_trap")
        run = _train(task, "relational", "accepted", 20262000, 1, 1)
        self.assertEqual(run["best_training_loss_steps"], 0)
        self.assertEqual(run["best_training_loss_work"], run["initial_loss"])
        self.assertGreater(run["curve"][0][0], 1)
