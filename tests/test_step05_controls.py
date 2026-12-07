import unittest

from experiments.step05_controls import evaluate_ensembles
from experiments.step05_tasks import study_tasks, teacher_witness


class Step05EnsembleTests(unittest.TestCase):
    def test_flat_ensemble_controls_group_unselected_members_and_count_cpu(self):
        task = study_tasks()["shared_partial"]
        table_vector = tuple(cell.table for cell in teacher_witness(task).cells)
        condition = (task.name, "hard", "guarded", 1)
        members = [(seed, table_vector, float(seed)) for seed in (4, 2, 3, 1)]
        rows = evaluate_ensembles({task.name: task}, {condition: members}, 4041, factors=(3,))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["seeds"], [1, 2, 3])
        self.assertEqual(rows[0]["sum_member_training_cpu_seconds"], 6.0)
        self.assertEqual(rows[0]["training_errors"], 0)
        self.assertEqual(rows[0]["heldout_errors"], 0)
