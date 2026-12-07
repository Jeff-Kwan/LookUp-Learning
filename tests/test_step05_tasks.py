import unittest

from experiments.step05_tasks import CONFIRMATION_SEEDS, study_tasks, teacher_witness, verify_embedding
from lrp import forward, select_outputs
from lrp.overparameterization import expand_program


class Step05TaskTests(unittest.TestCase):
    def test_confirmation_teachers_are_distinct_and_embed(self):
        tasks = study_tasks()
        a, b = (tasks[name] for name in CONFIRMATION_SEEDS)
        self.assertNotEqual(a.targets, b.targets)
        self.assertNotEqual(a.targets, tasks["shared_reconvergent"].targets)
        self.assertNotEqual(b.targets, tasks["shared_reconvergent"].targets)
        for task in (a, b):
            with self.subTest(task=task.name):
                self.assertTrue(all(cell.table == 0 for cell in task.topology.cells))
                self.assertEqual(task.metadata["teacher_metrics"]["essential_input_union_count"], 9)
                witness = teacher_witness(task)
                self.assertEqual(select_outputs(witness, forward(witness, task.inputs, task.size)), task.targets)
                architecture = expand_program(task.topology, 9, "interconnected", "flat", routing_seed=4041)
                measured = verify_embedding(task, architecture)
                self.assertEqual(measured["trainable"], 45)
                self.assertEqual(measured["structurally_active_trainable"], 45)
