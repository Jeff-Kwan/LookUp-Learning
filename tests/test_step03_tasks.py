"""Correctness checks for the deterministic Step 3 teacher benchmarks."""

from random import Random
import unittest

from experiments.step02_tasks import tasks as step02_tasks
from experiments.step03_tasks import tasks
from lrp import batch_mask


class Step03TaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = {task.name: task for task in tasks()}

    def test_ripple_adders_match_integer_addition_on_every_row(self):
        for width, name in ((1, "half_adder"), (2, "adder2"), (4, "adder4")):
            task = self.tasks[name]
            low_mask = batch_mask(width)
            for row in range(task.size):
                value = sum(((column >> row) & 1) << bit for bit, column in enumerate(task.targets))
                self.assertEqual(value, (row & low_mask) + (row >> width), (name, row))
            for bit in range(1, width):
                carry = 2 * width + 2 * bit - 1
                self.assertEqual(
                    task.topology.cells[2 * bit].sources, (bit, width + bit, carry)
                )
                self.assertEqual(
                    task.topology.cells[2 * bit + 1].sources, (bit, width + bit, carry)
                )
        full = self.tasks["full_adder"]
        for row in range(full.size):
            value = sum(((column >> row) & 1) << bit for bit, column in enumerate(full.targets))
            self.assertEqual(value, row.bit_count())

    def test_step02_control_keeps_targets_routing_and_initialization(self):
        previous = {task.name: task for task in step02_tasks()}
        seed = 20262031
        for name in ("parity4", "parity9", "nested_and_or", "random4", "parity9_free"):
            old, new = previous[name], self.tasks[name]
            self.assertEqual(new.targets, (old.target,))
            self.assertEqual(new.initialize(seed), old.initialize(seed))
            self.assertEqual(new.trainable(), old.trainable())
            self.assertEqual(new.mode, old.mode)

    def test_shared_targets_depend_on_the_hidden_inputs(self):
        task = self.tasks["shared_single"]
        self.assertEqual(task.metadata["shared_hidden_across_outputs"], [7])
        self.assertEqual(task.metadata["active_cell_fan_out_histogram"], {0: 2, 2: 1})
        self.assertEqual(
            task.metadata["teacher_metrics"]["essential_inputs_by_output"],
            [[0, 1, 2, 3, 4], [0, 1, 2, 5, 6]],
        )
        self.assertEqual(task.metadata["teacher_metrics"]["output_ones"], [64, 64])

    def test_layered_teachers_keep_same_topology_for_matched_filter(self):
        uniform = self.tasks["dag_w4_d2_uniform"]
        filtered = self.tasks["dag_w4_d2"]
        self.assertEqual(uniform.topology, filtered.topology)
        self.assertNotEqual(uniform.targets, filtered.targets)
        self.assertEqual(uniform.metadata["teacher_generation"]["teacher_draw"], 1)
        self.assertGreater(filtered.metadata["teacher_generation"]["teacher_draw"], 1)
        self.assertIn(256, uniform.metadata["teacher_metrics"]["output_ones"])
        for task in self.tasks.values():
            if task.metadata["teacher_generation"]["kind"] != "filtered_uniform":
                continue
            train_targets = [target & task.observed for target in task.targets]
            size = task.observed.bit_count()
            self.assertTrue(all(size <= 8 * target.bit_count() <= 7 * size for target in train_targets))
            unique = {min(target, target ^ task.observed) for target in train_targets}
            self.assertEqual(len(unique), len(task.targets))

    def test_sampled_inputs_are_pairwise_distinct_and_masks_are_disjoint(self):
        for name in ("shared_partial", "dag_w8_d4_sampled"):
            task = self.tasks[name]
            self.assertNotEqual(task.held_out, 0)
            self.assertEqual(task.observed & task.held_out, 0)
            self.assertEqual(task.observed | task.held_out, batch_mask(task.size))
            rows = [
                sum(((column >> row) & 1) << bit for bit, column in enumerate(task.inputs))
                for row in range(task.size)
            ]
            self.assertEqual(len(rows), len(set(rows)))
            if task.metadata["dataset"]["kind"] != "complete":
                self.assertEqual(rows, task.metadata["dataset"]["row_indices"])
                self.assertEqual(task.observed.bit_count(), 256)
                self.assertEqual(task.held_out.bit_count(), 256)
                self.assertIsNone(task.metadata["teacher_metrics"]["essential_inputs_by_output"])

    def test_student_initialization_draws_every_table_from_seed(self):
        task = self.tasks["shared_reconvergent"]
        student = task.initialize(19)
        rng = Random(19)
        self.assertEqual(
            [cell.table for cell in student.cells],
            [rng.randrange(256) for _ in task.topology.cells],
        )
        self.assertTrue(all(cell.table == 0 for cell in task.topology.cells))
        self.assertEqual(student.outputs, task.topology.outputs)
