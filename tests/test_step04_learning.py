from dataclasses import replace
import unittest

from lrp import Cell, Program
from lrp.learning import replace_tables
from lrp.overparameterization import expand_program

from experiments.step03_tasks import Task
from experiments.step04_learning import (
    ACCEPTED,
    BECAME_CORRECT,
    BECAME_INCORRECT,
    CANDIDATE_LOGICAL,
    CANDIDATE_OBJECTIVE,
    CHANGED_PREDICTIONS,
    CPU_SECONDS,
    SCORE_CHANGE,
    SCORE_VARIANCE,
    train,
)
from experiments.step04_tasks import study_tasks


def tiny_task(program, inputs, targets, size, observed):
    return Task("test", "A", program, inputs, targets, size, observed, 0, "free", {})


class StepFourTrainingTests(unittest.TestCase):
    def test_global_proposals_use_the_same_frozen_trace(self):
        program = Program(1, (Cell(0, (0, 0, 0)), Cell(0xAA, (1, 1, 1))), (2,))
        task = tiny_task(program, (0,), (1,), 1, 1)
        architecture = expand_program(program, 1)
        result = train(task, architecture, initial_program=program, snapshots=True)
        initial = result["snapshots"]["0"]
        self.assertEqual(initial["tables"], (0, 0xAA))
        # The readout updates pattern zero using the old hidden activation.
        self.assertEqual(initial["proposed_tables"], (1, 0xAB))
        self.assertEqual(result["updates"], 1)
        record = result["records"][0]
        self.assertTrue(record[ACCEPTED])
        self.assertEqual(record[CANDIDATE_LOGICAL], 0)
        self.assertEqual(record[CHANGED_PREDICTIONS], 1)
        self.assertEqual(record[BECAME_CORRECT], 1)
        self.assertEqual(record[BECAME_INCORRECT], 0)
        self.assertEqual((record[SCORE_CHANGE], record[SCORE_VARIANCE]), (1, 0))

    def test_layer_repeat_requires_the_same_cut_position(self):
        program = Program(1, (Cell(0, (0, 0, 0)), Cell(0xAA, (1, 1, 1))), (2,))
        task = tiny_task(program, (0,), (2,), 2, 3)
        result = train(task, expand_program(program, 1), schedule="layer", initial_program=program)
        self.assertEqual(result["updates"], 2)
        self.assertEqual(result["stop_reason"], "nonzero_fixed_point")
        self.assertEqual(result["metrics"]["no_op"], 2)
        self.assertEqual(result["curve"][100], (1, 1))
        self.assertEqual(result["endpoints_cpu"]["0.1"]["objective"], 1)

    def test_population_selection_uses_population_loss_even_when_decoded_is_exact(self):
        base = Program(1, (Cell(0, (0, 0, 0)),), (1,))
        task = tiny_task(base, (0,), (1,), 1, 1)
        for mode in ("tree", "flat", "population"):
            with self.subTest(mode=mode):
                architecture = expand_program(base, 3, aggregation=mode)
                starting = replace_tables(architecture.template, {1: 1, 2: 1})
                result = train(task, architecture, initial_program=starting, snapshots=True)
                self.assertEqual(result["initial_logical"], 0)
                self.assertEqual(result["initial_population"], 1)
                self.assertEqual(result["updates"], int(mode == "population"))
                self.assertEqual(result["terminal"]["population"], int(mode != "population"))
                if mode == "population":
                    self.assertEqual(result["records"][0][CANDIDATE_OBJECTIVE], 0)
                    self.assertEqual(result["records"][0][SCORE_CHANGE], 1 / 3)

    def test_heldout_label_changes_leave_all_three_training_traces_unchanged(self):
        task = study_tasks()["shared_partial"]
        modified = replace(task, targets=tuple(target ^ task.held_out for target in task.targets))
        for mode in ("tree", "flat", "population"):
            with self.subTest(mode=mode):
                architecture = expand_program(task.topology, 3, "interconnected", mode)
                a = train(task, architecture, max_updates=8, cpu_budgets=(1e-10,), snapshots=True)
                b = train(modified, architecture, max_updates=8, cpu_budgets=(1e-10,), snapshots=True)
                self.assertEqual(a["snapshots"], b["snapshots"])
                without_time = lambda rows: [row[:CPU_SECONDS] + row[CPU_SECONDS + 1:] for row in rows]
                self.assertEqual(without_time(a["records"]), without_time(b["records"]))
                self.assertEqual(
                    a["endpoint_updates"]["heldout"] + b["endpoint_updates"]["heldout"],
                    len(task.targets) * task.held_out.bit_count(),
                )

    def test_fixed_majority_tables_survive_every_update(self):
        task = study_tasks()["shared_reconvergent"]
        architecture = expand_program(task.topology, 3, "interconnected")
        result = train(task, architecture, max_updates=12, snapshots=True)
        expected = (0xE8,) * architecture.fixed_count
        for snapshot in result["snapshots"].values():
            for key in ("tables", "proposed_tables"):
                if key in snapshot:
                    self.assertEqual(snapshot[key][-architecture.fixed_count:], expected)


if __name__ == "__main__":
    unittest.main()
