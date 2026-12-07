from dataclasses import replace
from random import Random
import unittest

from lrp import Cell, Program, forward
from lrp.learning import replace_tables

from experiments.step03_learning import METHODS, Work, fit_proposal, loss_of, propose, train
from experiments.step03_tasks import Task, tasks


class FixedStartTask(Task):
    def initialize(self, seed):
        return self.topology


class DagLearningTests(unittest.TestCase):
    def test_one_frozen_trace_is_used_for_full_fit(self):
        program = Program(1, (Cell(0, (0, 0, 0)), Cell(0, (1, 1, 1))), (2,))
        task = Task("test", "A", program, (0,), (1,), 1, 1, 0, "free", {})
        trace = forward(program, task.inputs, task.size)
        proposal = fit_proposal(task, program, trace, 1, "signed", (1, 2), ((0,), (1,), (1,)), Work())
        self.assertEqual(tuple(cell.table for cell in proposal.program.cells), (1, 1))
        self.assertEqual(proposal.loss, 1)
        self.assertEqual(proposal.changed_cells, 2)

    def test_fixed_point_does_not_end_at_first_cut(self):
        program = Program(1, (Cell(0, (0, 0, 0)), Cell(0xAA, (1, 1, 1))), (2,))
        task = FixedStartTask("test", "A", program, (0,), (0b10,), 2, 0b11, 0, "free", {})
        run = train(task, "consensus", "layer", 0, max_updates=100, cpu_budget=0.001, cpu_guard=0.25)
        self.assertEqual(run["updates"], 2)
        self.assertEqual(run["stop_reason"], "fixed_point_or_cycle")
        self.assertEqual(run["metrics"]["no_op"], 2)
        self.assertEqual(run["curve"][100], 1)

    def test_heldout_label_flip_only_changes_heldout_scores(self):
        task = next(task for task in tasks() if task.name == "shared_partial")
        relabeled = replace(task, targets=tuple(target ^ task.held_out for target in task.targets))
        kwargs = {"max_updates": 5, "cpu_budget": 1e-10, "cpu_guard": 1}
        for method in METHODS:
            with self.subTest(method=method):
                a = train(task, method, "full", 123, **kwargs)
                b = train(relabeled, method, "full", 123, **kwargs)
                for key in ("initial_loss", "best_updates", "best_cpu", "work", "metrics", "curve", "tables_updates"):
                    self.assertEqual(a[key], b[key])
                self.assertEqual([row[:-1] for row in a["records"]], [row[:-1] for row in b["records"]])
                bits = task.held_out.bit_count() * len(task.topology.outputs)
                self.assertEqual(a["heldout_updates"] + b["heldout_updates"], bits)


    def test_exact_greedy_matches_exhaustive_single_cell_replacements(self):
        task = next(task for task in tasks() if task.name == "shared_single")
        program = task.initialize(15)
        trace = forward(program, task.inputs, task.size)
        before = loss_of(task, program, trace, task.observed)
        greedy = propose(
            task, program, trace, before, "greedy", task.trainable(), Random(1), Work()
        )
        losses = []
        for index in task.trainable():
            for table in range(256):
                candidate = replace_tables(program, {index: table})
                signals = forward(candidate, task.inputs, task.size)
                losses.append(loss_of(task, candidate, signals, task.observed))
        self.assertEqual(greedy.loss, min(losses))
