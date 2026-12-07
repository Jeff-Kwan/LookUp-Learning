from argparse import Namespace
from dataclasses import replace
import unittest

from experiments.step03_tasks import _make
from experiments.step05_diagnostics import cross_score_snapshot, flat_replay, landscape_snapshot, objective_menu
from lrp import Cell, Program, forward
from lrp.overparameterization import expand_program


class Step05DiagnosticsTests(unittest.TestCase):
    def setUp(self):
        base = Program(1, (Cell(0xFF, (0, 0, 0)),), (1,))
        self.task = replace(_make("toy", "control", base), observed=1, held_out=2, targets=(1,))
        self.tree = expand_program(self.task.topology, 9, "independent", "tree")

    def test_flat_replay_changes_decoder_only(self):
        # Five one votes, arranged as 3, 1, 1 across the tree's first layer.
        body = (0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0xFF, 0, 0)
        archive = body + (0xE8,) * 4
        flat, program = flat_replay(self.task, self.tree, archive)
        self.assertEqual(tuple(cell.table for cell in program.cells), body)
        self.assertEqual(flat.predict(forward(program, self.task.inputs, 2), 2), (3,))
        result = cross_score_snapshot(self.task, self.tree, {"tables": archive, "step": 0})
        self.assertEqual(result["baseline_losses"], {
            "hard": 0, "minimal": 0, "robust": 2, "population": 4,
        })

    def test_cross_scoring_hides_heldout_labels_and_preserves_all_deltas(self):
        archive = {"tables": (0,) * 9 + (0xE8,) * 4, "step": 0}
        baseline = cross_score_snapshot(self.task, self.tree, archive)
        changed = cross_score_snapshot(replace(self.task, targets=(3,)), self.tree, archive)
        for record in (baseline, changed):
            del record["diagnostic_cpu_seconds"], record["diagnostic_wall_seconds"]
        self.assertEqual(baseline, changed)
        self.assertEqual(baseline["baseline_losses"], {"hard": 1, "minimal": 5, "robust": 7, "population": 9})
        hard = baseline["proposals"]["hard"]
        self.assertEqual(hard["direct_vote_pairs_with_credit"], 0)
        self.assertEqual(hard["changed_entries"], 0)
        population = baseline["proposals"]["population"]
        self.assertEqual(population["direct_vote_pairs_with_credit"], 9)
        self.assertEqual(population["changed_entries"], 9)
        self.assertEqual(population["loss_deltas"], {"hard": -1, "minimal": -5, "robust": -7, "population": -9})
        self.assertEqual(objective_menu(3), (("hard", None), ("minimal", 2), ("population", 3)))

    def test_landscape_uses_margin_credit_and_rechecks_archived_objective(self):
        arch = expand_program(self.task.topology, 9, "independent", "flat")
        before = {
            "tables": (0,) * 9, "proposed_tables": (1,) * 9, "step": 0,
            "accepted": True, "raw_candidate_objective": 0,
        }
        settings = Namespace(seed=4, flip_budget=4, pairs_per_group=1, influence_budget=1, global_entry_limit=9)
        result = landscape_snapshot(self.task, arch, before, 5, settings)
        self.assertEqual(result["optimized_objective_loss"], 5)
        self.assertEqual(result["global_update"]["optimized_objective_delta"], -5)
        self.assertEqual(result["global_update"]["changed_entries"], 9)
        self.assertEqual(result["utilization"]["by_depth"][1]["informative_cells"], 9)
        self.assertEqual(result["utilization"]["by_depth"][1]["observed_entry_visits_histogram"], {0: 63, 1: 9})
        with self.assertRaisesRegex(ValueError, "objective does not match"):
            landscape_snapshot(self.task, arch, {**before, "raw_candidate_objective": 1}, 5, settings)
