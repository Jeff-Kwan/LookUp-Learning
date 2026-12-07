import unittest

from experiments.step03_tasks import Task
from experiments.step04_perturbations import (
    analyze_snapshot,
    flip_entries,
    functional_damage,
    hamming,
    pair_interaction,
    population_error,
    vote_change,
)
from lrp import Cell, Program, forward, select_outputs, truth_table_inputs
from lrp.overparameterization import expand_program


class LandscapeTests(unittest.TestCase):
    def test_joint_flips_and_observed_loss(self):
        program = Program(
            2, (Cell(0x00, (0, 1, 1)), Cell(0x00, (0, 1, 1)), Cell(0x66, (2, 3, 0))), (4,)
        )
        inputs = truth_table_inputs(2)

        def evaluate(entries):
            changed = flip_entries(program, entries)
            return select_outputs(changed, forward(changed, inputs, 4))

        before = evaluate([])
        left = evaluate([(2, 0)])
        right = evaluate([(3, 0)])
        together = evaluate([(2, 0), (3, 0)])
        self.assertEqual((before, left, right, together), ((0,), (1,), (1,), (0,)))
        self.assertEqual(evaluate([(2, 0), (2, 1)]), (3,))
        self.assertEqual(functional_damage(before, left, 4), 0.25)
        self.assertEqual(hamming(left, (15,), 0b0010), 1)
        losses = [hamming(pred, (15,), 0b0011) for pred in (before, left, right, together)]
        self.assertEqual(losses, [2, 1, 1, 2])
        self.assertEqual(pair_interaction(*losses), 2)

    def test_snapshot_reports_exact_global_interaction(self):
        base = Program(
            2, (Cell(0x00, (0, 1, 1)), Cell(0x00, (0, 1, 1)), Cell(0x66, (2, 3, 0))), (4,)
        )
        arch = expand_program(base, 1)
        task = Task("xor", "probe", base, truth_table_inputs(2), (15,), 4, 0b0011, 0b1100, "free", {})
        measurement = analyze_snapshot(
            arch,
            task,
            {"tables": [0, 0, 0x66], "proposed_tables": [1, 1, 0x66], "step": 0},
            seed=10,
            flip_budget=24,
            pair_budget=3,
            influence_budget=3,
            global_entry_limit=2,
        )
        self.assertEqual(measurement["flip_sampling"], "exhaustive")
        self.assertEqual(measurement["utilization"]["influential_sampled_cells"], 3)
        effect = measurement["global_update"]
        self.assertEqual(effect["loss_delta"], 0)
        self.assertEqual(effect["changed_entries"], 2)
        self.assertEqual(effect["normalized_interaction"], 1.0)

    def test_population_error_counts_masked_per_member_mismatches(self):
        members = ((0, 1, 2), (3, 4, 5))
        trace = (0b0011, 0b0101, 0b1001, 0b0100, 0b0000, 0b0101)
        targets = (0b0001, 0b0100)
        observed = 0b0101
        self.assertEqual(population_error(members, trace, targets, observed), 3)

    def test_vote_boundary_and_variance_against_per_row_arithmetic(self):
        old = (0b0011, 0b0101, 0b1001)
        new = (0b0010, 0b0011, 0b1001)
        output = vote_change(((0, 1, 2),), old, new, ((3, 1, 1, 1),))
        self.assertAlmostEqual(output["mean_vote_change"], -1 / 12)
        self.assertAlmostEqual(output["mean_absolute_vote_change"], 1 / 4)
        self.assertAlmostEqual(output["vote_change_variance"], 11 / 144)
        self.assertEqual(output["flat_boundary_crossings"], 1)

        complementary = vote_change(((0, 1, 2),), (1, 0, 0), (0, 1, 0), ((1,),))
        self.assertEqual(complementary["mean_absolute_vote_change"], 0)
        self.assertEqual(complementary["opposing_member_change_fraction"], 1)
