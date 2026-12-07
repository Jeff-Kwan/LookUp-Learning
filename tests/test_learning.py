import unittest

from lrp import Cell, Program, forward, hamming_loss, select_outputs, truth_table_inputs
from lrp.learning import fit_updates, parameter_oracle, replace_tables


class LearningTests(unittest.TestCase):
    def test_simultaneous_updates_use_the_frozen_inputs(self):
        program = Program(1, (Cell(0, (0, 0, 0)), Cell(0, (1, 1, 1))), (2,))
        inputs = (1,)
        trace = forward(program, inputs, 1)
        preferences = {1: (0, 1), 2: (0, 1)}
        simultaneous = fit_updates(program, trace, 1, 1, preferences)
        reversed_order = fit_updates(program, trace, 1, 1, dict(reversed(preferences.items())))
        self.assertEqual(simultaneous.program, reversed_order.program)
        self.assertEqual(tuple(cell.table for cell in simultaneous.program.cells), (0x80, 1))
        self.assertEqual(tuple(cell.table for cell in program.cells), (0, 0))
        self.assertEqual(simultaneous.minimum_local_error, 0)
        self.assertEqual(simultaneous.changed_cells, 2)
        self.assertEqual((simultaneous.before_loss, simultaneous.loss), (1, 1))

        first = fit_updates(program, trace, 1, 1, {1: (0, 1)}).program
        second = fit_updates(first, forward(first, inputs, 1), 1, 1, {2: (0, 1)})
        self.assertEqual(tuple(cell.table for cell in second.program.cells), (0x80, 0x80))
        self.assertEqual(second.loss, 0)

    def test_realizability_metrics_measure_conflicting_patterns(self):
        program = Program(1, (Cell(0xFF, (0, 0, 0)),), (1,))
        trace = forward(program, (0,), 4)
        result = fit_updates(program, trace, 4, 0, {1: (0b0101, 0b1010)})
        self.assertEqual(result.supervised_pairs, 4)
        self.assertEqual(result.contradictory_labels, 4)
        self.assertEqual(result.conflicting_patterns, 1)
        self.assertEqual(result.minimum_local_error, 2)
        self.assertEqual(result.changed_entries, 0)
        self.assertEqual(result.loss, 4)
        self.assertEqual(result.cell_fits[0].signal_index, 1)

    def test_local_and_parameter_fits_ignore_held_out_labels(self):
        program = Program(1, (Cell(0xFF, (0, 0, 0)),), (1,))
        inputs = (0,)
        trace = forward(program, inputs, 4)
        a = fit_updates(program, trace, 4, 0b1110, {1: (0b0001, 0b1110)}, 1)
        b = fit_updates(program, trace, 4, 0, {1: (0b1111, 0)}, 1)
        self.assertEqual(a, b)
        self.assertEqual(a.supervised_pairs, 1)
        self.assertEqual(a.contradictory_labels, 0)
        self.assertEqual(a.program.cells[0].table, 0xFE)
        self.assertEqual(a.loss, 0)
        x = parameter_oracle(program, inputs, 4, 0b1110, (1,), 1, fit_output=True)
        y = parameter_oracle(program, inputs, 4, 0, (1,), 1, fit_output=True)
        self.assertEqual(x, y)
        self.assertEqual(x.program, a.program)

    def test_single_hidden_parameter_oracle_matches_scalar_exhaustion(self):
        program = Program(4, (Cell(0xE8, (0, 1, 2)), Cell(0x80, (4, 3, 3))), (5,))
        inputs = truth_table_inputs(4)
        target = sum((example.bit_count() % 2) << example for example in range(16))
        observed = 0xFFFD
        result = parameter_oracle(program, inputs, 16, target, (4,), observed)

        def scalar_cost(table):
            return sum(
                (bool(table & (1 << (example % 8))) and example >= 8)
                != bool(target & (1 << example))
                for example in range(16)
                if observed & (1 << example)
            )

        self.assertEqual(result.loss, min(map(scalar_cost, range(256))))
        self.assertEqual(result.loss, scalar_cost(result.program.cells[0].table))
        self.assertGreater(result.loss, 0)
        self.assertEqual(result.program.cells[1], program.cells[1])
        self.assertEqual(result.evaluated_configurations, 256)
        self.assertEqual(result.packed_lut_evaluations, 512)

    def test_readout_optimization_matches_two_cell_exhaustion(self):
        program = Program(4, (Cell(0, (0, 1, 2)), Cell(0, (4, 3, 3))), (5,))
        inputs = truth_table_inputs(4)
        target = sum((example.bit_count() % 2) << example for example in range(16))
        fitted = parameter_oracle(program, inputs, 16, target, (4, 5), fit_output=True)
        exhaustive = parameter_oracle(program, inputs, 16, target, (4, 5))
        self.assertEqual((fitted.loss, exhaustive.loss), (0, 0))
        self.assertEqual(fitted.evaluated_configurations, 256)
        self.assertEqual(fitted.fitting_calls, 256)
        self.assertEqual(exhaustive.evaluated_configurations, 65_536)
        for result in (fitted, exhaustive):
            prediction, = select_outputs(result.program, forward(result.program, inputs, 16))
            self.assertEqual(result.loss, hamming_loss(prediction, target, 16))
            self.assertEqual(tuple(cell.sources for cell in result.program.cells),
                             tuple(cell.sources for cell in program.cells))

    def test_rejects_oversized_searches_and_invalid_update_inputs(self):
        program = Program(1, (Cell(0, (0, 0, 0)), Cell(0, (1, 1, 1))), (2,))
        with self.assertRaisesRegex(ValueError, "budget"):
            parameter_oracle(program, (0,), 1, 1, (1, 2), max_configurations=256)
        with self.assertRaisesRegex(ValueError, "output LUT"):
            parameter_oracle(program, (0,), 1, 1, (1,), fit_output=True)
        with self.assertRaisesRegex(ValueError, "distinct"):
            parameter_oracle(program, (0,), 1, 1, (1, 1))
        with self.assertRaisesRegex(ValueError, "cell output"):
            replace_tables(program, {0: 0xFF})
        with self.assertRaisesRegex(ValueError, "complete forward trace"):
            fit_updates(program, (0,), 1, 1, {})
        with self.assertRaisesRegex(ValueError, "disjoint"):
            fit_updates(program, (0, 0, 0), 1, 1, {1: (1, 1)})
