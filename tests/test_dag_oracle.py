from random import Random
import unittest

from lrp import Cell, Program, forward, truth_table_inputs
from lrp.dag_credit import fit_signed_lut
from lrp.dag_oracle import exact_credit
from lrp.learning import replace_tables


class DAGOracleTests(unittest.TestCase):
    def test_scalar_intervention_on_masked_random_dags(self):
        rng = Random(3301)
        for _ in range(20):
            cells = tuple(
                Cell(rng.randrange(256), tuple(rng.randrange(i) for _ in range(3)))
                for i in range(3, 10)
            )
            program = Program(3, cells, (2, 3, 8, 9, 8))
            inputs = tuple(rng.getrandbits(65) for _ in range(3))
            targets = tuple(rng.getrandbits(65) for _ in program.outputs)
            masks = tuple(rng.getrandbits(65) for _ in program.outputs)
            exact = exact_credit(program, inputs, targets, 65, masks)
            for index, actual in exact.items():
                expected = []
                for row in range(65):
                    costs = []
                    for forced in (0, 1):
                        signals = [(col >> row) & 1 for col in inputs]
                        for i, cell in enumerate(cells, 3):
                            a, b, c = [signals[source] for source in cell.sources]
                            result = (cell.table >> (a + 2 * b + 4 * c)) & 1
                            signals.append(forced if i == index else result)
                        costs.append(sum(
                            signals[output] != (target >> row) & 1
                            for output, target, mask in zip(program.outputs, targets, masks, strict=True)
                            if (mask >> row) & 1
                        ))
                    expected.append(costs[0] - costs[1])
                self.assertEqual(actual, tuple(expected))

    def test_duplicate_outputs_and_intermediate_supervision(self):
        program = Program(1, (Cell(0, (0, 0, 0)), Cell(0xAA, (1, 0, 0))), (1, 2, 2))
        inputs = truth_table_inputs(1)
        self.assertEqual(exact_credit(program, inputs, (3, 3, 0), 2), {1: (1, 1), 2: (0, 0)})
        self.assertEqual(
            exact_credit(program, inputs, (3, 3, 0), 2, (1, 3, 2), cells=(1,)),
            {1: (2, 0)},
        )

    def test_empty_supervision_and_invalid_cell_selection(self):
        program = Program(1, (Cell(0, (0, 0, 0)),), (1,))
        self.assertEqual(exact_credit(program, (0,), (3,), 2, 0), {1: (0, 0)})
        for cells in ((0,), (2,), (1, 1)):
            with self.subTest(cells=cells), self.assertRaises(ValueError):
                exact_credit(program, (0,), (0,), 2, cells=cells)

    def test_exact_weighted_fit_attains_best_multioutput_single_lut_loss(self):
        program = Program(
            3,
            (
                Cell(0x96, (0, 1, 2)), Cell(0x66, (3, 0, 1)),
                Cell(0xE8, (3, 0, 2)), Cell(0x66, (4, 5, 2)),
            ),
            (3, 4, 5, 6),
        )
        inputs = truth_table_inputs(3)
        targets = (0x85, 0xAC, 0x55, 0x21)
        observed = (0xDD, 0xB5, 0x7A, 0x3C)
        trace = forward(program, inputs, 8)

        def loss(candidate):
            signals = forward(candidate, inputs, 8)
            return sum(
                ((signals[index] ^ target) & mask).bit_count()
                for index, target, mask in zip(program.outputs, targets, observed, strict=True)
            )

        for index, signed in exact_credit(program, inputs, targets, 8, observed).items():
            cell = program.cells[index - program.n_inputs]
            table, _ = fit_signed_lut(*(trace[i] for i in cell.sources), signed, cell.table, 8)
            actual = loss(replace_tables(program, {index: table}))
            expected = min(loss(replace_tables(program, {index: candidate})) for candidate in range(256))
            self.assertEqual(actual, expected)
