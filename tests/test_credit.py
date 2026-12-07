from random import Random
import unittest

from lrp import Cell, Program, batch_mask, pack, truth_table_inputs
from lrp.credit import Credit, individual_credit, intervention_forward, inverse_credit, reverse_credit


def scalar_trace(program, inputs, overrides):
    signals = list(inputs)
    for index, cell in enumerate(program.cells, program.n_inputs):
        a, b, c = (signals[source] for source in cell.sources)
        value = bool(cell.table & (1 << (a + 2 * b + 4 * c)))
        signals.append(overrides.get(index, int(value)))
    return signals


class IndividualCreditTests(unittest.TestCase):
    def test_interventions_match_independent_scalar_with_reconvergence(self):
        program = Program(
            3,
            (
                Cell(0xAA, (0, 0, 1)),  # 3
                Cell(0xAA, (3, 0, 1)),  # 4
                Cell(0xAA, (3, 1, 2)),  # 5
                Cell(0xFF, (0, 1, 2)),  # 6 unused
                Cell(0x66, (4, 5, 2)),  # 7 cancels both paths
                Cell(0x80, (7, 0, 1)),  # 8 skip connections
            ),
            (8,),
        )
        inputs = truth_table_inputs(3)
        target, observed = 0xCA, 0xAB
        costs = individual_credit(program, inputs, target, 8, observed)
        for index, credit in costs.items():
            errors = []
            for value in (0, 1):
                trace = intervention_forward(program, inputs, 8, {index: value * 255})
                scalar = [
                    scalar_trace(program, tuple((col >> j) & 1 for col in inputs), {index: value})
                    for j in range(8)
                ]
                self.assertEqual(trace, tuple(pack(column) for column in zip(*scalar)))
                errors.append((pack(row[8] for row in scalar) ^ target) & observed)
            self.assertEqual(credit, Credit(*errors))
            self.assertFalse(credit.wants_zero & credit.wants_one)
        self.assertEqual(costs[6].error_zero, costs[6].error_one)
        self.assertEqual(costs[3].error_zero, costs[3].error_one)
        with self.assertRaisesRegex(ValueError, "not a tree"):
            reverse_credit(program, inputs, target, 8)
        with self.assertRaisesRegex(ValueError, "not a tree"):
            inverse_credit(program, inputs, target, 8)

    def test_invalid_interventions(self):
        program = Program(1, (Cell(0, (0, 0, 0)),), (1,))
        for overrides in ({0: 0}, {2: 0}, {1: 2}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                intervention_forward(program, (0,), 1, overrides)
        with self.assertRaises(ValueError):
            individual_credit(program, (0,), 2, 1)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            individual_credit(Program(1, (), (0, 0)), (0,), 0, 1)


class ReverseCreditTests(unittest.TestCase):
    def test_checks_every_lut_under_repeated_routes_and_skip_inputs(self):
        inputs = truth_table_inputs(3)
        for table in range(256):
            program = Program(
                3, (Cell(0x96, (0, 1, 2)), Cell(table, (3, 0, 3))), (4,)
            )
            with self.subTest(table=table):
                self.assertEqual(
                    reverse_credit(program, inputs, 0x6D, 8, 0xBE),
                    individual_credit(program, inputs, 0x6D, 8, 0xBE),
                )

    def test_random_trees_with_unused_cells_external_reuse_and_partial_labels(self):
        rng = Random(5831)
        for depth in (1, 2, 3, 5):
            for batch_size in (1, 7, 32, 65, 129):
                for trial in range(3):
                    cells = [Cell(0x00, (0, 1, 2))]
                    leaves = list(range(3))
                    for _ in range(depth):
                        next_leaves = []
                        for source in leaves:
                            next_leaves.append(3 + len(cells))
                            cells.append(Cell(rng.randrange(256), (source, 0, 1)))
                        leaves = next_leaves
                    out = 3 + len(cells)
                    cells.extend((Cell(rng.randrange(256), tuple(leaves)), Cell(0xAA, (out, 0, 1))))
                    program = Program(3, tuple(cells), (out,))
                    inputs = tuple(rng.getrandbits(batch_size) for _ in range(3))
                    targets = rng.getrandbits(batch_size)
                    observed = batch_mask(batch_size) if trial == 0 else rng.getrandbits(batch_size)
                    expected = individual_credit(program, inputs, targets, batch_size, observed)
                    del expected[3]
                    del expected[out + 1]
                    self.assertEqual(
                        reverse_credit(program, inputs, targets, batch_size, observed), expected
                    )

    def test_output_can_skip_every_cell(self):
        program = Program(1, (Cell(0, (0, 0, 0)),), (0,))
        self.assertEqual(reverse_credit(program, (0,), 1, 1), {})
        self.assertEqual(individual_credit(program, (0,), 1, 1), {1: Credit(1, 1)})


class InverseCreditTests(unittest.TestCase):
    def test_ambiguous_xor_uses_nearest_joint_pattern(self):
        program = Program(
            1,
            (Cell(0, (0, 0, 0)), Cell(0, (0, 0, 0)), Cell(0x66, (1, 2, 0))),
            (3,),
        )
        result = inverse_credit(program, (0,), 15, 4, 0b1011)
        self.assertEqual(result.targets, {3: (0, 11), 1: (0, 11), 2: (11, 0)})
        self.assertEqual(result.ambiguous, 3)
        seeded = inverse_credit(program, (0,), 15, 4, 0b1011, seed=8)
        self.assertEqual(seeded, inverse_credit(program, (0,), 15, 4, 0b1011, seed=8))
        self.assertEqual(seeded.targets[1][1] ^ seeded.targets[2][1], 11)

    def test_impossible_targets_preserved_without_upstream_invention(self):
        program = Program(1, (Cell(0, (0, 0, 0)), Cell(0x88, (1, 0, 1))), (2,))
        result = inverse_credit(program, (0b10,), 0b11, 2)
        self.assertEqual(result.targets, {2: (0, 3), 1: (0, 2)})
        self.assertEqual(result.impossible, 2)  # Fixed external input, plus the constant child
        self.assertEqual(result.ambiguous, 0)

    def test_repeated_slots_cannot_take_inconsistent_values(self):
        program = Program(1, (Cell(0, (0, 0, 0)), Cell(0x66, (1, 1, 0))), (2,))
        result = inverse_credit(program, (0,), 1, 1)
        self.assertEqual(result.targets, {2: (0, 1)})
        self.assertEqual(result.impossible, 1)
