from random import Random
import unittest

from lrp import (
    Cell, Program, batch_mask, eval_lut_scalar_variable, eval_lut_variable, forward,
    truth_table_inputs,
)


def scalar_lookup(table, inputs):
    return (table >> sum(value * (2 ** slot) for slot, value in enumerate(inputs))) & 1


class VariableLUTTests(unittest.TestCase):
    def test_indexing_matches_scalar_on_all_patterns(self):
        rng = Random(60601)
        for arity in range(1, 7):
            table_bits = 1 << arity
            size = table_bits
            packed = truth_table_inputs(arity)
            tables = (0, (1 << table_bits) - 1, *(rng.getrandbits(table_bits) for _ in range(10)))
            for table in tables:
                self.assertEqual(eval_lut_variable(table, packed, batch_mask(size)), table)
                for row in range(size):
                    inputs = tuple((column >> row) & 1 for column in packed)
                    self.assertEqual(eval_lut_scalar_variable(table, inputs), scalar_lookup(table, inputs))

    def test_supports_64_bit_tables_and_rejects_oversized_tables(self):
        cell = Cell(1 << 63, (0,) * 6)
        self.assertEqual(cell.parameter_bits, 64)
        self.assertEqual(forward(Program(1, (cell,), (1,)), (1,), 1), (1, 1))
        for arity in range(1, 7):
            table = 1 << (1 << arity)
            with self.assertRaisesRegex(ValueError, "fit"):
                Cell(table, (0,) * arity)
            with self.assertRaisesRegex(ValueError, "fit"):
                eval_lut_variable(table, (0,) * arity, 1)
