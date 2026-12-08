"""Exact packed execution of Boolean contributions and arbitrary receiving tables."""

from itertools import product
import unittest

from lcl import Cell, DenseReceiver, Program, forward, pack, select_outputs, unpack
from lcl.program import packed_unary


class ProgramTests(unittest.TestCase):
    def test_all_unary_tables_match_address_lookup(self):
        bits = [0, 1, 1, 0, 1, 0, 0]
        signal = pack(bits)
        full_mask = (1 << len(bits)) - 1
        for code in range(4):
            self.assertEqual(unpack(packed_unary(code, signal, full_mask), len(bits)),
                             tuple(code >> value & 1 for value in bits))

    def test_every_receiving_address_is_exact(self):
        words = tuple(product((0, 1), repeat=4))
        inputs = tuple(pack(column) for column in zip(*words))
        for table in range(1 << 5):
            receiver = DenseReceiver((0, 1, 2, 3), 0b10101010, table)
            executable = Program(4, (receiver,), (4,))
            expected = pack((table >> sum(row)) & 1 for row in words)
            self.assertEqual(select_outputs(executable, forward(executable, inputs, len(words))), (expected,))

    def test_composition_uses_all_four_contribution_functions(self):
        codes = (0, 1, 2, 3)
        mixer = sum(code << (2 * index) for index, code in enumerate(codes))
        table = 0b00100
        program = Program(4, (DenseReceiver(tuple(range(4)), mixer, table), Cell(1, (4,))), (5,))
        samples = list(product((0, 1), repeat=4))[:13]
        packed_inputs = tuple(pack(column) for column in zip(*samples))
        signals = forward(program, packed_inputs, len(samples))
        counts = [sum((word >> bit) & 1 for word, bit in zip(codes, row, strict=True)) for row in samples]
        expected = [(table >> count) & 1 for count in counts]
        self.assertEqual(unpack(signals[4], len(samples)), tuple(expected))
        self.assertEqual(unpack(signals[5], len(samples)), tuple(1 - value for value in expected))

    def test_bad_sources_and_unary_tables_fail_validation(self):
        with self.assertRaises(ValueError):
            Program(1, (Cell(1, (1,)),), (1,))
        with self.assertRaises(ValueError):
            DenseReceiver((0, 0), 0, 0)
        for bad in (-1, 4):
            with self.subTest(table=bad), self.assertRaises(ValueError):
                Cell(bad, (0,))
        with self.assertRaisesRegex(ValueError, "one source"):
            Cell(0, (0, 1))
