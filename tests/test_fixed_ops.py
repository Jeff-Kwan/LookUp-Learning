"""Independent scalar checks for the packed count encodings and XOR shapes."""

import unittest

from lrp import CountBit, Program, Xor, forward, pack, unpack


def _encode(score, encoding):
    return score ^ (score >> 1) if encoding == "gray" else score


class FixedOperationTests(unittest.TestCase):
    def test_binary_and_gray_encode_every_count_without_loss(self):
        for size in (1, 2, 7, 8, 16, 259):
            for encoding in ("binary", "gray"):
                with self.subTest(size=size, encoding=encoding):
                    program = Program(size, tuple(
                        CountBit(tuple(range(size)), bit, encoding) for bit in range(size.bit_length())
                    ), tuple(range(size, size + size.bit_length())))
                    # Row r has exactly r one votes, independent of the engine's count code.
                    votes = tuple(pack(i < row for row in range(size + 1)) for i in range(size))
                    signals = forward(program, votes, size + 1)
                    planes = [unpack(signals[index], size + 1) for index in program.outputs]
                    encoded = [sum(value << bit for bit, value in enumerate(row)) for row in zip(*planes)]
                    self.assertEqual(encoded, [_encode(score, encoding) for score in range(size + 1)])
                    self.assertEqual(len(set(encoded)), size + 1)
                    if encoding == "gray":
                        self.assertTrue(all((a ^ b).bit_count() == 1 for a, b in zip(encoded, encoded[1:])))

    def test_fixed_populations_validate_shape(self):
        for sources, coordinate, encoding in (
            ((), 0, "binary"), ((0, 0), 0, "binary"), ((0,), -1, "gray"),
            ((0,), 1, "gray"), ((0,), 0, "illegal"),
        ):
            with self.assertRaises(ValueError):
                CountBit(sources, coordinate, encoding)
        with self.assertRaises(ValueError):
            Xor((0, 0))
        with self.assertRaises(ValueError):
            Program(2, (Xor((2,)),), (2,))
