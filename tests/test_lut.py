import itertools
import random
import unittest

from lrp import batch_mask, eval_lut, eval_lut_scalar


class LUTTests(unittest.TestCase):
    def test_all_truth_tables_on_all_input_patterns(self):
        for table in range(256):
            with self.subTest(table=hex(table)):
                self.assertEqual(eval_lut(table, 0xAA, 0xCC, 0xF0, 0xFF), table)
                for position, (c, b, a) in enumerate(itertools.product((0, 1), repeat=3)):
                    expected = int(bool(table & (1 << position)))
                    self.assertEqual(eval_lut_scalar(table, a, b, c), expected)
                    self.assertEqual(eval_lut(table, a, b, c, 1), expected)

    def test_named_truth_tables(self):
        references = (
            (0x00, lambda a, b, c: 0),
            (0xFF, lambda a, b, c: 1),
            (0xAA, lambda a, b, c: a),
            (0xCC, lambda a, b, c: b),
            (0xF0, lambda a, b, c: c),
            (0x80, lambda a, b, c: all((a, b, c))),
            (0xFE, lambda a, b, c: any((a, b, c))),
            (0x96, lambda a, b, c: (a + b + c) % 2),
            (0xE8, lambda a, b, c: a + b + c >= 2),
        )
        for table, reference in references:
            with self.subTest(table=hex(table)):
                for a, b, c in itertools.product((0, 1), repeat=3):
                    self.assertEqual(eval_lut_scalar(table, a, b, c), reference(a, b, c))

    def test_packed_execution_matches_scalar_at_word_boundaries(self):
        rng = random.Random(1401)
        for size in (1, 7, 8, 31, 63, 64, 65, 127, 128, 129, 512, 1024):
            full_mask = batch_mask(size)
            repeated = rng.getrandbits(size)
            batches = [
                (0, 0, 0),
                (full_mask, full_mask, full_mask),
                (repeated, repeated, repeated),
                (repeated, full_mask ^ repeated, repeated),
            ]
            batches.extend(tuple(rng.getrandbits(size) for _ in range(3)) for _ in range(4))
            for batch_index, (a, b, c) in enumerate(batches):
                tables = (0, 255, 0xAA, 0x96, 0xE8, rng.randrange(256), rng.randrange(256))
                for table in tables:
                    with self.subTest(size=size, batch=batch_index, table=hex(table)):
                        expected = 0
                        for j in range(size):
                            bit = eval_lut_scalar(table, (a >> j) & 1, (b >> j) & 1, (c >> j) & 1)
                            expected |= bit << j
                        actual = eval_lut(table, a, b, c, full_mask)
                        self.assertEqual(actual, expected)
                        self.assertGreaterEqual(actual, 0)
                        self.assertLessEqual(actual, full_mask)

    def test_invalid_lut_values_and_scalar_bits(self):
        for evaluator, args in ((eval_lut, (0, 0, 0, 1)), (eval_lut_scalar, (0, 0, 0))):
            for table in (-1, 256):
                with self.subTest(evaluator=evaluator.__name__, table=table):
                    with self.assertRaises(ValueError):
                        evaluator(table, *args)
            with self.assertRaises(TypeError):
                evaluator(1.0, *args)
        with self.assertRaises(ValueError):
            eval_lut_scalar(0xFF, 0, 0, 2)

    def test_invalid_packed_lut_inputs(self):
        for a, b, c, full_mask in ((-1, 0, 0, 7), (0, 8, 0, 7), (0, 0, 0, 0), (0, 0, 0, 5)):
            with self.subTest(a=a, b=b, c=c, full_mask=full_mask):
                with self.assertRaises(ValueError):
                    eval_lut(0x00, a, b, c, full_mask)
