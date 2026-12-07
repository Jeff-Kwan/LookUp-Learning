import unittest

from lrp import (
    batch_mask,
    hamming_loss,
    observation_mask,
    pack,
    packed_targets,
    total_hamming_loss,
    truth_table_inputs,
    unpack,
)


class BitvectorTests(unittest.TestCase):
    def test_pack_and_unpack_follow_example_order(self):
        self.assertEqual(pack((True, False, 1, True)), 0b1101)
        self.assertEqual(unpack(0b1101, 5), (1, 0, 1, 1, 0))
        self.assertEqual(batch_mask(5), 0b11111)

    def test_round_trip_across_byte_and_word_boundaries(self):
        size = 129
        indices = (0, 7, 8, 63, 64, 127, 128)
        bits = tuple(int(i in indices) for i in range(size))
        expected = sum(1 << i for i in indices)
        self.assertEqual(pack(bits), expected)
        self.assertEqual(unpack(expected, size), bits)

    def test_rejects_invalid_sizes_and_bits(self):
        for size in (0, -1):
            with self.subTest(size=size):
                with self.assertRaisesRegex(ValueError, "batch_size"):
                    batch_mask(size)
        with self.assertRaises(TypeError):
            batch_mask(True)
        with self.assertRaises(ValueError):
            pack((1, 2))
        with self.assertRaises(TypeError):
            pack((0.0, 1))
        for signal in (-1, 8):
            with self.subTest(signal=signal):
                with self.assertRaises(ValueError):
                    unpack(signal, 3)


class DatasetTests(unittest.TestCase):
    def test_complete_datasets_follow_canonical_order(self):
        self.assertEqual(truth_table_inputs(3), (0xAA, 0xCC, 0xF0))
        inputs = truth_table_inputs(9)
        self.assertEqual(len(inputs), 9)
        for i, column in enumerate(inputs):
            self.assertEqual(unpack(column, 512), tuple((j >> i) & 1 for j in range(512)))
        self.assertEqual(truth_table_inputs(0), ())

    def test_packed_targets_support_single_and_multiple_outputs(self):
        self.assertEqual(packed_targets(3, lambda a, b, c: bool(a ^ b ^ c)), (0x96,))
        self.assertEqual(packed_targets(3, lambda a, b, c: (a ^ b, c | a)), (0x66, 0xFA))
        self.assertEqual(packed_targets(0, lambda: (1, 0)), (1, 0))

    def test_deterministic_observation_mask(self):
        expected = (1 << 128) | (1 << 64) | 1
        self.assertEqual(observation_mask(129, (128, 0, 64, 64)), expected)
        self.assertEqual(observation_mask(129, ()), 0)
        for index in (-1, 129):
            with self.subTest(index=index):
                with self.assertRaises(ValueError):
                    observation_mask(129, (index,))

    def test_rejects_excessive_enumeration_and_malformed_references(self):
        with self.assertRaises(ValueError):
            truth_table_inputs(17)
        with self.assertRaises(ValueError):
            packed_targets(17, self.fail)
        with self.assertRaises(ValueError):
            packed_targets(1, lambda a: (1, 0) if a else (0,))
        with self.assertRaises(ValueError):
            packed_targets(1, lambda a: 2)


class LossTests(unittest.TestCase):
    def test_hamming_loss_selects_observed_examples(self):
        prediction = 0b10110
        target = 0b01101
        self.assertEqual(hamming_loss(prediction, target, 5), 4)
        self.assertEqual(hamming_loss(prediction, target, 5, 0b00111), 2)
        self.assertEqual(hamming_loss(prediction, target, 5, 0b11000), 2)
        self.assertEqual(hamming_loss(prediction, target, 5, 0), 0)
        self.assertEqual(hamming_loss(1 << 128, 0, 129, 1 << 128), 1)

    def test_multiple_outputs_sum_raw_loss(self):
        predictions = (0b10110, 0b10000)
        targets = (0b01101, 0)
        self.assertEqual(total_hamming_loss(predictions, targets, 5), 5)
        self.assertEqual(total_hamming_loss(predictions, targets, 5, 0b10101), 3)
        self.assertEqual(total_hamming_loss((), (), 1), 0)

    def test_rejects_invalid_lengths_and_packed_ranges(self):
        with self.assertRaisesRegex(ValueError, "same number of outputs"):
            total_hamming_loss((1,), (1, 1), 1)
        with self.assertRaisesRegex(ValueError, "same number of outputs"):
            total_hamming_loss((1, 1), (1,), 1)
        cases = ((-1, 0, None), (8, 0, 0), (0, -1, None), (0, 8, 0), (0, 0, 8))
        for prediction, target, observed in cases:
            with self.subTest(prediction=prediction, target=target, observed=observed):
                with self.assertRaises(ValueError):
                    hamming_loss(prediction, target, 3, observed)
