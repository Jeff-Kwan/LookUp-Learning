import random
import unittest

from lrp import batch_mask, eval_lut, fit_lut, fit_lut_target, hamming_loss, truth_table_inputs


class LocalFittingTests(unittest.TestCase):
    def test_recovers_every_three_input_function(self):
        inputs = truth_table_inputs(3)
        for target in range(256):
            with self.subTest(target=hex(target)):
                existing = target ^ 0xFF
                fitted, error = fit_lut_target(*inputs, target, existing, 8)
                self.assertEqual((fitted, error), (target, 0))
                self.assertEqual(
                    fit_lut(*inputs, target ^ 0xFF, target, existing, 0xFF), (target, 0)
                )
                self.assertEqual(eval_lut(fitted, *inputs, 0xFF), target)

    def test_repeated_patterns_ties_and_missing_labels(self):
        # Pattern 0 ties, 1 favors one, 2 favors zero, and 3 is unobserved.
        # Patterns 4 through 7 are absent from the batch.
        a = 0b1100011100
        b = 0b1111100000
        c = 0
        w0 = 0b0001100101
        w1 = 0b0010011010
        existing = 0xAD
        full_mask = batch_mask(10)

        fitted, error = fit_lut(a, b, c, w0, w1, existing, full_mask)
        self.assertEqual((fitted, error), (0xAB, 3))
        self.assertEqual(fit_lut(a, b, c, w0, w1, existing ^ 0xFF, full_mask), (0x52, 3))
        self.assertEqual(fit_lut_target(a, b, c, w1, existing, 10, w0 | w1), (fitted, error))
        self.assertEqual(hamming_loss(eval_lut(fitted, a, b, c, full_mask), w1, 10, w0 | w1), error)

    def test_empty_supervision_preserves_the_existing_lut(self):
        inputs = truth_table_inputs(3)
        self.assertEqual(fit_lut(*inputs, 0, 0, 0xAD, 0xFF), (0xAD, 0))
        self.assertEqual(fit_lut_target(*inputs, 0x52, 0xAD, 8, 0), (0xAD, 0))

    def test_partial_observation_changes_only_observed_entries(self):
        inputs = truth_table_inputs(3)
        self.assertEqual(fit_lut_target(*inputs, 0xFF, 0, 8, 0x42), (0x42, 0))
        self.assertEqual(fit_lut_target(*inputs, 0, 0xFF, 8, 0x42), (0xBD, 0))

    def test_random_noisy_partial_batches_match_exhaustive_minimum(self):
        rng = random.Random(1403)
        for size in (1, 7, 8, 31, 64, 65, 129, 512):
            for trial in range(4):
                with self.subTest(size=size, trial=trial):
                    planted = rng.randrange(256)
                    existing = rng.randrange(256)
                    rows = [rng.randrange(8) for _ in range(size)]
                    a, b, c = (
                        sum((int(bool(pattern & bit)) << j) for j, pattern in enumerate(rows))
                        for bit in (1, 2, 4)
                    )
                    labels = [
                        ((planted >> pattern) & 1) ^ (rng.randrange(4) == 0) for pattern in rows
                    ]
                    observed_indices = [
                        j for j in range(size) if rng.randrange(3) != 0 or trial == 0
                    ]
                    observed = sum(1 << j for j in observed_indices)
                    target = sum(label << j for j, label in enumerate(labels))

                    fitted, error = fit_lut_target(a, b, c, target, existing, size, observed)
                    observed_rows = [(rows[j], labels[j]) for j in observed_indices]
                    minimum = min(
                        sum(((table >> pattern) & 1) != label for pattern, label in observed_rows)
                        for table in range(256)
                    )
                    self.assertEqual(error, minimum)
                    prediction = eval_lut(fitted, a, b, c, batch_mask(size))
                    self.assertEqual(((prediction ^ target) & observed).bit_count(), error)

    def test_rejects_conflicting_or_out_of_range_labels(self):
        with self.assertRaisesRegex(ValueError, "disjoint"):
            fit_lut(0, 0, 0, 1, 1, 0, 7)
        for w0, w1 in ((8, 0), (0, 8), (-1, 0), (0, -1)):
            with self.subTest(w0=w0, w1=w1):
                with self.assertRaises(ValueError):
                    fit_lut(0, 0, 0, w0, w1, 0, 7)

    def test_rejects_invalid_target_fit_inputs(self):
        with self.assertRaisesRegex(ValueError, "target"):
            fit_lut_target(0, 0, 0, 8, 0, 3, 0)
        with self.assertRaisesRegex(ValueError, "observation_mask"):
            fit_lut_target(0, 0, 0, 0, 0, 3, 8)
        with self.assertRaisesRegex(ValueError, "table"):
            fit_lut_target(0, 0, 0, 0, 256, 3)
        with self.assertRaisesRegex(ValueError, "batch_size"):
            fit_lut_target(0, 0, 0, 0, 0, 0)
        with self.assertRaises(ValueError):
            fit_lut_target(0, 8, 0, 0, 0, 3)
