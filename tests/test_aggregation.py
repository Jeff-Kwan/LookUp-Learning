from itertools import product
from random import Random
import unittest

from lrp.aggregation import (
    count_planes,
    decode_counts,
    pivotal_mask,
    threshold_boundary,
    threshold_mask,
)
from lrp.bitvectors import batch_mask, pack


class AggregationTests(unittest.TestCase):
    def test_counts_match_scalar_sums_above_byte_range(self):
        rng = Random(196)
        for size in (1, 7, 17, 513):
            with self.subTest(size=size):
                full = batch_mask(size)
                votes = (full,) * 257 + tuple(rng.getrandbits(size) for _ in range(13))
                expected = tuple(sum(vote >> row & 1 for vote in votes) for row in range(size))
                planes = count_planes(iter(votes))
                self.assertEqual(decode_counts(planes, size), expected)
                self.assertEqual(len(planes), 9)
                for threshold in range(256, 273):
                    self.assertEqual(threshold_mask(planes, threshold, full), pack(s >= threshold for s in expected))

    def test_empty_and_zero_votes_and_extreme_thresholds(self):
        size = 13
        full = batch_mask(size)
        for votes in ((), (0, 0, 0), (full, full, full)):
            with self.subTest(votes=votes):
                planes = count_planes(votes)
                count = sum(vote != 0 for vote in votes)
                self.assertEqual(decode_counts(planes, size), (count,) * size)
                self.assertEqual(threshold_mask(planes, -5, full), full)
                self.assertEqual(threshold_mask(planes, 0, full), full)
                self.assertEqual(threshold_mask(planes, len(votes) + 1, full), 0)
                for threshold in (-1, 0, len(votes) + 1, len(votes) + 3):
                    boundary = threshold_boundary(planes, threshold, full)
                    self.assertTrue(all(pivotal_mask(vote, boundary) == 0 for vote in votes))

    def test_all_small_thresholds_equal_direct_scalar_interventions(self):
        for n_votes in range(1, 7):
            rows = tuple(product((0, 1), repeat=n_votes))
            size = len(rows)
            full = batch_mask(size)
            votes = tuple(pack(row[vote] for row in rows) for vote in range(n_votes))
            planes = count_planes(votes)
            for threshold in range(n_votes + 2):
                with self.subTest(n_votes=n_votes, threshold=threshold):
                    expected_output = pack(sum(row) >= threshold for row in rows)
                    self.assertEqual(threshold_mask(planes, threshold, full), expected_output)
                    boundary = threshold_boundary(planes, threshold, full)
                    for index, vote in enumerate(votes):
                        unchanged = (sum(row[:index] + row[index + 1:]) for row in rows)
                        wanted = pack((other >= threshold) != (other + 1 >= threshold) for other in unchanged)
                        self.assertEqual(pivotal_mask(vote, boundary), wanted)

    def test_multi_threshold_signals_cover_ordered_score_intervals(self):
        # Truncate an exhaustive batch to also exercise a non-byte boundary.
        rows = tuple(product((0, 1), repeat=4))[:13]
        size = len(rows)
        full = batch_mask(size)
        planes = count_planes(pack(row[index] for row in rows) for index in range(4))
        thresholds = (1, 2, 3, 4)
        encoding = tuple(threshold_mask(planes, threshold, full) for threshold in thresholds)
        for previous, following in zip(encoding, encoding[1:]):
            self.assertEqual(following & ~previous, 0)
        for index, row in enumerate(rows):
            self.assertEqual(tuple(signal >> index & 1 for signal in encoding), tuple(sum(row) >= t for t in thresholds))
