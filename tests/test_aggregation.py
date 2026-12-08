"""Reference verification of integer count planes."""

from random import Random
import unittest

from lcl.aggregation import count_planes, decode_counts
from lcl.bitvectors import batch_mask


class AggregationTests(unittest.TestCase):
    def test_counts_match_scalar_above_byte_range(self):
        rng = Random(196)
        for size in (1, 7, 17, 513):
            with self.subTest(size=size):
                votes = (batch_mask(size),) * 257 + tuple(rng.getrandbits(size) for _ in range(13))
                expected = tuple(sum(vote >> row & 1 for vote in votes) for row in range(size))
                planes = count_planes(iter(votes))
                self.assertEqual(decode_counts(planes, size), expected)
                self.assertEqual(len(planes), 9)

    def test_empty_and_zero_contributions_have_zero_count(self):
        for votes in ((), (0, 0, 0)):
            self.assertEqual(decode_counts(count_planes(votes), 13), (0,) * 13)
