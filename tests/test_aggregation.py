from itertools import product
from random import Random
import unittest
from unittest.mock import patch

from lrp.aggregation import (
    count_planes,
    decode_counts,
    pivotal_mask,
    threshold_boundary,
    threshold_mask,
)
from lrp.bitvectors import batch_mask, pack
from lrp.credit import consensus_credit
from lrp.program import Cell, Program, Threshold, forward


def scalar_request_masks(program, rows, targets, observations):
    """Intervene locally on a scalar trace, then combine all consumers' requests."""
    packed = [[0, 0] for _ in range(program.n_inputs + len(program.cells))]
    for index, row in enumerate(rows):
        def output(cell, source_to_force=None, value=0):
            inputs = [value if source == source_to_force else signals[source] for source in cell.sources]
            if isinstance(cell, Threshold):
                return int(sum(inputs) >= cell.threshold)
            address = sum(bit * 2 ** slot for slot, bit in enumerate(inputs))
            return (cell.table >> address) & 1

        signals = list(row)
        for cell in program.cells:
            signals.append(output(cell))
        keep = 1 << index
        requests = [set() for _ in signals]
        for signal, target, observation in zip(program.outputs, targets, observations, strict=True):
            if observation & keep:
                requests[signal].add(int(bool(target & keep)))
        for signal, cell in reversed(list(enumerate(program.cells, program.n_inputs))):
            desired = requests[signal]
            if len(desired) != 1:
                continue
            wanted = next(iter(desired))
            for source in set(cell.sources):
                zero, one = output(cell, source, 0), output(cell, source, 1)
                if zero != one:
                    requests[source].add(int(one == wanted))
        for signal, desired in enumerate(requests):
            if len(desired) == 1:
                packed[signal][next(iter(desired))] |= keep
    return tuple(tuple(pair) for pair in packed)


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

    def test_threshold_requests_follow_scalar_credit_in_mixed_dag(self):
        group = (3, 4, 5)
        program = Program(3, (
            Cell(2, (0,)), Cell(2, (1,)), Cell(0, (2,)),
            Threshold(group, 1), Threshold(group, 1), Threshold(group, 2),
            Threshold((6, 8), 1), Cell(6, (2, 3)),
        ), (6, 7, 8, 9, 10, 6))
        rng = Random(762)
        rows = [tuple(rng.randrange(2) for _ in range(3)) for _ in range(67)]
        size = len(rows)
        inputs = tuple(pack(column) for column in zip(*rows))
        targets = tuple(rng.getrandbits(size) for _ in program.outputs)
        observations = tuple(rng.getrandbits(size) for _ in program.outputs)
        counts = {}
        with patch("lrp.program.count_planes", wraps=count_planes) as count:
            trace = forward(program, inputs, size, aggregation_cache=counts)
            cached = consensus_credit(program, trace, targets, size, observations, aggregation_cache=counts)
            self.assertEqual(count.call_count, 2)
        self.assertEqual(cached, consensus_credit(program, trace, targets, size, observations))
        self.assertEqual(cached, scalar_request_masks(program, rows, targets, observations))

    def test_conflicting_threshold_requests_are_resolved_after_all_consumers(self):
        # Distinct sources may have identical traces. Duplicate consumers are
        # distinct nodes, and all of them contribute requests before consensus.
        program = Program(2, (Threshold((0, 1), 1),) * 3, (2, 3, 4))
        inputs = (0b1001, 0b1001)
        trace = forward(program, inputs, 4)
        self.assertEqual(trace[2:], (0b1001,) * 3)
        observed = (0b0010, 0b1111, 0b1111)
        self.assertEqual(
            consensus_credit(program, trace, (0, 15, 15), 4, observed)[:2],
            ((0, 0b0100), (0, 0b0100)),
        )
