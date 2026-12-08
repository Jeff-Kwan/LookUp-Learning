"""Independent exhaustive checks for finite local rewrite diagnostics."""

from itertools import product
import unittest

try:
    import numpy as np
except ImportError as exc:
    raise unittest.SkipTest("NumPy is required for the local enumeration assay") from exc

from experiments.step11_oracle import fixtures
from lrp.oracle11 import Receiver, describe, enumerate_receiver


def receiver(inputs, mixer, threshold, q, pressure=None):
    counts = mixer[np.arange(inputs.shape[1]), inputs].sum(axis=1, dtype=np.int16)
    if pressure is None:
        pressure = np.zeros_like(mixer, dtype=np.float32)
    return Receiver(inputs, mixer, counts, threshold, np.asarray(q, dtype=np.float32),
                    np.asarray(pressure, dtype=np.float32))


class ExactSynthesisTests(unittest.TestCase):
    def test_enumeration_matches_every_scalar_replacement_in_same_subspace(self):
        rng = np.random.default_rng(1103)
        inputs = rng.integers(0, 2, (45, 6), dtype=np.uint8)
        mixer = rng.integers(0, 2, (6, 2), dtype=np.uint8)
        q = rng.integers(-4, 5, len(inputs)).astype(np.float32) / 8
        pressure = rng.integers(5, 32, mixer.shape).astype(np.float32)
        rec = receiver(inputs, mixer, 4, q, pressure)
        selected = (1, 4, 5)
        oracle = enumerate_receiver(rec, selected, chunk=11)
        raw = []

        def forward_and_loss(candidate):
            out = [sum(int(candidate[i, x]) for i, x in enumerate(row)) >= 4 for row in inputs]
            loss = sum(float(abs(a)) for a, y in zip(q, out, strict=True) if y != (a > 0))
            return out, loss

        y0, l0 = forward_and_loss(mixer)
        for bits in product((0, 1), repeat=6):
            mask = sum(value << at for at, value in enumerate(bits))
            changed = mixer.copy()
            entries = [int(oracle.entries[i]) for i, f in enumerate(bits) if f]
            for pos in entries:
                changed[pos // 2, pos % 2] ^= np.uint8(1)
            y1, l1 = forward_and_loss(changed)
            cost = sum(32. - float(pressure.ravel()[pos]) for pos in entries)
            distance = sum(a != b for a, b in zip(y0, y1, strict=True))
            self.assertEqual(float(oracle.gain[mask]), l0 - l1)
            self.assertEqual(int(oracle.movement[mask]), distance)
            self.assertEqual(float(oracle.costs[mask]), cost)
            raw.append(l0 - l1 - cost)
        self.assertEqual(float(oracle.utility[oracle.best("bit")]), max(raw))
        self.assertEqual(float(oracle.utility[oracle.best("bit", allowed=oracle.eligible)]),
                         max(oracle.utility[oracle.eligible]))
        result = describe(rec, oracle)
        self.assertAlmostEqual(result["search_regret"] + result["eligibility_regret"],
                               result["total_regret"], places=10)

    def test_pareto_equals_brute_domination(self):
        rng = np.random.default_rng(93)
        x = rng.integers(0, 2, (20, 4), dtype=np.uint8)
        bits = rng.integers(0, 2, (4, 2), dtype=np.uint8)
        q = rng.integers(-4, 5, len(x), dtype=np.int16).astype(np.float32) / 4
        p = rng.integers(0, 32, bits.shape).astype(np.float32)
        oracle = enumerate_receiver(receiver(x, bits, 2, q, p), range(4), chunk=15)
        points = np.column_stack((-oracle.gain, oracle.movement, oracle.edit_count, oracle.costs))
        expected = {tuple(row) for row in points
                    if not np.any(np.all(points <= row, axis=1) & np.any(points < row, axis=1))}
        actual = {tuple(points[i]) for i in oracle.pareto(joint=True)}
        self.assertEqual(actual, expected)
        front = points[:, :2]
        self.assertEqual({tuple(front[i]) for i in oracle.pareto()},
                         {tuple(row) for row in front
                          if not np.any(np.all(front <= row, axis=1) & np.any(front < row, axis=1))})

    def test_theoretical_fixture_effects_have_exact_matched_meaning(self):
        rows = fixtures()
        self.assertEqual(rows["redundant"]["alternatives"]["greedy"]["edit_count"], 1)
        positive = rows["coordination_above_cost"]
        self.assertEqual(positive["search_regret"], 0.)
        self.assertEqual(positive["eligibility_regret"], 64.)
        self.assertTrue(positive["rejected_by_eligibility"])
        self.assertFalse(positive["rejected_by_cost"])
        negative = rows["coordination_below_cost"]
        self.assertTrue(negative["rejected_by_cost"])
        self.assertFalse(negative["rejected_by_eligibility"])
        witnesses = rows["exchange_changes_fewer_rows"]["tradeoff_witness"]
        single, pair = witnesses["accepted_single"], witnesses["two_bit_exchange"]
        self.assertGreater(single["bit_utility"], 0.)
        self.assertGreater(pair["gain"], 0.)
        self.assertLess(pair["bit_utility"], 0.)
        self.assertGreater(pair["edit_count"], single["edit_count"])
        self.assertLess(pair["output_distance"], single["output_distance"])
        equivalent = rows["equal_function_different_encoding"]
        self.assertEqual(equivalent["edit_count"], 2)
        self.assertEqual(equivalent["output_distance"], 0)
        self.assertEqual(rows["eight_inputs"]["neighborhood_size"], 65_536)
        interference = rows["global_interference"]
        self.assertLess(interference["one"], interference["before"])
        self.assertLess(interference["other"], interference["before"])
        self.assertGreater(interference["both"], interference["before"])
        batches = rows["batch_non_generalization"]
        self.assertEqual(batches["synthesis"]["entries"], batches["independent"]["entries"])
        self.assertGreater(batches["synthesis"]["gain"], 0)
        self.assertLess(batches["independent"]["gain"], 0)
        support = rows["persistent_invisible_support"]
        self.assertEqual(support["single_constituent_gains"], [0, 0])
        self.assertGreater(support["hypothetical_pressure_after_three_batches"][-1], 32)
        self.assertLess(support["reversed_evidence_batch_gain"], 0)

    def test_count_distance_derivative_matches_scalar_displacement(self):
        rng = np.random.default_rng(93)
        x = rng.integers(0, 2, (30, 4), dtype=np.uint8)
        bits = rng.integers(0, 2, (4, 2), dtype=np.uint8)
        q = rng.integers(-4, 5, len(x), dtype=np.int16).astype(np.float32) / 4
        rec = receiver(x, bits, 2, q)

        def loss(counts):
            s = np.where(q > 0, 2 - counts, counts - 1)
            return np.maximum(s, 0) @ np.abs(q)

        measured = [loss(rec.counts) - loss(rec.counts + d) for d in rec.displacement(range(8))]
        np.testing.assert_array_equal(rec.count_directed_opposition(), measured)


if __name__ == "__main__":
    unittest.main()
