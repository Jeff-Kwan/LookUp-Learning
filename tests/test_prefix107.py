"""Constructed optimization neighborhoods and independent scalar prefix oracles."""

import unittest

try:
    import numpy as np
except ModuleNotFoundError as error:
    raise unittest.SkipTest("NumPy is required for the array prefix optimizer") from error

from lrp.kernels106 import mixer_evidence, trace_bank
from lrp.optimizer106 import _greedy_receiver, fit_dense
from lrp.prefix107 import ranked_prefix_receiver


def _problem(inputs, fitting, old, *, threshold_count=1, bits=None, dtype=np.float32, threshold=32):
    inputs = np.asarray(inputs, dtype=np.uint8)
    bits = np.zeros((inputs.shape[1], 2), dtype=np.bool_) if bits is None else np.asarray(bits, dtype=np.bool_)
    table = np.arange(inputs.shape[1] + 1) >= threshold_count
    trace = trace_bank(inputs, bits[None], table[None])
    fitting = np.asarray(fitting, dtype=dtype)
    evidence = mixer_evidence(inputs, trace.u0, trace.u1, trace.d0, trace.d1, fitting[:, None])[0]
    opposing = np.where(bits, -evidence, evidence).astype(dtype)
    old = np.asarray(old, dtype=dtype)
    eligible = old + opposing >= threshold
    return (inputs, trace.counts[:, 0], table, fitting, bits.ravel(), opposing.ravel(), old.ravel(), eligible.ravel(),
            threshold)


def _scalar(problem):
    inputs, old_counts, activation, weights, bits, opposing, old, eligible, threshold = problem
    costs = [threshold - float(value) for value in old]
    ranked = sorted((entry for entry, allowed in enumerate(eligible) if allowed),
                    key=lambda entry: (costs[entry] - float(opposing[entry]), entry))
    base = [activation[count] for count in old_counts]
    edits = bits.copy()
    gain, charge, best, best_k, best_counts, best_cost, best_gain = 0, 0, 0, 0, old_counts, 0, 0
    for k, entry in enumerate(ranked, 1):
        edits[entry] = not edits[entry]
        counts = [sum(int(edits[2 * source + int(value)]) for source, value in enumerate(row)) for row in inputs]
        gain = sum(float(weight) * (int(activation[count]) - int(was))
                   for weight, count, was in zip(weights, counts, base, strict=True))
        charge += costs[entry]
        if gain - charge > best:
            best, best_k, best_counts, best_cost, best_gain = gain - charge, k, counts, charge, gain
    return ranked[:best_k], best_counts, best_gain, best_cost, best


class RankedPrefixTests(unittest.TestCase):
    def test_scalar_parity_for_random_displacements_across_chunks_and_precisions(self):
        rng = np.random.default_rng(107)
        for dtype in (np.float32, np.float64, np.int64):
            for size, fan in ((21, 9), (87, 13), (216, 35)):
                with self.subTest(dtype=dtype, size=size, fan=fan):
                    inputs = rng.integers(0, 2, size=(size, fan), dtype=np.uint8)
                    old = rng.integers(40, 64, size=(fan, 2))
                    table = rng.integers(0, 2, size=(fan + 1,), dtype=np.uint8).astype(bool)
                    bits = rng.integers(0, 2, size=(fan, 2), dtype=np.uint8).astype(bool)
                    fitting = rng.integers(-16, 17, size=size)
                    threshold = 64
                    if dtype != np.int64:
                        old, fitting, threshold = old / 2, fitting / 2, 32
                    problem = list(_problem(inputs, fitting, old, bits=bits, dtype=dtype, threshold=threshold))
                    trace = trace_bank(inputs, bits[None], table[None])
                    evidence = mixer_evidence(inputs, trace.u0, trace.u1, trace.d0, trace.d1,
                                              problem[3][:, None])[0].ravel()
                    problem[1], problem[2], problem[5] = trace.counts[:, 0], table, np.where(problem[4], -evidence, evidence)
                    problem[7] = problem[5] + problem[6] >= threshold
                    expected = _scalar(problem)
                    for budget in (1, 1024, 2 * 1024**2):
                        actual = ranked_prefix_receiver(*problem, max_working_bytes=budget)
                        np.testing.assert_array_equal(actual.indices, expected[0])
                        np.testing.assert_array_equal(actual.counts, expected[1])
                        self.assertEqual((actual.gain, actual.edit_cost, actual.objective_improvement), expected[2:])
                        self.assertEqual(actual.evaluations, int(problem[7].sum()) + 1)

    def test_redundancy_and_ties_prefer_lowest_rank_and_smaller_prefix(self):
        problem = _problem(np.ones((3, 4)), np.ones(3), np.tile([0, 31], (4, 1)))
        result = ranked_prefix_receiver(*problem)
        np.testing.assert_array_equal(result.indices, [1])
        np.testing.assert_array_equal(result.counts, np.ones(3))
        self.assertEqual(result.objective_improvement, 2)
        problem = _problem([[1]], [1], [[0, 31]])
        self.assertEqual(ranked_prefix_receiver(*problem).indices.size, 0)

    def test_best_prefix_can_recover_after_intermediate_penalty(self):
        problem = _problem([[1, 1, 0], [1, 1, 0], [0, 0, 1]], [2, 2, 3], [[0, 31], [0, 31], [0, 31]])
        result = ranked_prefix_receiver(*problem, max_working_bytes=1)
        np.testing.assert_array_equal(result.indices, [1, 3, 5])
        self.assertEqual(result.objective_improvement, 4)

    def test_greedy_can_skip_a_ranked_redundant_edit(self):
        problem = _problem([[1, 1, 0], [1, 1, 0], [0, 0, 1]], [2, 2, 2], [[0, 31], [0, 31], [0, 30.5]])
        np.testing.assert_array_equal(ranked_prefix_receiver(*problem).indices, [1])
        greedy, _, _ = _greedy_receiver(*problem)
        np.testing.assert_array_equal(greedy, [1, 5])

    def test_outside_eligibility_joint_rewrite_is_unreachable_to_both(self):
        problem = _problem([[1, 1], [1, 1]], [1, 1], [[0, 31.5], [0, 31.5]], threshold_count=2)
        result = ranked_prefix_receiver(*problem)
        self.assertEqual(result.evaluations, 1)
        self.assertFalse(result.indices.size)
        self.assertFalse(_greedy_receiver(*problem)[0].size)
        # Both edits together give two true outputs and cost one unit.
        self.assertEqual(2 - 2 * (32 - 31.5), 1)

    def test_optimizer_uses_original_pressure_for_selected_and_retained_bits(self):
        problem = _problem(np.ones((4, 3)), np.ones(4), [[31.98, 31], [30, 31], [29, 31]])
        inputs, counts, activation, weights, bits, opposing, old, _, _ = problem
        mixer = bits.reshape(1, 3, 2)
        previous = old.reshape(1, 3, 2)
        frozen = previous.copy()
        result = fit_dense(inputs, counts[:, None], mixer, activation[None], weights[:, None],
                           opposing.reshape(1, 3, 2), None, previous, None, threshold=32, unit_scale=1,
                           allocation="ranked-prefix")
        np.testing.assert_array_equal(np.flatnonzero(result.mixer_edits), [1])
        np.testing.assert_array_equal(previous, frozen)
        np.testing.assert_array_equal(result.mixer_pressure.copy().ravel()[::2], frozen.ravel()[::2])
        np.testing.assert_array_equal(result.mixer_pressure.ravel()[1::2], [0, 31.9375, 31.9375])
        self.assertEqual(result.mixer_pressure.dtype, np.dtype(np.float32))
        self.assertEqual(result.metrics["prefix_evaluations"], 4)


if __name__ == "__main__":
    unittest.main()
