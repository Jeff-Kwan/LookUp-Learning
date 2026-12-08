"""Self-normalized activation learning on controlled observation sequences."""

from itertools import product
import json
import unittest

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("statistical memory checks require NumPy") from None

from experiments.step12_statistical_probe import supervised_fixtures
from lrp.inertia import fit_dense
from lrp.kernels import activation_evidence, mixer_evidence, trace_bank
from lrp.statistical import StatisticalState, fit_statistical


def _advance(sequence, *, checkpoint_at=None):
    initial = np.asarray(sequence, dtype=np.float32)
    bits = np.zeros(initial[0].shape, dtype=np.bool_)
    state = StatisticalState.zeros(bits.shape)
    history = []
    for index, opposition in enumerate(initial, 1):
        observation = np.where(bits, -opposition, opposition)
        transition = fit_statistical(bits, observation, state)
        history.append(transition)
        bits, state = transition.bits, transition.state
        if index == checkpoint_at:
            state = StatisticalState.from_payload(json.loads(json.dumps(state.to_payload())))
    return history


class StatisticalEvidenceTests(unittest.TestCase):
    def test_uniform_rescaling_preserves_directional_support_and_commitments(self):
        sequence = np.asarray([2, -1, 2, 2, 2, 2, 0, -2, 2, 2, 2, 2], dtype=np.float32)[:, None, None]
        baseline = _advance(sequence)
        for scale in (0.00390625, 0.31, 1, 256):
            with self.subTest(factor=scale):
                changed = _advance(sequence * np.float32(scale))
                for current, ref in zip(changed, baseline, strict=True):
                    np.testing.assert_allclose(current.support, ref.support, rtol=3e-7)
                    np.testing.assert_array_equal(current.accepted, ref.accepted)
                    np.testing.assert_array_equal(current.reset, ref.reset)
                    self.assertEqual(current.state.signed.dtype, np.float32)
                    self.assertEqual(current.state.squared.dtype, np.float32)

    def test_zero_evidence_retains_memory_and_time_to_commit_counts_batches(self):
        sequence = [[[1, 2]], [[0, 2]], [[0, 2]], [[1, 2]], [[1, 0]], [[1, 0]]]
        history = _advance(sequence)
        for index in (1, 2):
            kept = history[index].state
            self.assertEqual(kept.signed[0, 0], 1)
            self.assertEqual(kept.squared[0, 0], 1)
            self.assertEqual(kept.age[0, 0], index + 1)
        self.assertTrue(history[3].accepted[0, 1])
        self.assertTrue(history[-1].accepted[0, 0])
        self.assertEqual(history[-1].age_before_commit[0, 0], 6)
        self.assertFalse(history[-1].state.signed.any())
        self.assertFalse(history[-1].state.squared.any())
        self.assertFalse(history[-1].state.age.any())

    def test_alternation_and_one_sided_resets_clear_both_accumulators(self):
        history = _advance([[[1, 1]], [[-1, -2]], [[1, 1]], [[-1, -2]], [[0, 0]]])
        for index in (1, 3):
            current = history[index]
            self.assertTrue(current.reset.all())
            self.assertFalse(current.state.signed.any())
            self.assertFalse(current.state.squared.any())
            self.assertFalse(current.state.age.any())
            self.assertEqual(current.metrics["nonpositive_episode_resets"], 2)
        self.assertTrue(all(not row.accepted.any() for row in history))

    def test_large_isolated_and_time_varying_evidence_differ_from_consistency(self):
        history = _advance([[[0.125, 48, 48]], [[0.125, 0, 1]], [[0.125, 0, 1]], [[0.125, 0, 1]]])
        first, last = history[0], history[-1]
        np.testing.assert_array_equal(first.support, [[1, 1, 1]])
        np.testing.assert_array_equal(last.accepted, [[True, False, False]])
        self.assertTrue(1 < last.support[0, 2] < 2)
        self.assertEqual(last.metrics["weak_commits"], 1)

    def test_serialization_resumes_support_and_commits_exactly(self):
        sequence = [[[0.125, 0.5]], [[0.25, 0]], [[0.5, -0.125]], [[0.25, 1]], [[0.5, 1]], [[0.5, 1]]]
        baseline = _advance(sequence)
        resumed = _advance(sequence, checkpoint_at=3)
        for expected, actual in zip(baseline, resumed, strict=True):
            np.testing.assert_array_equal(actual.support, expected.support)
            np.testing.assert_array_equal(actual.bits, expected.bits)
            self.assertEqual(actual.state.to_payload(), expected.state.to_payload())

    def test_all_addresses_and_adjacent_differences_of_arbitrary_lut(self):
        lut = np.asarray([[0, 1, 0, 0, 1, 0, 1]], dtype=np.uint8)
        fan_in = lut.shape[1] - 1
        inputs = np.asarray(list(product((0, 1), repeat=fan_in)), dtype=np.uint8)
        mixer = np.tile([[[0, 1]]], (1, fan_in, 1)).astype(np.uint8)
        trace = trace_bank(inputs, mixer, lut)
        addresses = inputs.sum(axis=1).astype(int)
        scalar = lut[0].tolist()
        np.testing.assert_array_equal(trace.outputs[:, 0], [scalar[a] for a in addresses])
        np.testing.assert_array_equal(trace.d0[:, 0], [scalar[min(a + 1, fan_in)] - scalar[a] for a in addresses])
        np.testing.assert_array_equal(trace.d1[:, 0], [scalar[a] - scalar[max(a - 1, 0)] for a in addresses])
        self.assertSetEqual(set(addresses), set(range(fan_in + 1)))

    def test_supervised_count_luts_learn_threshold_interval_parity_and_nonmonotonic_targets(self):
        cases = supervised_fixtures()
        self.assertEqual({case["target_family"] for case in cases}, {"threshold", "interval", "parity", "nonmonotonic"})
        for case in cases:
            with self.subTest(target=case["target"], evidence=case["absolute_aggregate_evidence"]):
                self.assertEqual(case["statistical"], [case["initial"]] * 3 + [case["target"]])
                expected_last = case["target"] if case["absolute_aggregate_evidence"] == 8 else case["initial"]
                self.assertEqual(case["ordinary"], [case["initial"]] * 3 + [expected_last])

    def test_conditional_observation_uses_the_proposed_counts_once(self):
        inputs = np.asarray([[0]] * 288 + [[1]] * 224, dtype=np.uint8)
        mixer = np.zeros((1, 1, 2), dtype=np.bool_)
        activation = np.asarray([[False, True]])
        fitting = np.asarray([[0.25]] * 288 + [[0.03125]] * 224, dtype=np.float32)
        trace = trace_bank(inputs, mixer, activation)
        g_mixer = mixer_evidence(inputs, trace.u0, trace.u1, trace.d0, trace.d1, fitting)
        g_lut = activation_evidence(trace.counts, fitting, 2)
        state = StatisticalState.zeros(activation.shape)
        args = (inputs, trace.counts, mixer, activation, fitting, g_mixer, g_lut,
                np.zeros_like(mixer, dtype=np.float32), np.zeros_like(state.signed))
        conditional = fit_dense(*args, threshold=32, conditional=True, activation_statistics=state)
        ordinary = fit_dense(*args, threshold=32, conditional=True)
        independent = fit_dense(*args, threshold=32, conditional=False, activation_statistics=state)
        actual = trace_bank(inputs, conditional.mixer, activation)
        np.testing.assert_array_equal(conditional.activation_counts, actual.counts)
        np.testing.assert_array_equal(ordinary.activation_counts, actual.counts)
        np.testing.assert_array_equal(independent.activation_counts, trace.counts)
        np.testing.assert_array_equal(conditional.activation_evidence, [[7, 72]])
        np.testing.assert_array_equal(conditional.activation_statistics.state.signed, [[7, 0]])
        np.testing.assert_array_equal(conditional.activation_statistics.state.squared, [[49, 0]])
        np.testing.assert_array_equal(ordinary.activation_pressure, [[7, 0]])
        np.testing.assert_array_equal(independent.activation_statistics.state.signed, [[79, 0]])
        self.assertFalse(state.signed.any())
        self.assertFalse(mixer.any())


if __name__ == "__main__":
    unittest.main()
