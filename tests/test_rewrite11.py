import itertools
import json
import unittest

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("NumPy is optional") from None

from lrp.kernels import trace_bank
from lrp.rewrite11 import (
    FUNCTIONAL_GAMMA,
    PendingRewriteTransition,
    assess,
    best_threshold,
    count_opposition,
    decode_thresholds,
    propose_receiver,
    rewrite_transition,
)


class RewriteTests(unittest.TestCase):
    def test_invisible_edits_collectively_cross_threshold_and_pay_cost(self):
        inputs = np.zeros((512, 2), dtype=np.uint8)
        counts = np.zeros(len(inputs), dtype=np.int32)
        q = np.full(len(inputs), 0.25, dtype=np.float32)
        bits = np.zeros(4, dtype=np.bool_)
        pressure = np.zeros_like(bits, dtype=np.float32)
        proposal = propose_receiver(inputs, counts, 2, bits, q, pressure)
        np.testing.assert_array_equal(proposal.indices, [0, 2])
        self.assertTrue(proposal.outputs.all())
        self.assertEqual(proposal.assessment.gain, 128)
        self.assertEqual(proposal.assessment.bit_cost, 64)
        self.assertEqual(proposal.assessment.utility, 64)
        self.assertEqual(assess(counts >= 2, counts + 1 >= 2, q).gain, 0)

    def test_same_neighborhood_can_be_blocked_by_remaining_bit_cost(self):
        inputs = np.zeros((32, 2), dtype=np.uint8)
        counts = np.zeros(len(inputs), dtype=np.int16)
        q = np.full(len(inputs), 0.5, dtype=np.float32)
        bits = np.zeros(4, dtype=np.bool_)
        pressure = np.zeros(4, dtype=np.float32)
        arguments = inputs, counts, 2, bits, q, pressure
        self.assertEqual(len(propose_receiver(*arguments).indices), 0)
        free = propose_receiver(*arguments, criterion="free")
        controlled = propose_receiver(*arguments, criterion="functional")
        np.testing.assert_array_equal(controlled.indices, free.indices)
        self.assertEqual(free.assessment.gain, 16)
        self.assertEqual(controlled.assessment.utility, 16 - len(inputs) * FUNCTIONAL_GAMMA)

    def test_shared_count_sensitivity_matches_every_isolated_count_distance(self):
        rng = np.random.default_rng(11)
        inputs = rng.integers(0, 2, (59, 7), dtype=np.uint8)
        mixer = rng.integers(0, 2, (4, 7, 2), dtype=np.uint8).astype(bool)
        thresholds = np.asarray([0, 2, 4, 8])
        activation = np.arange(8)[None, :] >= thresholds[:, None]
        q = rng.integers(-8, 9, (59, 4)).astype(np.float32) / 16
        frozen = trace_bank(inputs, mixer, activation).counts
        scores = count_opposition(inputs, frozen, mixer, q, thresholds)

        def objective(counts):
            d = np.where(q > 0, np.maximum(0, thresholds - counts),
                         np.maximum(0, counts - thresholds + 1))
            return (np.abs(q) * d).sum(axis=0, dtype=np.float32)

        old = objective(frozen)
        for source in range(inputs.shape[1]):
            for bit in (0, 1):
                alternative = mixer.copy()
                alternative[:, source, bit] ^= True
                new = trace_bank(inputs, alternative, activation).counts
                np.testing.assert_array_equal(scores[:, source, bit], old - objective(new))

    def test_threshold_fit_matches_independent_exhaustive_assessment(self):
        rng = np.random.default_rng(22)
        for criterion in ("free", "functional"):
            for _ in range(12):
                counts = rng.integers(0, 8, 60)
                q = rng.integers(-4, 5, 60).astype(np.float32) / 16
                prior = int(rng.integers(0, 9))
                old = counts >= prior
                new = best_threshold(counts, old, q, 7, prior, criterion)
                expected = [assess(old, counts >= candidate, q, criterion=criterion).utility
                            for candidate in range(9)]
                self.assertEqual(expected[new], max(expected))
        q = np.ones(8, dtype=np.float32)
        counts = np.arange(8)
        self.assertEqual(best_threshold(counts, counts >= 5, q, 7, 5), 0)
        self.assertEqual(best_threshold(counts, counts >= 5, -q, 7, 5), 8)

    def test_conditional_rewrite_fits_threshold_on_proposed_counts(self):
        inputs = np.asarray(list(itertools.product((0, 1), repeat=3)), dtype=np.uint8)
        counts = np.zeros(len(inputs), dtype=np.int16)
        bits = np.zeros(6, dtype=np.bool_)
        fitting = np.asarray([-.5, -1, 1, .5, .5, 1, -1, .5], dtype=np.float32)
        arguments = (inputs, counts, 2, bits, fitting, np.zeros(6, dtype=np.float32))
        fixed = propose_receiver(*arguments, generator="count", criterion="free")
        threshold = propose_receiver(*arguments, generator="threshold", criterion="free")
        joint = propose_receiver(*arguments, generator="count-threshold", criterion="free")
        self.assertGreater(joint.assessment.gain, max(fixed.assessment.gain, threshold.assessment.gain))
        self.assertEqual(joint.threshold, 1)
        proposed = bits.copy()
        proposed[joint.indices] ^= True
        tables = np.arange(4)[None, :] >= joint.threshold
        exact = trace_bank(inputs, proposed.reshape(1, 3, 2), tables)
        np.testing.assert_array_equal(joint.counts, exact.counts[:, 0])
        np.testing.assert_array_equal(joint.outputs, exact.outputs[:, 0])

    def test_exact_binary_geometry_is_not_the_parameter_distance(self):
        inputs = np.asarray(list(itertools.product((0, 1), repeat=3)), dtype=np.uint8)
        before = np.asarray([[[0, 1], [1, 1], [0, 0]]], dtype=np.bool_)
        swapped = before.copy()
        swapped[:, 1:] = swapped[:, 1:][:, ::-1]
        one_edit = before.copy()
        one_edit[0, 1, 0] = False
        activation = np.arange(4)[None, :] >= 2
        old = trace_bank(inputs, before, activation).outputs
        other = trace_bank(inputs, swapped, activation).outputs
        single = trace_bank(inputs, one_edit, activation).outputs
        self.assertEqual(np.count_nonzero(before ^ swapped), 4)
        self.assertEqual(np.count_nonzero(old ^ other), 0)
        self.assertEqual(np.count_nonzero(old ^ single), 2)
        np.testing.assert_array_equal(decode_thresholds(activation), [2])

    def test_only_committed_bits_reset_pressure_and_trace_remains_frozen(self):
        inputs = np.zeros((512, 2), dtype=np.uint8)
        counts = np.zeros((512, 1), dtype=np.int16)
        mixer = np.zeros((1, 2, 2), dtype=np.bool_)
        activation = np.arange(3)[None, :] >= 2
        pressure = np.full((1, 2, 2), 7, dtype=np.float32)
        evidence = np.zeros_like(pressure)
        fitting = np.full((512, 1), 0.25, dtype=np.float32)
        fit = rewrite_transition()(inputs, counts, mixer, activation, fitting, evidence, None,
                                   pressure, None, threshold=32, audit=True)
        np.testing.assert_array_equal(fit.mixer[0], [[True, False], [True, False]])
        np.testing.assert_array_equal(fit.mixer_pressure[0], [[0, 7], [0, 7]])
        self.assertEqual(fit.metrics["rewrite_ineligible_edits"], 2)
        self.assertEqual(fit.metrics["mixer"]["deferred"], 0)
        self.assertEqual(fit.mixer_pressure.dtype, np.float32)
        self.assertFalse(mixer.any())
        self.assertTrue((pressure == 7).all())
        self.assertFalse(counts.any())

    def test_saturated_receiver_with_zero_mixer_credit_can_move_operating_point(self):
        inputs = np.zeros((8, 2), dtype=np.uint8)
        counts = np.zeros((8, 1), dtype=np.int16)
        mixer = np.zeros((1, 2, 2), dtype=np.bool_)
        activation = np.arange(3)[None, :] >= 2
        fitting = np.full((8, 1), 0.25, dtype=np.float32)
        fit = rewrite_transition("threshold", "functional")(
            inputs, counts, mixer, activation, fitting, None, None, None, None, threshold=32,
        )
        self.assertFalse(fit.mixer.any())
        self.assertTrue(fit.activation.all())
        self.assertEqual(fit.metrics["rewrite_threshold_edits"], 1)
        self.assertEqual(fit.metrics["rewrite_behavioral_gain"], 2)
        self.assertEqual(fit.metrics["rewrite_output_movement"], 8)

    def test_pending_rewrite_anchors_accumulates_once_and_resumes_exactly(self):
        inputs = np.zeros((8, 2), dtype=np.uint8)
        counts = np.zeros((8, 1), dtype=np.int16)
        mixer = np.zeros((1, 2, 2), dtype=np.bool_)
        activation = np.arange(3)[None, :] >= 2
        pressure = np.zeros_like(mixer, dtype=np.float32)
        evidence = np.zeros_like(mixer, dtype=np.float32)
        pending = PendingRewriteTransition()

        def step(policy, wish, current=mixer):
            fitting = np.full((8, 1), wish, dtype=np.float32)
            current_counts = counts if current is mixer else trace_bank(inputs, current, activation).counts
            return policy(inputs, current_counts, current, activation, fitting, evidence, None,
                          pressure, None, threshold=32)

        first = step(pending, 1.5)
        self.assertFalse(first.mixer.any())
        self.assertEqual(first.metrics["pending_created"], 1)
        self.assertEqual(pending.pending[0].support, 12)
        idle = step(pending, 0)
        self.assertEqual(idle.metrics["pending_zero_gain"], 1)
        self.assertEqual(idle.metrics["pending_max_zero_gain_streak"], 1)
        restored = PendingRewriteTransition(json.loads(json.dumps(pending.checkpoint_state())))
        for wish, support in ((1.5, 24), (1.5, None)):
            original, resumed = step(pending, wish), step(restored, wish)
            np.testing.assert_array_equal(original.mixer, resumed.mixer)
            self.assertEqual(pending.checkpoint_state(), restored.checkpoint_state())
            if support is not None:
                self.assertEqual(pending.pending[0].support, support)
            else:
                np.testing.assert_array_equal(original.mixer[0], [[True, False], [True, False]])
                self.assertEqual(original.metrics["pending_committed_age"], 4)
                self.assertEqual(original.metrics["pending_count"], 0)

        step(pending, 1.5)
        rejected = step(pending, -1.5)
        self.assertFalse(rejected.mixer.any())
        self.assertEqual(rejected.metrics["pending_abandoned"], 1)
        self.assertEqual(rejected.metrics["pending_count"], 0)

        step(pending, 1.5)
        changed = mixer.copy()
        changed[0, 0, 1] = True
        invalidated = step(pending, 1, changed)
        self.assertEqual(invalidated.metrics["pending_anchor_losses"], 1)
        self.assertEqual(pending.pending[0].support, 8)
