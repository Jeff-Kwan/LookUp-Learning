"""Parity and local pressure-policy checks for the vectorized optimizer."""

from random import Random
import unittest

try:
    import numpy as np
except ModuleNotFoundError as error:
    raise unittest.SkipTest("NumPy is required for the array optimizer") from error

from lrp.adaptation105 import propose_dense_update
from lrp.dense import DenseReceiver
from lrp.graded_credit import PackedWeight, weighted_entry_evidence
from lrp.kernels106 import activation_evidence, mixer_evidence, trace_bank
from lrp.optimization import OptimizerState, _advance
from lrp.optimizer106 import DECAY_FACTOR, fit_dense, fit_head
from lrp.program import Program, forward


def _packed_rows(bits):
    return tuple(sum(int(row) << i for i, row in enumerate(signal)) for signal in np.asarray(bits).T)


def _word(values):
    return sum(int(value) << i for i, value in enumerate(np.ravel(values)))


def _packed_weights(vector):
    bits = []
    for sign in (-1, 1):
        value = np.maximum(0, sign * vector)
        planes = _packed_rows((value[:, None] >> np.arange(5)) & 1)
        highest = max((i for i, mask in enumerate(planes) if mask), default=-1)
        bits.append(planes[:highest + 1])
    return PackedWeight(*bits)


def _fit(inputs, mixer, activation, fitting, mixer_pressure, activation_pressure=None, **kwargs):
    trace = trace_bank(inputs, mixer, activation)
    mix = mixer_evidence(inputs, trace.u0, trace.u1, trace.d0, trace.d1, fitting)
    act = activation_evidence(trace.counts, fitting, activation.shape[1]) if activation_pressure is not None else None
    return fit_dense(
        inputs, trace.counts, mixer, activation, fitting, mix, act, mixer_pressure, activation_pressure, **kwargs,
    )


class VectorizedOptimizerTests(unittest.TestCase):
    def test_head_inertia_matches_packed_signed_arithmetic(self):
        rng = np.random.default_rng(22)
        bits = rng.integers(0, 2, size=(9, 8), dtype=np.uint8)
        evidence = rng.integers(-512, 512, size=bits.shape, dtype=np.int16)
        old = rng.integers(0, 512, size=bits.shape, dtype=np.int16)
        actual = fit_head(bits, evidence, old, threshold=512)
        for new, pressure, original, vote, old_pressure in zip(
            actual.bits, actual.pressure, bits, evidence, old, strict=True,
        ):
            expected = _advance(_word(original), vote.tolist(), old_pressure.tolist(), 512)
            self.assertEqual(_word(new), expected[0])
            self.assertEqual(tuple(pressure.tolist()), expected[1])
        with self.assertRaises(ValueError):
            fit_head(bits, np.full(bits.shape, np.iinfo(np.int64).max), old, threshold=512)
        with self.assertRaises(ValueError):
            fit_head(bits, np.full(bits.shape, np.iinfo(np.uint64).max, dtype=np.uint64), old, threshold=512)

    def test_random_q16_parity_for_all_receiver_policies(self):
        rng = Random(106)
        for fan, batch in ((3, 11), (5, 23), (8, 67)):
            inputs = np.array([[rng.randrange(2) for _ in range(fan)] for _ in range(batch)], dtype=np.uint8)
            width = 3
            mixer = np.array([[[rng.randrange(2) for _ in range(2)] for _ in range(fan)]
                              for _ in range(width)], dtype=np.uint8)
            activation = np.array([[rng.randrange(2) for _ in range(fan + 1)]
                                   for _ in range(width)], dtype=np.uint8)
            fitting = np.array([[rng.randrange(-16, 17) for _ in range(width)]
                                for _ in range(batch)], dtype=np.int64)
            mp = np.array([[[rng.randrange(512) for _ in range(2)] for _ in range(fan)]
                           for _ in range(width)], dtype=np.int64)
            ap = np.array([[rng.randrange(512) for _ in range(fan + 1)]
                           for _ in range(width)], dtype=np.int64)
            cells = tuple(DenseReceiver(tuple(range(fan)), _word(u), _word(t), True, True)
                          for u, t in zip(mixer, activation, strict=True))
            program = Program(fan, cells, tuple(range(fan, fan + width)))
            frozen = forward(program, _packed_rows(inputs), batch)
            old = OptimizerState(
                program, tuple(tuple(u.ravel().tolist()+t.tolist()) for u, t in zip(mp, ap, strict=True)),
            )
            weights = (PackedWeight(),) * fan + tuple(_packed_weights(column) for column in fitting.T)
            evidence = weighted_entry_evidence(program, frozen, weights, program.trainable_signals, batch)
            for mode in ("independent", "top-one", "greedy"):
                for conditional in (False, True):
                    with self.subTest(fan=fan, batch=batch, mode=mode, conditional=conditional):
                        expected = propose_dense_update(
                            old, frozen, evidence, batch, 512, weights=weights, mode=mode, conditional=conditional,
                        )
                        actual = _fit(
                            inputs, mixer, activation, fitting, mp, ap, threshold=512, allocation=mode,
                            conditional=conditional,
                        )
                        for i, cell in enumerate(expected.program.cells):
                            self.assertEqual(_word(actual.mixer[i]), cell.mixer)
                            self.assertEqual(_word(actual.activation[i]), cell.activation)
                            self.assertEqual(
                                tuple(actual.mixer_pressure[i].ravel().tolist()+actual.activation_pressure[i].tolist()),
                                expected.pressures[i],
                            )

    def test_top_one_ties_and_fixed_deferred_ceiling(self):
        x = np.ones((6, 3), dtype=np.uint8)
        m = np.zeros((1, 3, 2), dtype=np.uint8)
        t = np.array([[0, 1, 1, 1]], dtype=np.uint8)
        w = np.ones((6, 1))
        old = np.array([[[31.97, 31.0], [0.0, 31.2], [0.0, 31.2]]])
        result = _fit(x, m, t, w, old, threshold=32, unit_scale=1, allocation="top-one")
        # Active-row votes tie, prior pressure breaks the first tie, lowest
        # entry breaks the tie between the last two. Old inactive pressure
        # is above the deferred ceiling but below H and is kept as recorded.
        self.assertEqual(np.flatnonzero(result.mixer_edits).tolist(), [3])
        self.assertEqual(result.mixer_pressure.tolist(), [[[31.97, 31.9375], [0.0, 0.0], [0.0, 31.9375]]])

    def test_greedy_complementary_edits_and_strict_stopping(self):
        x = np.array([[1, 0], [1, 0], [0, 1], [0, 1]], dtype=np.uint8)
        m = np.zeros((1, 2, 2), dtype=np.uint8)
        t = np.array([[0, 1, 1]], dtype=np.uint8)
        w = np.ones((4, 1))
        old = np.array([[[0.0, 31.0], [0.0, 31.0]]])
        result = _fit(x, m, t, w, old, threshold=32, unit_scale=1, allocation="greedy")
        self.assertEqual(np.flatnonzero(result.mixer_edits).tolist(), [1, 3])
        self.assertEqual(result.metrics["marginal_evaluations"], 3)
        old[:, :, 1] = 30
        tie = _fit(x, m, t, w, old, threshold=32, unit_scale=1, allocation="greedy")
        self.assertEqual(tie.metrics["mixer"]["committed"], 0)
        np.testing.assert_array_equal(tie.mixer_pressure[:, :, 1], [[31.9375, 31.9375]])

    def test_residual_and_invalidation_reconcile_a_competitor_once(self):
        x = np.ones((6, 2), dtype=np.uint8)
        m = np.zeros((1, 2, 2), dtype=np.uint8)
        t = np.array([[0, 1, 1]], dtype=np.uint8)
        w = np.ones((6, 1))
        old = np.array([[[26.0, 31.0], [0.0, 29.0]]])
        for policy, remaining in (("original", 31.9375), ("residual", 29), ("invalidation", 0)):
            with self.subTest(policy=policy):
                result = _fit(
                    x, m, t, w, old, threshold=32, unit_scale=1, allocation="greedy", pressure_policy=policy, audit=True,
                )
                self.assertEqual(np.flatnonzero(result.mixer_edits).tolist(), [1])
                self.assertEqual(result.mixer_pressure.tolist(), [[[26, 0], [0, remaining]]])
                self.assertEqual(result.audit.pre_opposition[0, 1, 1], 6)
                self.assertEqual(result.audit.residual_opposition[0, 1, 1], 0)
                self.assertEqual(result.metrics["invalidated_entries"], int(policy == "invalidation"))
        t[0, 2] = 0
        reversal = _fit(
            x, m, t, w, old, threshold=32, unit_scale=1, allocation="greedy", pressure_policy="residual", audit=True,
        )
        self.assertEqual(reversal.audit.residual_opposition[0, 1, 1], -6)
        self.assertEqual(reversal.mixer_pressure[0, 1, 1], 23)

    def test_residual_matches_independent_counterfactual_after_conditional_fit(self):
        x = np.array([[0, 1], [1, 0], [1, 1], [0, 0]], dtype=np.uint8)
        m = np.array([[[0, 1], [0, 1]]], dtype=np.uint8)
        t = np.array([[0, 1, 0]], dtype=np.uint8)
        w = np.array([[-3], [1], [2], [2]], dtype=float) / 4
        mp, ap = np.full(m.shape, 31.875), np.full(t.shape, 31.875)
        result = _fit(
            x, m, t, w, mp, ap, threshold=32, unit_scale=1, allocation="greedy", conditional=True,
            pressure_policy="residual", audit=True,
        )
        self.assertTrue(result.mixer_edits.any())
        self.assertTrue(result.activation_edits.any())
        base = trace_bank(x, result.mixer, result.activation).outputs
        for index in np.ndindex(result.mixer.shape):
            changed = result.mixer.copy()
            changed[index] ^= True
            alternative = trace_bank(x, changed, result.activation).outputs
            expected = np.sum(w * (alternative.astype(int) - base.astype(int)))
            self.assertEqual(result.audit.residual_opposition[index], expected)
        hold = _fit(
            x, m, t, w, mp * 0, ap * 0, threshold=32, unit_scale=1, allocation="greedy",
            pressure_policy="residual", audit=True,
        )
        self.assertFalse(hold.audit.receiver_changed.any())
        np.testing.assert_array_equal(hold.audit.pre_opposition, hold.audit.residual_opposition)

    def test_decay_once_and_can_block_small_persistent_evidence(self):
        x = np.ones((4, 2), dtype=np.uint8)
        m = np.zeros((1, 2, 2), dtype=np.uint8)
        t = np.array([[0, 1, 1]], dtype=np.uint8)
        w = np.full((4, 1), 0.025)
        mp, ap = np.full(m.shape, 31.0), np.full(t.shape, 5.0)
        result = _fit(
            x, m, t, w, mp, ap, threshold=32, unit_scale=1, allocation="greedy", conditional=True,
            pressure_policy="decay",
        )
        self.assertFalse(result.mixer_edits.any())
        np.testing.assert_allclose(result.mixer_pressure[0, :, 1], 31 * DECAY_FACTOR + 0.1)
        self.assertAlmostEqual(result.activation_pressure[0, 0], 5 * DECAY_FACTOR + 0.1)
        state = np.zeros((2, 2))
        evidence = np.full_like(state, 0.1)
        for _ in range(1000):
            updated = fit_head(np.zeros_like(state), evidence, state, threshold=32, pressure_policy="decay")
            self.assertFalse(updated.accepted.any())
            state = updated.pressure
        self.assertLess(state.max(), 0.1 / (1 - DECAY_FACTOR))
        large = np.full_like(state, 1.0)
        synchronized = fit_head(np.zeros_like(state), large, np.full_like(state, 31.5), threshold=32,
                                pressure_policy="decay")
        self.assertTrue(synchronized.accepted.all())

    def test_residually_eligible_bit_waits_for_a_later_update(self):
        x = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0], [1, 1, 0], [1, 0, 1],
                      [0, 1, 1], [1, 1, 1]], dtype=np.uint8)
        m = np.array([[[0, 0], [0, 0], [1, 1]]], dtype=np.uint8)
        t = np.array([[0, 0, 1, 1]], dtype=np.uint8)
        w = np.array([[0], [1], [0.5], [-0.5], [-1], [1], [-1], [-0.5]])
        old = np.full(m.shape, 31.5)
        result = _fit(
            x, m, t, w, old, threshold=32, unit_scale=1, allocation="greedy",
            pressure_policy="residual", audit=True,
        )
        self.assertEqual(np.flatnonzero(result.mixer_eligible).tolist(), [0, 2])
        self.assertEqual(np.flatnonzero(result.mixer_edits).tolist(), [2])
        self.assertEqual(result.metrics["newly_eligible_after_residual"], 1)
        self.assertEqual(result.audit.residual_opposition[0, 2, 0], 0.5)
        self.assertEqual(result.mixer_pressure[0, 2, 0], 31.9375)
