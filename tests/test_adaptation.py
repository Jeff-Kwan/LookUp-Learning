"""Exact addressed evidence, scale preservation, and stochastic state."""

import json
from types import SimpleNamespace
import unittest

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("global adaptation tests require NumPy") from None

from lcl.adaptation import (GlobalAdaptation, ScaledMoments, deterministic_eligibility,
                            mixer_moments, output_moments, receiving_moments)
from lcl.kernels import trace_bank


def raw(moment):
    return (np.ldexp(moment.signed.astype(np.float64), moment.exponent),
            np.ldexp(moment.squared.astype(np.float64), 2 * moment.exponent))


def simple_moments(shape, signed, squared):
    return ScaledMoments(np.full(shape, signed, dtype=np.float32),
                         np.full(shape, squared, dtype=np.float32),
                         np.full(shape, 0 if squared else -512, dtype=np.int16))


class GlobalAdaptationTests(unittest.TestCase):
    def test_hidden_moments_match_explicit_examples(self):
        rng = np.random.default_rng(122)
        x = rng.integers(0, 2, size=(51, 5), dtype=np.uint8)
        mixer = rng.integers(0, 2, size=(3, 5, 2), dtype=np.uint8)
        receiving = rng.integers(0, 2, size=(3, 6), dtype=np.uint8)
        q = rng.standard_normal((51, 3), dtype=np.float32) * 0.25
        frozen = trace_bank(x, mixer, receiving)
        mixer_values = np.zeros((len(x), *mixer.shape))
        receiving_values = np.zeros((len(x), *receiving.shape))
        for row, example in enumerate(x):
            for receiver, lut in enumerate(receiving):
                count = int(sum(mixer[receiver, j, bit] for j, bit in enumerate(example)))
                receiving_values[row, receiver, count] = q[row, receiver]
                for j, bit in enumerate(example):
                    old = int(mixer[receiver, j, bit])
                    high, low = int(lut[count - old + 1]), int(lut[count - old])
                    mixer_values[row, receiver, j, bit] = q[row, receiver] * (high - low)
        for reduced, cases in ((mixer_moments(frozen, q), mixer_values),
                               (receiving_moments(frozen, q, 6), receiving_values)):
            first, second = raw(reduced)
            np.testing.assert_allclose(first, cases.sum(axis=0), rtol=2e-6, atol=1e-7)
            np.testing.assert_allclose(second, (cases * cases).sum(axis=0), rtol=2e-6, atol=1e-7)
            self.assertEqual(reduced.signed.dtype, np.float32)
            self.assertEqual(reduced.squared.dtype, np.float32)

    def test_output_moments_match_explicit_examples(self):
        rng = np.random.default_rng(139)
        features = rng.integers(0, 2, (40, 3), dtype=np.uint8)
        words = rng.integers(0, 4, (4, 3), dtype=np.uint8)
        direct = SimpleNamespace(zero=rng.standard_normal((40, 4), dtype=np.float32),
                                 one=rng.standard_normal((40, 4), dtype=np.float32))
        trace = SimpleNamespace(features=features, tables=words.ravel(), scores=np.empty((40, 4)))
        cases = np.zeros((len(features), words.size, 2), dtype=np.float64)
        for i, row in enumerate(features):
            for k, population in enumerate(words):
                for j, (word, address) in enumerate(zip(population, row, strict=True)):
                    current = (word >> address) & 1
                    cases[i, k * words.shape[1] + j, address] = (direct.one if current else direct.zero)[i, k]
        first, second = raw(output_moments(trace, direct))
        np.testing.assert_allclose(first, cases.sum(axis=0), rtol=2e-6, atol=4e-7)
        np.testing.assert_allclose(second, np.square(cases).sum(axis=0), rtol=2e-6, atol=4e-7)

    def test_independent_addresses_preserve_subnormal_moments_in_broad_groups(self):
        features = np.array([[0], [1]], dtype=np.uint8)
        mixer = np.array([[[0, 1]]], dtype=np.uint8)
        frozen = trace_bank(features, mixer, [[0, 1]])
        magnitude = np.array([2.0**-145, 2.0**90], dtype=np.float32).reshape(2, 1)
        direct = SimpleNamespace(zero=magnitude, one=magnitude)
        head = SimpleNamespace(features=features, tables=np.array([2]), scores=np.empty((2, 1)))
        with np.errstate(all="raise"):
            groups = (mixer_moments(frozen, magnitude), receiving_moments(frozen, magnitude, 2),
                      output_moments(head, direct))
        for group in groups:
            self.assertEqual(group.broad_groups, 1)
            first, second = raw(group)
            np.testing.assert_array_equal(first.ravel(), magnitude.ravel().astype(np.float64))
            np.testing.assert_array_equal(second.ravel(), np.square(magnitude.ravel().astype(np.float64)))
            np.testing.assert_array_equal(group.support(), np.ones(group.signed.shape, dtype=np.float32))

    def test_partitions_and_positive_scale_preserve_support(self):
        inputs = np.zeros((32, 1), dtype=np.uint8)
        mixer = np.array([[[0, 1]]], dtype=np.uint8)
        pattern = np.tile(np.array([2, 2, -1, 1], dtype=np.float32), 8)[:, None]
        expected = 32 / np.sqrt(80)
        for scale in (2.0**-132, 1, 2.0**89):
            for chunks in (1, 4, 16):
                with self.subTest(scale=scale, chunks=chunks):
                    learner = GlobalAdaptation(eta=0)
                    bits = np.zeros((1, 2), dtype=np.uint8)
                    for x, q in zip(np.array_split(inputs, chunks),
                                    np.array_split(pattern * np.float32(scale), chunks), strict=True):
                        trace = trace_bank(x, mixer, [[0, 1]])
                        fit = learner.step({"receiving": (bits, receiving_moments(trace, q, 2))})["receiving"]
                    self.assertAlmostEqual(float(fit.support[0, 0]), expected, places=6)
                    self.assertFalse(fit.accepted.any())

    def test_squared_eligibility_preserves_rounded_decisions_at_threshold(self):
        rng = np.random.default_rng(123)
        # Include normal and subnormal products and cases where M² overflows.
        q = np.ldexp(rng.uniform(0.5, 1, 3000).astype(np.float32),
                     rng.integers(-148, 128, 3000, dtype=np.int32))
        q = np.tile(q, 3)
        positive = rng.integers(0, 2, q.shape, dtype=bool)
        for threshold in map(np.float32, (0.7, 2, 4, 8, 2.0**-68, 2.0**65)):
            with self.subTest(threshold=threshold), np.errstate(under="ignore", over="ignore"):
                a, b, c = np.split(np.sqrt(q) * threshold, 3)
                m = np.concatenate((np.nextafter(a, np.float32(0)), b,
                                    np.nextafter(c, np.float32(np.inf))))
                m = np.minimum(m, np.finfo(np.float32).max)
                state = ScaledMoments(m, q, np.zeros(m.shape, dtype=np.int16))
                expected = positive & (state.support() >= threshold)
                np.testing.assert_array_equal(deterministic_eligibility(state, threshold, positive), expected)

    def test_exact_alignment_matches_ldexp_in_common_and_broad_ranges(self):
        rng = np.random.default_rng(124)
        for spread in (40, 125, 275):
            with self.subTest(spread=spread), np.errstate(under="ignore"):
                def make():
                    powers = rng.integers(-148, -148 + spread, size=1000, dtype=np.int16)
                    powers[rng.random(1000) < 0.4] = -512
                    live = powers != -512
                    signed = rng.uniform(-0.5, 0.5, 1000).astype(np.float32) * live
                    squared = rng.uniform(0.25, 1.0, 1000).astype(np.float32) * live
                    return ScaledMoments(signed, squared, powers)

                old, current = make(), make()
                target = np.maximum(old.exponent, current.exponent)
                a, b = (group.exponent.astype(np.int32) - target for group in (old, current))
                fit = old.merged(current)
                np.testing.assert_array_equal(fit.exponent, target)
                for observed, expected in (
                    (fit.signed, np.ldexp(old.signed, a) + np.ldexp(current.signed, b)),
                    (fit.squared, np.ldexp(old.squared, 2 * a) + np.ldexp(current.squared, 2 * b)),
                ):
                    np.testing.assert_array_equal(observed.view(np.uint32), expected.view(np.uint32))

    def test_lazy_support_describes_precommit_moments_and_resets_only_edits(self):
        bits = np.zeros(3, dtype=np.uint8)
        adapter = GlobalAdaptation(threshold=4, eta=1)
        history = simple_moments(bits.shape, 10, 8)
        adapter.step({"head": (bits, history)})
        batch = ScaledMoments(np.array([10, -10, 0], dtype=np.float32),
                              np.array([8, 8, 8], dtype=np.float32), np.zeros(3, dtype=np.int16))
        fit = adapter.step({"head": (bits, batch)})["head"]
        np.testing.assert_array_equal(fit.support, [5, 0, 2.5])
        np.testing.assert_array_equal(fit.opposing, [10, -10, 0])
        np.testing.assert_array_equal(fit.moments.signed, [0, 0, 10])
        np.testing.assert_array_equal(fit.moments.squared, [0, 16, 16])
        np.testing.assert_array_equal(batch.squared, [8, 8, 8])

    def test_small_weak_credit_can_select_redundant_but_not_invisible_complements(self):
        inputs = np.zeros((16, 2), dtype=np.uint8)
        mixer = np.zeros((1, 2, 2), dtype=np.uint8)
        q = np.full((16, 1), np.float32(2.0**-135))
        for receiving, eligible in (([[0, 1, 1]], 2), ([[0, 0, 1]], 0)):
            trace = trace_bank(inputs, mixer, receiving)
            adapter = GlobalAdaptation(eta=1)
            fit = adapter.step({"mixer": (mixer, mixer_moments(trace, q))})["mixer"]
            self.assertEqual(int(fit.accepted.sum()), eligible)
            self.assertFalse(fit.moments.squared.any())
            # Each individual edit crosses only the first threshold; the second
            # requires both and provides no local single-edit evidence.
            edited = mixer.copy()
            edited[:, 0, 0] = 1
            alone = int(trace_bank(inputs, edited, receiving).outputs.sum())
            edited[:, 1, 0] = 1
            together = int(trace_bank(inputs, edited, receiving).outputs.sum())
            self.assertEqual(alone, 16 if eligible else 0)
            self.assertEqual(together, 16)

    def test_independent_draws_resets_and_checkpoint_replay(self):
        spans = (16384, 2)
        bits = np.zeros(spans, dtype=np.uint8)
        values = simple_moments(spans, 16, 16)
        trainer = GlobalAdaptation(threshold=4, eta=1 / 4, seed=182)
        initial = trainer.step({"mixer": (bits, values)})["mixer"]
        self.assertTrue(initial.eligible.all())
        self.assertLess(abs(initial.accepted.mean() - 0.25), 0.01)
        self.assertLess(abs(np.all(initial.accepted, axis=1).mean() - 0.0625), 0.01)
        np.testing.assert_array_equal(initial.moments.signed, np.where(initial.accepted, 0, 16))
        np.testing.assert_array_equal(initial.moments.squared, np.where(initial.accepted, 0, 16))
        second = trainer.step({"mixer": (initial.bits, values)})["mixer"]
        restored = GlobalAdaptation.from_payload(trainer.to_payload(arrays=True))
        restored_json = GlobalAdaptation.from_payload(json.loads(json.dumps(trainer.to_payload())))
        expected = trainer.step({"mixer": (second.bits, values)})["mixer"]
        for clone in (restored, restored_json):
            result = clone.step({"mixer": (second.bits, values)})["mixer"]
            np.testing.assert_array_equal(result.accepted, expected.accepted)
            np.testing.assert_array_equal(result.moments.signed, expected.moments.signed)
            self.assertEqual(clone.to_payload()["rng"], trainer.to_payload()["rng"])

    def test_negative_histories_and_absolute_pressure_with_deferred_commit(self):
        bits = np.zeros(2, dtype=np.uint8)
        neg = simple_moments(bits.shape, -16, 16)
        pos = simple_moments(bits.shape, 16, 16)
        trainer = GlobalAdaptation(eta=1)
        a = trainer.step({"output": (bits, neg)})["output"]
        self.assertTrue((a.moments.signed == -16).all())
        b = trainer.step({"output": (bits, pos)})["output"]
        self.assertFalse(b.eligible.any())
        self.assertTrue((b.moments.squared == 32).all())

        ordinary = GlobalAdaptation(memory="ordinary", threshold=5, eta=0)
        trial = ordinary.step({"head": (bits, pos)})["head"]
        self.assertTrue(trial.eligible.all())
        self.assertFalse(trial.accepted.any())
        np.testing.assert_array_equal(ordinary.states["head"], [5, 5])
        zero = simple_moments(bits.shape, 0, 0)
        self.assertFalse(ordinary.step({"head": (bits, zero)}, eta=1)["head"].accepted.any())
        result = ordinary.step({"head": (bits, pos)}, eta=1)["head"]
        self.assertTrue(result.accepted.all())
        np.testing.assert_array_equal(ordinary.states["head"], [0, 0])

    def test_failed_global_proposal_rolls_back_the_random_stream(self):
        trainer = GlobalAdaptation(eta=1 / 4)
        before = trainer.to_payload()
        bits = np.zeros(2, dtype=np.uint8)
        good = simple_moments((2,), 16, 16)
        nonfinite = simple_moments((2,), np.nan, 16)
        with self.assertRaisesRegex(ValueError, "finite"):
            trainer.step({"mixer": (bits, good), "head": (bits, nonfinite)})
        self.assertEqual(before, trainer.to_payload())


if __name__ == "__main__":
    unittest.main()
