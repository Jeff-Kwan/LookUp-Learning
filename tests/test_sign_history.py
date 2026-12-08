"""Scalar sign-count oracles and lossless checkpoint coverage."""

from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("sign-history tests require NumPy") from None

from experiments.step122_checkpoint import load_checkpoint, save_checkpoint
from experiments.step122_learning import Condition, trainer_for
from lcl.adaptation import GlobalAdaptation, ScaledMoments
from lcl.architecture import build_programmable_classifier
from lcl.kernels import trace_bank
from lcl.sign_history import (SignAdaptation, SignCounts, SignEvidence,
                              mixer_sign_evidence, output_sign_evidence, receiving_sign_evidence)


def unary_evidence(examples):
    values = np.asarray(examples, dtype=np.float32)
    first, second = values.sum(axis=0), np.square(values).sum(axis=0)
    current = ScaledMoments(first, second, np.where(second, 0, -512).astype(np.int16))
    counts = SignCounts((values > 0).sum(axis=0, dtype=np.uint64), (values < 0).sum(axis=0, dtype=np.uint64))
    return SignEvidence(counts, current)


class SignHistoryTests(unittest.TestCase):
    def assert_evidence(self, reduced, examples):
        np.testing.assert_array_equal(reduced.counts.positive, (examples > 0).sum(axis=0))
        np.testing.assert_array_equal(reduced.counts.negative, (examples < 0).sum(axis=0))
        np.testing.assert_allclose(np.ldexp(reduced.current.signed, reduced.current.exponent), examples.sum(axis=0),
                                   rtol=2e-6, atol=2e-6)

    def test_addressed_counts_match_scalar_examples_and_packed_tails(self):
        rng = np.random.default_rng(123)
        x = rng.integers(0, 2, (51, 5), dtype=np.uint8)
        mixer = rng.integers(0, 2, (3, 5, 2), dtype=np.uint8)
        receiver = rng.integers(0, 2, (3, 6), dtype=np.uint8)
        frozen = trace_bank(x, mixer, receiver)
        wished = rng.integers(-6, 7, (51, 3)).astype(np.float32) / 5
        plan = np.zeros((len(x), *mixer.shape), dtype=np.float64)
        visited = np.zeros((len(x), *receiver.shape), dtype=np.float64)
        for i, example in enumerate(x):
            for j, lut in enumerate(receiver):
                address = int(sum(mixer[j, k, bit] for k, bit in enumerate(example)))
                visited[i, j, address] = wished[i, j]
                for k, bit in enumerate(example):
                    base = address - int(mixer[j, k, bit])
                    plan[i, j, k, bit] = wished[i, j] * (int(lut[base + 1]) - int(lut[base]))
        for packed in (False, True):
            self.assert_evidence(mixer_sign_evidence(frozen, wished, packed=packed), plan)
        self.assert_evidence(receiving_sign_evidence(frozen, wished, 6), visited)

        words = rng.integers(0, 4, (2, x.shape[1]), dtype=np.uint8)
        direct = SimpleNamespace(zero=wished[:, :2], one=wished[:, 1:])
        head = SimpleNamespace(scores=np.empty((len(x), 2)), tables=words.ravel(), features=x)
        votes = np.zeros((len(x), words.size, 2), dtype=np.float64)
        for i, example in enumerate(x):
            for j, population in enumerate(words):
                for k, (word, bit) in enumerate(zip(population, example, strict=True)):
                    values = direct.one if (word >> bit) & 1 else direct.zero
                    votes[i, j * len(example) + k, bit] = values[i, j]
        for packed in (False, True):
            self.assert_evidence(output_sign_evidence(head, direct, packed=packed), votes)

    def test_weak_and_strong_conflicts_keep_a_shared_graded_gate(self):
        bits = np.array([0, 0, 0, 1], dtype=np.uint8)
        examples = [[0.1, 0.1, 1, -1]] * 24 + [[-1, -8, -1, 0]]
        first = unary_evidence(examples)
        sign = SignAdaptation(threshold=3, eta=1)
        magnitude = GlobalAdaptation(threshold=3, eta=1)
        candidate = sign.step({"LUT": (bits, first)})["LUT"]
        reference = magnitude.step({"LUT": (bits, first.current)})["LUT"]
        np.testing.assert_array_equal(candidate.opposing, reference.opposing)
        np.testing.assert_array_equal(candidate.accepted, [True, False, True, True])
        np.testing.assert_array_equal(reference.accepted, [False, False, True, True])
        np.testing.assert_array_equal(candidate.counts.positive, [0, 24, 0, 0])
        np.testing.assert_array_equal(candidate.counts.negative, [0, 1, 0, 0])
        canceled = sign.step({"LUT": (candidate.bits, unary_evidence([[3, 0, 0, 0], [-3, 0, 0, 0]]))})["LUT"]
        self.assertEqual(tuple(canceled.counts.positive), (1, 24, 0, 0))
        self.assertEqual(tuple(canceled.counts.negative), (1, 1, 0, 0))
        self.assertFalse(canceled.accepted.any())

    def test_tiny_address_keeps_its_graded_gate_across_a_broad_bank(self):
        tiny = np.nextafter(np.float32(0), np.float32(1))
        wishes = np.array([[tiny], [2**60], [-(2**60)]], dtype=np.float32)
        trace = SimpleNamespace(features=np.array([[0], [1], [1]], dtype=np.uint8),
                                tables=np.array([0], dtype=np.uint8), scores=np.zeros_like(wishes))
        direct = SimpleNamespace(zero=wishes, one=np.zeros_like(wishes))
        evidence = output_sign_evidence(trace, direct)
        self.assertEqual(evidence.current.broad_groups, 1)
        np.testing.assert_array_equal(evidence.counts.positive, [[1, 1]])
        np.testing.assert_array_equal(evidence.counts.negative, [[0, 1]])
        bits = np.array([[0, 0]], dtype=np.uint8)
        candidate = SignAdaptation(threshold=1, eta=1).step({"head": (bits, evidence)})["head"]
        np.testing.assert_array_equal(candidate.accepted, [[True, False]])

    def test_wide_rational_square_comparison_and_atomic_overflow(self):
        limit = 2**64 - 1
        bits = np.zeros(5, dtype=np.uint8)
        fresh = unary_evidence([[1, 1, 1, 1, 1]])
        prior = [(limit - 1, 0), (limit - 1, limit - 1), (2**63 + 2**32, 2**63), (31, 0), (30, 0)]
        sign = SignAdaptation(threshold=np.float32(5.6), eta=1)
        payload = sign.to_payload()
        payload["families"]["LUT"] = dict(zip(("positive", "negative"), map(list, zip(*prior)), strict=True))
        sign = SignAdaptation.from_payload(json.loads(json.dumps(payload)))
        self.assertEqual(int(sign.states["LUT"].positive[0]), limit - 1)
        result = sign.step({"LUT": (bits, fresh)}, eta=0)["LUT"]
        m, d = float(sign.threshold).as_integer_ratio()
        expected = [(p + 1 - n)**2 * d**2 >= (p + 1 + n) * m**2 for p, n in prior]
        self.assertEqual(expected, [True, False, False, True, False])
        np.testing.assert_array_equal(result.eligible, expected)
        self.assertGreater(result.support[1], 0)
        before = sign.to_payload()
        self.assertEqual(before["families"]["LUT"]["positive"][0], limit)
        with self.assertRaises(OverflowError):
            sign.step({"LUT": (bits, fresh)})
        self.assertEqual(sign.to_payload(), before)

    def test_native_checkpoint_resumes_all_program_families(self):
        config = Condition("test-sign", policy="sign", depth=2, width=8, eta=0.5)
        rng = np.random.default_rng(121)
        batches = [(rng.integers(0, 2, (64, 12), dtype=np.uint8), rng.integers(0, 3, 64, dtype=np.intp))
                   for _ in range(5)]
        model = build_programmable_classifier(12, (8, 8), 3, 42, initialization="identity")
        continuous = trainer_for(config, model)
        for batch in batches[:2]:
            continuous.step(batch)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "sign.npz"
            save_checkpoint(path, continuous, asdict(config), {}, {}, [])
            saved = load_checkpoint(path, configuration=asdict(config))
        resumed = trainer_for(config, saved.model, state=saved.state, adaptation=saved.adaptation)
        for batch in batches[2:]:
            a, b = continuous.step(batch), resumed.step(batch)
            self.assertEqual(a.entries.keys(), b.entries.keys())
            for key in a.entries:
                left, right = a.entries[key], b.entries[key]
                np.testing.assert_array_equal(left.eligible, right.eligible)
                np.testing.assert_array_equal(left.accepted, right.accepted)
                for field in ("positive", "negative"):
                    self.assertEqual(getattr(right.counts, field).dtype, np.uint64)
                    np.testing.assert_array_equal(getattr(left.counts, field), getattr(right.counts, field))
        self.assertEqual(continuous.snapshot(), resumed.snapshot())
        self.assertEqual(continuous.adaptation.to_payload(), resumed.adaptation.to_payload())
