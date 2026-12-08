"""Exact packed and scalar references for the dense array kernels."""

from random import Random
import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from lrp.kernels106 import (
        activation_evidence, adjacent, dense_bank, exact_matmul, mixer_evidence,
        pack_columns, trace_bank, unpack_columns, unpack_words,
    )

from lrp.aggregation import decode_counts
from lrp.bitvectors import batch_mask, pack
from lrp.dense import DenseReceiver, dense_evidence, dense_trace
from lrp.graded_credit import PackedWeight


def _packed_weight(values):
    return PackedWeight(*(tuple(pack(
        (sign * value >> place) & 1 if sign * value > 0 else 0 for value in values
    ) for place in range(5)) for sign in (-1, 1)))


@unittest.skipUnless(np is not None, "array kernels require NumPy")
class DenseArrayKernelTests(unittest.TestCase):
    def setUp(self):
        self.rng = Random(106)

    def _bank(self, size, fan_in, width):
        sources = tuple(self.rng.sample(range(fan_in + 2), fan_in))
        packed = tuple(self.rng.getrandbits(size) for _ in range(fan_in + 2))
        cells = tuple(DenseReceiver(
            sources, self.rng.getrandbits(2 * fan_in), self.rng.getrandbits(fan_in + 1)
        ) for _ in range(width))
        inputs = unpack_columns(tuple(packed[i] for i in sources), size)
        return cells, packed, inputs

    def test_conversion_preserves_first_example_and_batch_padding(self):
        for size in (0, 1, 7, 8, 17, 216, 512):
            words = (1 if size else 0, self.rng.getrandbits(size), (1 << size) - 1, 0)
            decoded = unpack_columns(words, size)
            self.assertEqual(decoded.shape, (size, len(words)))
            self.assertTrue(decoded.flags.c_contiguous)
            self.assertEqual(pack_columns(decoded), words)
            for row in range(size):
                self.assertEqual(tuple(decoded[row]), tuple(word >> row & 1 for word in words))
        with self.assertRaises(ValueError):
            unpack_columns((128,), 7)

    def test_exact_contraction_in_float32_float64_and_integer_fallback(self):
        for left, right in (
            (np.array([[3, -1], [4, 7]], dtype=np.int8), np.array([[1, 5], [-2, 1]])),
            (np.array([[2**24 + 1, -(2**24 - 1)]]), np.array([[1], [1]])),
            (np.array([[2**53 + 1, -(2**53 - 1)]]), np.array([[1], [1]])),
            (np.array([[2**63, 2**63]], dtype=np.uint64), np.array([[1], [1]])),
            (np.array([[-2**63, 2**63-1]], dtype=np.int64), np.array([[-1], [-1]])),
        ):
            expected = [[sum(int(a) * int(b) for a, b in zip(row, column))
                         for column in right.T] for row in left]
            for use_blas in (True, False):
                with self.subTest(expected=expected, use_blas=use_blas):
                    self.assertEqual(exact_matmul(left, right, use_blas=use_blas).tolist(), expected)

    def test_forward_affine_and_adjacent_equal_independent_scalar_and_packed(self):
        for size, fan_in, width in ((5, 1, 2), (17, 11, 5), (216, 29, 7), (512, 37, 9)):
            with self.subTest(size=size, fan_in=fan_in, width=width):
                cells, packed, inputs = self._bank(size, fan_in, width)
                full = batch_mask(size)
                frozen = [dense_trace(cell, packed, full) for cell in cells]
                counts = np.array([decode_counts(state.planes, size) for state in frozen]).T
                output = unpack_columns(tuple(state.output for state in frozen), size)
                for trace in (
                    dense_bank(cells, inputs), dense_bank(cells, inputs, method="integer"),
                    dense_bank(cells, inputs, counts=counts),
                ):
                    np.testing.assert_array_equal(trace.counts, counts)
                    np.testing.assert_array_equal(trace.outputs, output)
                    self.assertEqual(trace.sources, cells[0].sources)
                    for receiver, cell in enumerate(cells):
                        for example, row in enumerate(inputs):
                            score = sum(cell.mixer >> (2 * source + int(value)) & 1
                                        for source, value in enumerate(row))
                            here = cell.activation >> score & 1
                            above = cell.activation >> min(score + 1, fan_in) & 1
                            below = cell.activation >> max(score - 1, 0) & 1
                            self.assertEqual((score, here, above - here, here - below), (
                                trace.counts[example, receiver], trace.outputs[example, receiver],
                                trace.d0[example, receiver], trace.d1[example, receiver],
                            ))

    def test_adjacent_extreme_counts_and_signed_sensitivities(self):
        counts = np.array([[0, 3], [3, 0]], dtype=np.uint16)
        table = np.array([[1, 0, 1, 0], [0, 1, 0, 1]], dtype=np.uint8)
        out, d0, d1 = adjacent(counts, table)
        np.testing.assert_array_equal(out, [[1, 1], [0, 0]])
        np.testing.assert_array_equal(d0, [[-1, 0], [0, 1]])
        np.testing.assert_array_equal(d1, [[0, 1], [-1, 0]])
        self.assertEqual(d0.dtype.kind, "i")
        with self.assertRaises(ValueError):
            adjacent(np.array([[4, 0]]), table)

    def test_fixed_matrix_evidence_matches_weighted_and_ordinary_masked_popcounts(self):
        size = 216
        cells, packed, inputs = self._bank(size, 47, 7)
        bits = np.stack((unpack_words(tuple(cell.mixer for cell in cells), 94)[:, ::2],
                         unpack_words(tuple(cell.mixer for cell in cells), 94)[:, 1::2]), axis=-1)
        tables = unpack_words(tuple(cell.activation for cell in cells), 48)
        trace = trace_bank(inputs, bits, tables)
        for bound in (1, 16):
            rho = np.array([[self.rng.randint(-bound, bound) for _ in cells] for _ in range(size)], dtype=np.int8)
            mixers = mixer_evidence(inputs, trace.u0, trace.u1, trace.d0, trace.d1, rho)
            activation = activation_evidence(trace.counts, rho, 48)
            for receiver, cell in enumerate(cells):
                full = batch_mask(size)
                frozen = dense_trace(cell, packed, full)
                q = tuple(map(int, rho[:, receiver]))
                if bound == 1:
                    expected = dense_evidence(cell, packed, frozen, full,
                                              preferences=(pack(v < 0 for v in q), pack(v > 0 for v in q)))
                else:
                    expected = dense_evidence(cell, packed, frozen, full, weight=_packed_weight(q))
                actual = tuple(mixers[receiver].ravel()) + tuple(activation[receiver])
                self.assertEqual(actual, expected)

    def test_float_entry_evidence_matches_explicit_finite_interventions(self):
        size, fan_in, width = 29, 6, 4
        cells, _, inputs = self._bank(size, fan_in, width)
        trace = dense_bank(cells, inputs)
        rho = np.array([[self.rng.uniform(-1, 1) for _ in cells] for _ in range(size)])
        mixers = mixer_evidence(inputs, trace.u0, trace.u1, trace.d0, trace.d1, rho)
        activations = activation_evidence(trace.counts, rho, fan_in + 1)
        for receiver, cell in enumerate(cells):
            def scalar(source, value, forced):
                total = 0.0
                for row, weight in zip(inputs, rho[:, receiver]):
                    count = sum(forced if i == source and bit == value else cell.mixer >> (2 * i + bit) & 1
                                for i, bit in enumerate(map(int, row)))
                    total += weight * (cell.activation >> count & 1)
                return total

            for source in range(fan_in):
                for value in (0, 1):
                    difference = scalar(source, value, 1) - scalar(source, value, 0)
                    self.assertAlmostEqual(mixers[receiver, source, value], difference, places=13)
            for count in range(fan_in + 1):
                expected = sum(float(weight) for observed, weight in zip(trace.counts[:, receiver], rho[:, receiver])
                               if observed == count)
                self.assertAlmostEqual(activations[receiver, count], expected, places=13)

    def test_large_fixed_evidence_neither_rounds_nor_wraps(self):
        counts = np.array([[0], [0], [1]])
        weights = np.array([[2**63 - 1], [2**63 - 1], [-2**63]], dtype=np.int64)
        actual = activation_evidence(counts, weights, 2)
        self.assertEqual(actual.tolist(), [[2**64-2, -2**63]])
        inputs = np.zeros((2, 1), dtype=np.uint8)
        unary = np.zeros((1, 1), dtype=np.uint8)
        sensitivity = np.ones((2, 1), dtype=np.int8)
        weights = np.array([[2**53 + 1], [1]], dtype=np.int64)
        actual = mixer_evidence(inputs, unary, unary, sensitivity, sensitivity, weights)
        self.assertEqual(actual.tolist(), [[[2**53 + 2, 0]]])
