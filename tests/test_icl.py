"""Reference bit evidence and frozen-state checks for ICL."""

import unittest
from unittest.mock import patch

import numpy as np

from icl import ICLProgram, cqlut
from icl.count_loss import terminal_evidence
from icl.unary_count import UnaryCount, complement_moments, unary_visits
from icl.zoom_norm import zoom_norm


def scalar_features(tables, counts, mass):
    return np.asarray([[tables[j, min(15, 16 * int(value) // int(m))]
                        for j, value in enumerate(row)] for row, m in zip(counts, mass, strict=True)],
                      dtype=np.uint8)


def explicit_votes(bits, feature):
    return np.asarray([bits[:, j, value] for j, value in enumerate(feature)])


def scalar_ce(scores, target):
    p = scores + 1
    if np.ndim(target) == 0:
        return np.log(p.sum() / p[target])
    return -np.dot(target, np.log(p / p.sum()))


class PrimitiveTests(unittest.TestCase):
    def test_affine_packed_scalar_and_mass(self):
        rng = np.random.default_rng(10)
        mixer = UnaryCount.initialize(rng, 11, 5)
        tables = rng.integers(2, size=(11, 16), dtype=np.uint8)
        for masses in (12, np.array([23, 17, 9])):
            mass = np.broadcast_to(masses, (3,))
            counts = (rng.random((3, 11)) * (mass[:, None] + 1)).astype(np.int64)
            counts[0, :2] = [0, mass[0]]
            reader = cqlut.forward(tables, counts, masses)
            expected = scalar_features(tables, counts, mass)
            np.testing.assert_array_equal(reader.outputs, expected)
            np.testing.assert_array_equal(reader.addresses[0, :2], [0, 15])
            result = mixer.forward(reader.outputs)
            np.testing.assert_array_equal(result, [explicit_votes(mixer.bits, h).sum(axis=0) for h in expected])
            np.testing.assert_array_equal(result, mixer.forward(reader.outputs, packed=True))

    def test_intermediate_evidence_matches_scalar_moments(self):
        rng = np.random.default_rng(11)
        utility = rng.normal(size=(12, 4)).astype(np.float32)
        for embedding in (False, True):
            p = UnaryCount.initialize(rng, 5, 4, sparse=embedding)
            x = rng.integers(0, 2 if embedding else 21, size=(12, 5))
            tables = cqlut.midpoint(p.input_width)
            reader = None if embedding else cqlut.forward(tables, x, 20)
            features = x if reader is None else reader.outputs
            outgoing = p.evidence(features, utility)
            visits = unary_visits(features)
            moments = complement_moments(features, utility)
            for i, j, a in np.ndindex(p.bits.shape):
                g = utility[features[:, j] == a, i]
                self.assertEqual(visits[j, a], len(g))
                index = (i * features.shape[1] + j, a)
                exponent = int(moments.exponent[index])
                self.assertAlmostEqual(np.ldexp(float(moments.signed[index]), exponent), float(g.sum()), places=5)
                self.assertAlmostEqual(np.ldexp(float(moments.squared[index]), 2 * exponent),
                                       float(np.square(g).sum()), places=5)
                denom = np.linalg.norm(g) * np.sqrt(len(g))
                expected = (1 - 2 * int(p.bits[i, j, a])) * g.sum() / denom if denom else 0.
                self.assertAlmostEqual(outgoing[i, j, a], expected, places=6)
            if reader is not None:
                incoming = cqlut.evidence(tables, reader, p.backward(utility))
                for j, a in np.ndindex(tables.shape):
                    rows = reader.addresses[:, j] == a
                    g = utility[rows] @ p.weights[:, j]
                    denom = np.linalg.norm(g) * np.sqrt(len(g))
                    expected = (1 - 2 * int(tables[j, a])) * g.sum() / denom if denom else 0.
                    self.assertAlmostEqual(incoming[j, a], expected, places=6)
            np.testing.assert_array_equal(p.evidence(features, np.zeros_like(utility)), 0)
            if reader is not None:
                np.testing.assert_array_equal(cqlut.evidence(tables, reader, np.zeros_like(features)), 0)

    def test_terminal_receivers_and_bits_against_explicit_count_ce(self):
        p = UnaryCount.initialize(np.random.default_rng(12), 4, 3)
        tables = cqlut.midpoint(4)
        x = np.array([[0, 2, 2, 1], [1, 1, 0, 2], [2, 0, 1, 0], [1, 2, 0, 2]])
        reader = cqlut.forward(tables, x, 2)
        features = reader.outputs
        counts = p.forward(features)
        hard = np.array([0, 1, 2, 1])
        soft = .7 * np.eye(3)[hard] + .1
        for targets in (hard, soft, np.eye(3)[hard]):
            credit = terminal_evidence(p, features, counts, targets)
            with patch("icl.count_loss._SOFT_TILE_SIZE", counts.size * 2):
                tiled = terminal_evidence(p, features, counts, targets)
            for a, b in zip(credit, tiled, strict=True):
                np.testing.assert_array_equal(a, b)
            backward, exact, outgoing = credit
            incoming = cqlut.evidence(tables, reader, exact)
            wishes = np.zeros(features.shape)
            gains = np.zeros((len(x), *p.bits.shape))
            for b, j in np.ndindex(features.shape):
                scores = counts[b]
                h = features[b, j]
                rest = scores - p.bits[:, j, h]
                off, on = (scalar_ce(rest + p.bits[:, j, a], targets[b]) for a in (0, 1))
                wishes[b, j] = off - on
                before = scalar_ce(scores, targets[b])
                for i in range(p.output_width):
                    changed = scores.copy()
                    changed[i] += 1 - 2 * int(p.bits[i, j, h])
                    gains[b, i, j, h] = before - scalar_ce(changed, targets[b])
            np.testing.assert_allclose(backward, wishes, atol=4e-8)
            for j, a in np.ndindex(tables.shape):
                g = wishes[reader.addresses[:, j] == a, j]
                denom = np.linalg.norm(g) * np.sqrt(len(g))
                expected = (1 - 2 * int(tables[j, a])) * g.sum() / denom if denom else 0.
                self.assertAlmostEqual(incoming[j, a], expected, places=6)
            for i, j, a in np.ndindex(p.bits.shape):
                g = gains[features[:, j] == a, i, j, a]
                denom = np.linalg.norm(g) * np.sqrt(len(g))
                self.assertAlmostEqual(outgoing[i, j, a], g.sum() / denom if denom else 0., places=6)


class ICLTests(unittest.TestCase):
    def test_expanded_residual_forward_and_scalar_backward(self):
        rng = np.random.default_rng(4)
        network = ICLProgram.initialize(9, 3, 2, width=5, hidden_width=18)
        # Nonmonotonic tables test both signs and fractional endpoint probes.
        tables = (None, *(rng.integers(2, size=table.shape, dtype=np.uint8) for table in network.tables[1:]))
        network = ICLProgram(network.mixers, tables)
        x = rng.integers(2, size=(8, 9), dtype=np.uint8)
        y = np.arange(len(x)) % 3
        trace = network.forward(x)
        self.assertEqual(trace.stream_masses, (9, 27, 45))
        self.assertEqual(trace.readers[2].mass, 5)
        self.assertLessEqual(trace.counts[2].max(), 18)
        self.assertEqual(trace.counts[2].shape, (len(x), 5))
        np.testing.assert_array_equal(trace.scores, network.forward(x, packed=True).scores)
        np.testing.assert_array_equal(trace.scores,
                                      ICLProgram.from_payload(network.payload()).forward(x, packed=True).scores)
        stream = trace.counts[0]
        for i in (2, 4):
            np.testing.assert_array_equal(trace.norms[(i - 2) // 2].counts, zoom_norm(stream).counts)
            stream = stream + trace.counts[i]
        np.testing.assert_array_equal(trace.norms[-1].counts, zoom_norm(stream).counts)

        def read_back(index, wish):
            state = trace.readers[index]
            table = tables[index]
            mass = np.broadcast_to(state.mass, (len(x),))
            expected_difference = np.zeros(wish.shape, dtype=np.int8)
            for b, j in np.ndindex(wish.shape):
                s, m = int(state.counts[b, j]), int(mass[b])
                lo = max(0, min(15, (64 * s - m) // (4 * m)))
                hi = max(0, min(15, (64 * s + m) // (4 * m)))
                expected_difference[b, j] = int(table[j, hi]) - int(table[j, lo])
            np.testing.assert_array_equal(coverage[index], expected_difference)
            counts = wish * expected_difference * (32 / mass[:, None])
            gm = -(counts * state.counts).sum(axis=1) / mass
            return counts, gm

        def norm_back(index, counts, gm):
            result = counts.copy()
            for b, row in enumerate(trace.norms[index].counts):
                lo = row == row.min()
                hi = row == row.max()
                result[b, lo] -= (counts[b].sum() + gm[b]) / lo.sum()
                result[b, hi] += gm[b] / hi.sum()
            return result

        _, credit, coverage = network.backward(trace, y)
        gs = norm_back(-1, *read_back(-1, credit[-1]))
        for j in (4, 2):
            np.testing.assert_allclose(credit[j], gs, rtol=1e-6, atol=5e-7)
            branch, _ = read_back(j, gs @ network.mixers[j].weights)
            np.testing.assert_allclose(credit[j - 1], branch, rtol=1e-6, atol=5e-7)
            gs += norm_back((j - 2) // 2, *read_back(j - 1, branch @ network.mixers[j - 1].weights))
        np.testing.assert_allclose(credit[0], gs, rtol=1e-6, atol=4e-6)
        uniform = np.zeros_like(x)
        zeros = UnaryCount(network.mixers[0].bits * 0)
        uniform_network = ICLProgram((zeros, network.mixers[-1]), (None, tables[-1]))
        uniform_trace = uniform_network.forward(uniform)
        _, uniform_credit, _ = uniform_network.backward(uniform_trace, y)
        np.testing.assert_array_equal(uniform_trace.norms[-1].mass, 2)
        np.testing.assert_allclose(uniform_credit[0].sum(axis=1), 0, atol=1e-6)

    def test_initialization_controls_preserve_the_embedding_reader_and_head_seed(self):
        sparse = ICLProgram.initialize(112, 10, width=64)
        dense = ICLProgram.initialize(112, 10, width=64, ordinary_embedding=True)
        deeper = ICLProgram.initialize(112, 10, 3, width=64)
        self.assertIsNone(sparse.tables[0])
        self.assertIsNone(dense.tables[0])
        for p, lo, hi in ((sparse, .07, .13), (dense, .45, .55)):
            bits = p.mixers[0].bits
            self.assertTrue(lo < np.mean(bits[..., 0] != bits[..., 1]) < hi)
        self.assertEqual(sparse.payload()["projections"][-1], dense.payload()["projections"][-1])
        self.assertEqual(sparse.payload()["projections"][-1], deeper.payload()["projections"][-1])
        self.assertEqual(sparse.payload()["projections"][0], deeper.payload()["projections"][0])
