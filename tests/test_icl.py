"""Reference interventions and frozen-state checks for ICL."""

from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np

from lcl.adaptation import complement_moments, unary_visits
from lcl.icl import ICLLearner, ICLProgram
from lcl.projection import Projection
from lcl.projection_credit import ProjectionCredit, TerminalProjectionCredit
from lcl.refinement import Refinement, RefinementConfig
from lcl.zoom_norm import zoom_norm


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


class ProjectionTests(unittest.TestCase):
    def test_affine_packed_scalar_and_mass(self):
        rng = np.random.default_rng(10)
        projection = Projection.initialize(rng, 11, 5)
        tables = rng.integers(2, size=(11, 16), dtype=np.uint8)
        projection = projection.revised(tables=tables)
        for masses in (12, np.array([23, 17, 9])):
            mass = np.broadcast_to(masses, (3,))
            counts = (rng.random((3, 11)) * (mass[:, None] + 1)).astype(np.int64)
            counts[0, :2] = [0, mass[0]]
            trace = projection.forward(counts, masses)
            expected = scalar_features(tables, counts, mass)
            np.testing.assert_array_equal(trace.features, expected)
            np.testing.assert_array_equal(trace.reader.addresses[0, :2], [0, 15])
            np.testing.assert_array_equal(trace.counts, [explicit_votes(projection.bits, h).sum(axis=0)
                                                        for h in expected])
            np.testing.assert_array_equal(trace.counts, projection.forward(counts, masses, packed=True).counts)
        _ = projection.weights
        _ = projection.packed
        reader_only = projection.revised(tables=1 - tables)
        self.assertIs(reader_only.weights, projection.weights)
        self.assertIs(reader_only.packed, projection.packed)
        self.assertIsNot(projection.revised(bits=1 - projection.bits).packed, projection.packed)

    def test_intermediate_replacement_and_candidate_evidence(self):
        rng = np.random.default_rng(11)
        utility = rng.normal(size=(12, 4)).astype(np.float32)
        for embedding in (False, True):
            published = Projection.initialize(rng, 5, 4, embedding=embedding)
            candidate = Projection.initialize(rng, 5, 4, embedding=embedding)
            if embedding:
                x = rng.integers(2, size=(12, 5), dtype=np.uint8)
                trace, read = published.forward(x), None
                features = trace.features
            else:
                x = rng.integers(0, 21, size=(12, 5))
                trace = published.forward(x, 20)
                candidate = candidate.revised(tables=1 - candidate.tables)
                read = candidate.read_again(trace.reader)
                features = read.outputs
            local = ProjectionCredit(utility)
            gain, _ = local.proposals(published, trace, candidate, features)
            expected = np.stack([(explicit_votes(candidate.bits, h).astype(np.int8)
                                  - explicit_votes(published.bits, r)) @ g
                                 for h, r, g in zip(features, trace.features, utility, strict=True)])
            np.testing.assert_allclose(gain, expected, atol=5e-7)
            unchanged_features = trace.features if embedding else trace.features.copy()
            unchanged, _ = local.proposals(published, trace, published, unchanged_features)
            np.testing.assert_array_equal(unchanged, 0)
            outgoing, incoming = local.development(candidate, features, read, None)
            visits = unary_visits(features)
            moments = complement_moments(features, utility)
            for i, j, a in np.ndindex(candidate.bits.shape):
                g = utility[features[:, j] == a, i]
                self.assertEqual(visits[j, a], len(g))
                exponent = int(moments.exponent[i * features.shape[1] + j, a])
                for stat, power, want in ((moments.signed, exponent, g.sum()),
                                          (moments.squared, 2 * exponent, (g * g).sum())):
                    value = np.ldexp(float(stat[i * features.shape[1] + j, a]), power)
                    self.assertAlmostEqual(value, float(want), places=5)
                norm = np.linalg.norm(g) * np.sqrt(len(g))
                evidence = (1 - 2 * int(candidate.bits[i, j, a])) * g.sum() / norm if norm else 0.
                self.assertAlmostEqual(outgoing[i, j, a], evidence, places=6)
            if read is not None:
                for j, a in np.ndindex(candidate.tables.shape):
                    rows = read.addresses[:, j] == a
                    g = utility[rows] @ candidate.weights[:, j]
                    norm = np.linalg.norm(g) * np.sqrt(len(g))
                    expected = (1 - 2 * int(candidate.tables[j, a])) * g.sum() / norm if norm else 0.
                    self.assertAlmostEqual(incoming[j, a], expected, places=6)
            outgoing, incoming = ProjectionCredit(np.zeros_like(utility)).development(candidate, features, read, None)
            np.testing.assert_array_equal(outgoing, 0)
            if read is not None:
                np.testing.assert_array_equal(incoming, 0)

    def test_terminal_replacement_receivers_and_bits_against_ce(self):
        rng = np.random.default_rng(12)
        x = np.array([[0, 2, 2, 1], [1, 1, 0, 2], [2, 0, 1, 0], [1, 2, 0, 2]])
        published = Projection.initialize(rng, 4, 3)
        candidate = Projection.initialize(rng, 4, 3).revised(tables=1 - published.tables)
        trace = published.forward(x, 2)
        read = candidate.read_again(trace.reader)
        hard = np.array([0, 1, 2, 1])
        soft = .7 * np.eye(3)[hard] + .1
        for labels in (hard, soft, np.eye(3)[hard]):
            local = TerminalProjectionCredit(published, trace, labels)
            before = local.development(published, trace.features, trace.reader, None)
            identical = published.revised()
            same = identical.read_again(trace.reader)
            gain, state = local.proposals(published, trace, identical, same.outputs)
            np.testing.assert_array_equal(gain, 0)
            with patch.object(local, "_soft_tiles", return_value=(slice(0, 2), slice(2, 4))):
                after = local.development(identical, same.outputs, same, state)
            for a, b in zip(before, after, strict=True):
                np.testing.assert_array_equal(a, b)
            for projection, features, addresses, reference in ((published, trace.features, trace.reader, True),
                                                                (candidate, read.outputs, read, False)):
                gains, context = local.proposals(published, trace, projection, features)
                outgoing, receiving = local.development(projection, features, addresses, context)
                expected_gains = np.zeros(features.shape)
                wishes = np.zeros(features.shape)
                bit_gains = np.zeros((len(x), *candidate.bits.shape))
                for b, j in np.ndindex(features.shape):
                    frozen = trace.counts[b]
                    h, r = features[b, j], trace.features[b, j]
                    before = frozen - published.bits[:, j, r]
                    after = before + projection.bits[:, j, h]
                    ce = scalar_ce(after, labels[b])
                    expected_gains[b, j] = scalar_ce(frozen, labels[b]) - ce
                    off, on = (scalar_ce(before + projection.bits[:, j, s], labels[b]) for s in (0, 1))
                    wishes[b, j] = off - on
                    for i in range(projection.output_width):
                        changed = after.copy()
                        changed[i] += 1 - 2 * int(projection.bits[i, j, h])
                        bit_gains[b, i, j, h] = ce - scalar_ce(changed, labels[b])
                np.testing.assert_allclose(gains, expected_gains, atol=3e-8)
                if reference:
                    np.testing.assert_allclose(local.published_wish, wishes, atol=4e-8)
                for j, a in np.ndindex(projection.tables.shape):
                    g = wishes[addresses.addresses[:, j] == a, j]
                    norm = np.linalg.norm(g) * np.sqrt(len(g))
                    expected = (1 - 2 * int(projection.tables[j, a])) * g.sum() / norm if norm else 0.
                    self.assertAlmostEqual(receiving[j, a], expected, places=6)
                for i, j, a in np.ndindex(projection.bits.shape):
                    g = bit_gains[features[:, j] == a, i, j, a]
                    norm = np.linalg.norm(g) * np.sqrt(len(g))
                    self.assertAlmostEqual(outgoing[i, j, a], g.sum() / norm if norm else 0., places=6)


class ICLTests(unittest.TestCase):
    def test_expanded_residual_forward_and_scalar_backward(self):
        rng = np.random.default_rng(4)
        learner = ICLLearner(9, 3, 2, width=5, hidden_width=18)
        network = learner.network
        # Nonmonotonic tables test both signs and fractional endpoint probes.
        layers = (network.projections[0], *(p.revised(tables=rng.integers(2, size=p.tables.shape, dtype=np.uint8))
                                          for p in network.projections[1:]))
        network = ICLProgram(layers)
        x = rng.integers(2, size=(8, 9), dtype=np.uint8)
        y = np.arange(len(x)) % 3
        trace = network.forward(x)
        self.assertEqual(trace.stream_masses, (9, 27, 45))
        self.assertEqual(trace.projections[2].reader.mass, 5)
        self.assertLessEqual(trace.projections[2].counts.max(), 18)
        self.assertEqual(trace.projections[2].counts.shape, (len(x), 5))
        np.testing.assert_array_equal(trace.scores, network.forward(x, packed=True).scores)
        np.testing.assert_array_equal(trace.scores,
                                      ICLProgram.from_payload(network.payload()).forward(x, packed=True).scores)
        stream = trace.projections[0].counts
        for i in (2, 4):
            np.testing.assert_array_equal(trace.norms[(i - 2) // 2].counts, zoom_norm(stream).counts)
            stream = stream + trace.projections[i].counts
        np.testing.assert_array_equal(trace.norms[-1].counts, zoom_norm(stream).counts)

        def read_back(index, wish):
            state = trace.projections[index].reader
            tables = layers[index].tables
            mass = np.broadcast_to(state.mass, (len(x),))
            expected_difference = np.zeros(wish.shape, dtype=np.int8)
            for b, j in np.ndindex(wish.shape):
                s, m = int(state.counts[b, j]), int(mass[b])
                lo = max(0, min(15, (64 * s - m) // (4 * m)))
                hi = max(0, min(15, (64 * s + m) // (4 * m)))
                expected_difference[b, j] = int(tables[j, hi]) - int(tables[j, lo])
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

        credit, coverage = network.backward(trace, y)
        gs = norm_back(-1, *read_back(-1, credit[-1].published_wish))
        for j in (4, 2):
            np.testing.assert_allclose(credit[j].utility, gs, rtol=1e-6, atol=5e-7)
            branch, _ = read_back(j, gs @ layers[j].weights)
            np.testing.assert_allclose(credit[j - 1].utility, branch, rtol=1e-6, atol=5e-7)
            gs += norm_back((j - 2) // 2, *read_back(j - 1, branch @ layers[j - 1].weights))
        np.testing.assert_allclose(credit[0].utility, gs, rtol=1e-6, atol=4e-6)
        uniform = np.zeros_like(x)
        zeros = Projection(layers[0].bits * 0)
        uniform_network = ICLProgram((zeros, layers[-1]))
        uniform_trace = uniform_network.forward(uniform)
        uniform_credit, _ = uniform_network.backward(uniform_trace, y)
        np.testing.assert_array_equal(uniform_trace.norms[-1].mass, 2)
        np.testing.assert_allclose(uniform_credit[0].utility.sum(axis=1), 0, atol=1e-6)

    def test_publication_and_renewal_keep_slots_and_protect_inertia(self):
        seed = np.random.SeedSequence(20)
        published = Projection.initialize(np.random.default_rng(10), 4, 3)
        x = np.array([[2, 0, 2, 1], [1, 2, 1, 0]])
        trace = published.forward(x, 2)
        config = RefinementConfig(restart=0)
        learner = Refinement(published, config, seed)
        np.testing.assert_array_equal(learner.candidate.bits, published.bits)
        np.testing.assert_array_equal(learner.candidate.tables, published.tables)
        learner.candidate = learner.candidate.revised(bits=1 - published.bits, tables=1 - published.tables)
        frozen = learner.candidate
        learner.readiness[:] = [2, 0, -30, 0]
        learner.inertia.outgoing[:, [0, 2]] = .2
        learner.inertia.receiving[[0, 2]] = .2
        event = learner.step(trace, ProjectionCredit(np.zeros((2, 3), dtype=np.float32)))
        self.assertEqual((event.publications, event.reflected, event.restarts), (1, 1, 0))
        np.testing.assert_array_equal(learner.readiness, 0)
        np.testing.assert_array_equal(learner.published.bits[:, 0], frozen.bits[:, 0])
        np.testing.assert_array_equal(learner.published.bits[:, 1:], published.bits[:, 1:])
        np.testing.assert_array_equal(learner.published.tables[0], frozen.tables[0])
        np.testing.assert_array_equal(learner.published.tables[1:], published.tables[1:])
        np.testing.assert_array_equal(learner.candidate.bits[:, 0], frozen.bits[:, 0])
        np.testing.assert_array_equal(learner.inertia.outgoing[:, 2], 0)
        np.testing.assert_array_equal(learner.inertia.receiving[2], 0)
        np.testing.assert_array_equal(learner.inertia.outgoing[:, 0], np.float32(.2))
        np.testing.assert_array_equal(learner.inertia.receiving[0], np.float32(.2))
        restarting = Refinement(published, replace(config, restart=1), np.random.SeedSequence(20))
        event = restarting.step(trace, ProjectionCredit(np.ones((2, 3), dtype=np.float32)))
        self.assertEqual(event.restarts, 4)
        self.assertEqual(event.publications, 0)
        self.assertGreater(event.outgoing_flips, 0)
        self.assertIs(restarting.published, published)
        np.testing.assert_array_equal(restarting.inertia.outgoing, 0)

    def test_frozen_credit_and_seed_replay(self):
        rng = np.random.default_rng(42)
        config = RefinementConfig(functional_retirement=True)
        normal, reverse = [ICLLearner(7, 3, 1, width=5, hidden_width=8, config=config) for _ in range(2)]
        publications = retirements = 0
        for step in range(10):
            if step == 8:
                normal.layers[-1].readiness[0] = reverse.layers[-1].readiness[0] = 3
            x = rng.integers(2, size=(16, 7), dtype=np.uint8)
            y = rng.integers(3, size=len(x))
            frozen = reverse.network
            payload = frozen.payload()
            trace = frozen.forward(x)
            credit, _ = frozen.backward(trace, y)
            events, _, original, _ = normal.step(x, y)
            np.testing.assert_array_equal(original.scores, trace.scores)
            if step == 0:
                self.assertEqual(sum(e.publications for e in events), 0)
                self.assertGreater(sum(e.outgoing_flips for e in events), 0)
            publications += sum(e.publications for e in events)
            retirements += sum(e.retirements for e in events)
            for j in reversed(range(len(reverse.layers))):
                self.assertEqual(reverse.layers[j].step(trace.projections[j], credit[j]), events[j])
            reverse.network = ICLProgram(tuple(layer.published for layer in reverse.layers))
            self.assertEqual(frozen.payload(), payload)
            self.assertEqual(normal.network.payload(), reverse.network.payload())
            for a, b in zip(normal.layers, reverse.layers, strict=True):
                self.assertEqual(a.candidate.payload(), b.candidate.payload())
                np.testing.assert_array_equal(a.readiness, b.readiness)
                np.testing.assert_array_equal(a.retirement_readiness, b.retirement_readiness)
                np.testing.assert_array_equal(a.inactive, b.inactive)
                np.testing.assert_array_equal(a.age, b.age)
                self.assertEqual(a.retirement_rng.bit_generator.state, b.retirement_rng.bit_generator.state)
                np.testing.assert_array_equal(a.inertia.outgoing, b.inertia.outgoing)
                np.testing.assert_array_equal(a.inertia.receiving, b.inertia.receiving)
                self.assertEqual(a.reflection.bit_generator.state, b.reflection.bit_generator.state)
                self.assertEqual(a.renewal.bit_generator.state, b.renewal.bit_generator.state)
                self.assertEqual(a.fork.bit_generator.state, b.fork.bit_generator.state)
        self.assertGreater(publications, 0)
        self.assertGreater(retirements, 0)

    def test_functional_retirement_credit_and_conflict(self):
        rng = np.random.default_rng(80)
        for outputs in (3, 4):
            published = Projection.initialize(rng, 4, outputs)
            learner = Refinement(published, RefinementConfig(restart=0, functional_retirement=True),
                                 np.random.SeedSequence(80))
            null = learner.null
            np.testing.assert_array_equal(null.bits[..., 0], null.bits[..., 1])
            np.testing.assert_array_equal(null.bits[..., 0].sum(axis=0), outputs // 2)

            counts = rng.integers(0, 5, size=(8, 4))
            trace = published.forward(counts, 4)
            labels = np.arange(len(counts)) % outputs
            utility = rng.normal(size=trace.counts.shape).astype(np.float32)
            local = ProjectionCredit(utility)
            for targets in (None, labels, .7 * np.eye(outputs)[labels] + .3 / outputs):
                credit = local if targets is None else TerminalProjectionCredit(published, trace, targets)
                gains, _ = credit.proposals(published, trace, null, trace.features)
                eligible = np.array([True, False, True, False])
                dedicated = credit.retirement_gains(published, trace, null, eligible)
                np.testing.assert_allclose(dedicated[:, eligible], gains[:, eligible], atol=1e-7)
                if targets is None:
                    np.testing.assert_array_equal(dedicated[:, ~eligible], 0)
                for b, j in np.ndindex(trace.features.shape):
                    delta = null.bits[:, j, 0].astype(int) - published.bits[:, j, trace.features[b, j]]
                    expected = (utility[b] @ delta if targets is None else
                                scalar_ce(trace.counts[b], targets[b])
                                - scalar_ce(trace.counts[b] + delta, targets[b]))
                    self.assertAlmostEqual(float(gains[b, j]), expected, places=6)

            zero = ProjectionCredit(np.zeros_like(utility))
            learner.readiness[0] = 2
            learner.retirement_readiness[:2] = 2
            learner.inertia.outgoing[:, 1] = .3
            learner.inertia.receiving[1] = .3
            event = learner.step(trace, zero)
            self.assertEqual((event.publications, event.retirements, event.inactive_slots), (1, 1, 1))
            np.testing.assert_array_equal(learner.published.bits[:, 1], null.bits[:, 1])
            np.testing.assert_array_equal(learner.published.tables, published.tables)
            np.testing.assert_array_equal(learner.inertia.outgoing[:, 1], 0)
            np.testing.assert_array_equal(learner.inertia.receiving[1], 0)
            self.assertEqual(learner.readiness[1], 0)
            self.assertEqual(learner.retirement_readiness[1], 0)
            self.assertEqual(learner.age[1], 0)
            learner.retirement_readiness[1] = 2
            self.assertEqual(learner.step(learner.published.forward(counts, 4), zero).retirements, 0)
            learner.readiness[1] = 2
            event = learner.step(learner.published.forward(counts, 4), zero)
            self.assertEqual((event.refinements_after_retirement, event.inactive_slots), (1, 0))
            self.assertIs(learner.null, null)
            self.assertEqual(learner.published.bits.shape, published.bits.shape)

    def test_compact_retirement_matches_dense_transition_replay(self):
        config = RefinementConfig(functional_retirement=True)
        compact, dense = [ICLLearner(67, 5, 1, width=33, hidden_width=19, config=config) for _ in range(2)]
        rng = np.random.default_rng(84)
        retired = 0

        def dense_gains(credit, published, trace, null, eligible):
            return credit.proposals(published, trace, null, trace.features)[0]

        for _ in range(24):
            x = rng.integers(2, size=(64, 67), dtype=np.uint8)
            y = rng.integers(5, size=len(x))
            expected = compact.step(x, y)[0]
            with patch.object(ProjectionCredit, "retirement_gains", dense_gains):
                actual = dense.step(x, y)[0]
            retired += sum(event.retirements for event in actual)
            self.assertEqual(expected, actual)
            self.assertEqual(compact.network.payload(), dense.network.payload())
            for a, b in zip(compact.layers, dense.layers, strict=True):
                np.testing.assert_allclose(a.retirement_readiness, b.retirement_readiness, atol=1e-6)
                self.assertEqual(a.candidate.payload(), b.candidate.payload())
        self.assertGreater(retired, 0)

    def test_inactive_initialization_pairs_and_cold_start(self):
        config = RefinementConfig(inactive_initialization=True, functional_retirement=True)
        for inputs in (1, 8, 9):
            projection = Projection.initialize_inactive(np.random.default_rng(15), inputs, 5)
            bits = projection.bits
            np.testing.assert_array_equal(bits[..., 0], bits[..., 1])
            np.testing.assert_array_equal(bits[:, :2*(inputs // 2):2, 0].sum(axis=0), 2)
            np.testing.assert_array_equal(bits[:, 1::2, 0] + bits[:, :2*(inputs // 2):2, 0], 1)
            np.testing.assert_array_equal(projection.weights, 0)
            counts = np.random.default_rng(20).integers(0, 20, (7, inputs))
            np.testing.assert_array_equal(projection.forward(counts, 19).counts, inputs // 2)
            np.testing.assert_array_equal(projection.forward(counts, 19, packed=True).counts, inputs // 2)
        learner, replay = [ICLLearner(21, 4, 1, width=13, hidden_width=7, config=config) for _ in range(2)]
        ordinary = ICLLearner(21, 4, 1, width=13, hidden_width=7)
        self.assertEqual(learner.network.projections[0].payload(), ordinary.network.projections[0].payload())
        self.assertEqual(learner.network.payload(), replay.network.payload())
        for a, b in zip(learner.layers[1:], replay.layers[1:], strict=True):
            self.assertTrue(a.inactive.all())
            self.assertTrue(np.any(a.candidate.weights != 0))
            self.assertEqual(a.candidate.payload(), b.candidate.payload())

        x = np.random.default_rng(5).integers(2, size=(64, 21), dtype=np.uint8)
        y = np.arange(len(x)) % 4
        events, _, trace, _ = learner.step(x, y)
        np.testing.assert_array_equal(trace.scores, 6)
        self.assertEqual(trace.stream_masses, (21, 28))
        self.assertEqual(sum(event.nonzero_credit for event in events), 0)
        self.assertEqual(sum(event.retirements for event in events[1:]), 0)
        self.assertGreater(events[-1].outgoing_flips + events[-1].receiver_flips, 0)
        self.assertEqual(events, replay.step(x, y)[0])
        self.assertEqual(learner.network.payload(), replay.network.payload())

    def test_sparse_initialization_uses_embedding_distribution_for_all_projections(self):
        config = RefinementConfig(sparse_initialization=True, functional_retirement=True)
        sparse = ICLLearner(128, 10, 1, width=64, hidden_width=32, config=config)
        ordinary = ICLLearner(128, 10, 1, width=64, hidden_width=32)
        self.assertEqual(sparse.network.projections[0].payload(), ordinary.network.projections[0].payload())
        for layer in sparse.layers:
            bits = layer.published.bits
            self.assertTrue(.06 < np.mean(bits[..., 0] != bits[..., 1]) < .14)
            np.testing.assert_array_equal(bits, layer.candidate.bits)
            self.assertFalse(layer.inactive.any())
            if layer.published.tables is not None:
                np.testing.assert_array_equal(layer.published.tables[:, :8], 0)
                np.testing.assert_array_equal(layer.published.tables[:, 8:], 1)

    def test_inplace_receivers_publish_without_unary_transition(self):
        config = RefinementConfig(bit_threshold=1., inplace_receivers=True, restart=0)
        learner = ICLLearner(9, 3, width=6, config=config)
        head = learner.layers[-1]
        frozen = learner.network.head
        self.assertIsNone(head.candidate.tables)
        head.receiver_inertia[:] = 3
        x = np.zeros((8, 9), dtype=np.uint8)
        events, _, _, _ = learner.step(x, np.arange(8) % 3)
        self.assertEqual(events[-1].publications, 0)
        self.assertGreater(events[-1].receiver_flips, 0)
        np.testing.assert_array_equal(learner.network.head.bits, frozen.bits)
        self.assertFalse(np.array_equal(learner.network.head.tables, frozen.tables))
        self.assertIsNone(head.inertia.receiving)

    def test_direct_embedding_matches_frozen_credit_update(self):
        config = RefinementConfig(bit_threshold=1., inplace_embedding=True, inplace_receivers=True,
                                  functional_retirement=True)
        learner = ICLLearner(9, 3, width=6, config=config)
        frozen = learner.network
        x = np.random.default_rng(13).integers(2, size=(16, 9), dtype=np.uint8)
        y = np.arange(16) % 3
        trace = frozen.forward(x)
        credit, _ = frozen.backward(trace, y)
        embedding = learner.layers[0]
        embedding.inertia.outgoing[:, 0, :] = 3.
        evidence, _ = credit[0].development(frozen.projections[0], trace.projections[0].features, None, None)
        expected_flips = config.bit_decay_factor * embedding.inertia.outgoing + evidence >= config.bit_threshold
        events, _, _, _ = learner.step(x, y)
        self.assertGreater(events[0].outgoing_flips, 0)
        self.assertEqual((events[0].publications, events[0].retirements, events[0].restarts), (0, 0, 0))
        np.testing.assert_array_equal(learner.network.projections[0].bits, frozen.projections[0].bits ^ expected_flips)

    def test_row_replacement_and_candidate_evidence(self):
        rng = np.random.default_rng(55)
        parent = Projection.initialize(rng, 7, 3, embedding=True)
        candidate = Projection.initialize(rng, 7, 3, embedding=True)
        x = rng.integers(2, size=(12, 7), dtype=np.uint8)
        trace = parent.forward(x)
        counts = candidate.forward(x).counts
        utility = rng.normal(size=counts.shape).astype(np.float32)
        local = ProjectionCredit(utility)
        gain, _ = local.row_proposals(trace, candidate)
        np.testing.assert_allclose(gain, (counts - trace.counts) * utility)
        labels = np.arange(len(x)) % 3
        for y in (labels, .7 * np.eye(3)[labels] + .1):
            credit = TerminalProjectionCredit(parent, trace, y)
            gains, context = credit.row_proposals(trace, candidate)
            evidence, _ = credit.row_development(candidate, x, context)
            bit_gain = np.zeros((len(x), *candidate.bits.shape))
            for b, j in np.ndindex(counts.shape):
                scores = trace.counts[b].copy()
                scores[j] = counts[b, j]
                ce = scalar_ce(scores, y[b])
                self.assertAlmostEqual(gains[b, j], scalar_ce(trace.counts[b], y[b]) - ce, places=6)
                for i, a in enumerate(x[b]):
                    changed = scores.copy()
                    changed[j] += 1 - 2 * int(candidate.bits[j, i, a])
                    bit_gain[b, j, i, a] = ce - scalar_ce(changed, y[b])
            for j, i, a in np.ndindex(candidate.bits.shape):
                g = bit_gain[x[:, i] == a, j, i, a]
                denom = np.linalg.norm(g) * np.sqrt(len(g))
                self.assertAlmostEqual(evidence[j, i, a], g.sum() / denom if denom else 0, places=6)

    def test_row_retirement_and_publication_preserve_orientation(self):
        cfg = RefinementConfig(inplace_embedding=True, inplace_receivers=True, functional_retirement=True,
                               row_refinement=True, restart=0)
        learner = ICLLearner(9, 3, width=7, config=cfg)
        head = learner.layers[-1]
        old = head.published
        self.assertEqual(head.readiness.shape, (3,))
        np.testing.assert_array_equal(head.null.bits[..., 0].sum(axis=1), 3)
        x = np.zeros((9, 9), np.uint8)
        head.candidate = head.candidate.revised(bits=1 - head.candidate.bits)
        candidate = head.candidate
        head.readiness[0] = 4
        head.retirement_readiness[:2] = 4
        events, *_ = learner.step(x, np.arange(len(x)) % 3)
        self.assertEqual((events[-1].publications, events[-1].retirements), (1, 1))
        np.testing.assert_array_equal(head.published.bits[0], candidate.bits[0])
        np.testing.assert_array_equal(head.published.bits[1], head.null.bits[1])
        np.testing.assert_array_equal(head.published.bits[2], old.bits[2])

    def test_ordinary_embedding_initialization_keeps_identity_reader(self):
        cfg = RefinementConfig(inplace_embedding=True, ordinary_embedding=True)
        dense = ICLLearner(112, 10, width=64, config=cfg)
        sparse = ICLLearner(112, 10, width=64, config=RefinementConfig(inplace_embedding=True))
        embedding = dense.network.projections[0]
        self.assertIsNone(embedding.tables)
        self.assertTrue(.45 < np.mean(embedding.bits[..., 0] != embedding.bits[..., 1]) < .55)
        self.assertEqual(dense.network.head.payload(), sparse.network.head.payload())
        replay = ICLLearner(112, 10, width=64, config=cfg)
        self.assertEqual(dense.network.payload(), replay.network.payload())

    def test_training_defaults_use_direct_sparse_embedding_and_paired_refinement(self):
        learner = ICLLearner(112, 10, width=64)
        embedding, head = learner.layers
        bits = embedding.published.bits
        self.assertTrue(.07 < np.mean(bits[..., 0] != bits[..., 1]) < .13)
        self.assertIsNone(learner.network.projections[0].tables)
        self.assertFalse(hasattr(embedding, "candidate"))
        self.assertIsNotNone(head.candidate.tables)
        self.assertIsNotNone(head.null)
        self.assertEqual((head.config.bit_threshold, head.config.module_threshold), (1.0, 1.0))
        self.assertFalse(head.config.row_refinement)

    def test_inplace_output_updates_both_lut_families(self):
        cfg = RefinementConfig(inplace_embedding=True, inplace_output=True, functional_retirement=True)
        learner = ICLLearner(9, 3, 1, width=7, hidden_width=4, config=cfg)
        frozen = learner.network.head
        head = learner.layers[-1]
        self.assertFalse(hasattr(head, "candidate"))
        head.inertia.outgoing[:] = 3
        head.inertia.receiving[:] = 3
        events, *_ = learner.step(np.zeros((9, 9), np.uint8), np.arange(9) % 3)
        event = events[-1]
        self.assertEqual((event.publications, event.retirements), (0, 0))
        self.assertEqual(event.outgoing_flips, frozen.bits.size)
        self.assertEqual(event.receiver_flips, frozen.tables.size)
        np.testing.assert_array_equal(learner.network.head.bits, frozen.bits ^ 1)
        np.testing.assert_array_equal(learner.network.head.tables, frozen.tables ^ 1)

    def test_grouped_residual_publishes_the_hidden_path_together(self):
        cfg = RefinementConfig(inplace_embedding=True, functional_retirement=True, grouped_residuals=True,
                               restart=0)
        learner = ICLLearner(9, 3, 1, width=7, hidden_width=4, config=cfg)
        block = learner.layers[1]
        mixer, readout = learner.network.projections[1:3]
        block.candidate_mixer = block.candidate_mixer.revised(bits=1 - mixer.bits)
        block.candidate = block.candidate.revised(bits=1 - readout.bits, tables=1 - readout.tables)
        x = np.random.default_rng(29).integers(2, size=(9, 9), dtype=np.uint8)
        trace = learner.network.forward(x)
        first, second = trace.projections[1:3]
        expected = block.candidate.forward(block.candidate_mixer.forward(first.features).counts, 7)
        np.testing.assert_array_equal(block._candidate_read(block.candidate, second, first.features).outputs,
                                      expected.features)
        block.readiness[0] = 4
        block.retirement_readiness[:2] = 4
        block.stream_inertia[:] = 4
        events, *_ = learner.step(x, np.arange(len(x)) % 3)
        self.assertEqual((events[2].publications, events[2].retirements), (1, 1))
        self.assertEqual(events[1].receiver_flips, mixer.tables.size)
        new_mixer, new_readout = learner.network.projections[1:3]
        np.testing.assert_array_equal(new_mixer.bits[0], 1 - mixer.bits[0])
        np.testing.assert_array_equal(new_mixer.bits[1:], mixer.bits[1:])
        np.testing.assert_array_equal(new_readout.bits[:, 0], 1 - readout.bits[:, 0])
        np.testing.assert_array_equal(new_readout.tables[0], 1 - readout.tables[0])
        np.testing.assert_array_equal(new_readout.bits[:, 1], block.null.bits[:, 1])
        np.testing.assert_array_equal(block.mixer_inertia.outgoing[1], 0)
        np.testing.assert_array_equal(learner.network.forward(x).scores, learner.network.forward(x, packed=True).scores)

    def test_grouped_residuals_with_direct_output_receiver(self):
        cfg = RefinementConfig(inplace_embedding=True, functional_retirement=True, grouped_residuals=True,
                               inplace_output_receiver=True, restart=0)
        learner = ICLLearner(9, 3, 1, width=7, hidden_width=4, config=cfg)
        self.assertIsNotNone(learner.layers[1].candidate.tables)
        head = learner.layers[-1]
        self.assertIsNone(head.candidate.tables)
        self.assertIsNotNone(head.null)
        frozen = head.published
        head.candidate = head.candidate.revised(bits=1 - frozen.bits)
        head.readiness[0] = 4
        head.receiver_inertia[:] = 4
        events, *_ = learner.step(np.zeros((9, 9), np.uint8), np.arange(9) % 3)
        self.assertEqual(events[-1].publications, 1)
        self.assertEqual(events[-1].receiver_flips, frozen.tables.size)
        np.testing.assert_array_equal(learner.network.head.bits[:, 0], 1 - frozen.bits[:, 0])
        np.testing.assert_array_equal(learner.network.head.tables, frozen.tables ^ 1)

    def test_fully_inplace_icl_has_no_refinement_candidates(self):
        config = RefinementConfig(fully_inplace=True, bit_threshold=1.0)
        learner = ICLLearner(9, 3, blocks=3, width=7, hidden_width=4, config=config)
        self.assertTrue(all(not hasattr(layer, "candidate") for layer in learner.layers))
        for layer in learner.layers:
            layer.inertia.outgoing[:] = 4
        events, *_ = learner.step(np.zeros((8, 9), np.uint8), np.arange(8) % 3)
        for event, p in zip(events, learner.network.projections, strict=True):
            self.assertEqual(event.outgoing_flips, p.bits.size)
            self.assertEqual((event.publications, event.retirements), (0, 0))
