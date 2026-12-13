"""Scalar and architectural checks for single-count deep LCL."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict, replace
from fractions import Fraction
import unittest

import numpy as np

from lcl.adaptation import complement_moments, receiving_statistics
from lcl.constructive import CompiledBank, initialize
from lcl.count_loss import candidate_feature_gains, objective_gains, single_vote_gains
from lcl.bank_credit import LocalVoteCredit
from lcl.plasticity import Plasticity, PlasticityConfig
from lcl.readers import Reader
from lcl.unified import UnifiedPlasticity, UnifiedProgram


def scalar_cq_difference(count, table, mass):
    radius = Fraction(mass, 100)
    probes = (min(mass, count + radius), max(0, count - radius))
    hi, lo = (min(len(table) - 1, int(probe * len(table) // mass)) for probe in probes)
    return int(table[hi]) - int(table[lo])


class UnifiedTests(unittest.TestCase):
    def test_array_bank_edits_preserve_snapshots_and_refresh_caches(self):
        original = initialize(13, 3, 3, 11)
        bank = CompiledBank(original)
        rng = np.random.default_rng(34)
        x = rng.integers(2, size=(29, 13), dtype=np.uint8)
        before = bank.scores(x)
        expected_packed = bank.cq_trace(x, integer_only=True)
        np.testing.assert_array_equal(bank.readout(expected_packed.outputs, integer_only=True), before)

        # A receiver-only update can reuse the other parameter arrays and caches.
        revised = bank.with_updates({"receiving": bank.receiving ^ 1}, {})
        self.assertIs(revised.cq_weights, bank.cq_weights)
        self.assertIs(revised.cq_packed_readout, bank.cq_packed_readout)
        np.testing.assert_array_equal(revised.cq_trace(x).outputs, bank.cq_trace(x).outputs ^ 1)
        np.testing.assert_array_equal(bank.scores(x), before)
        self.assertEqual(bank.program, original)

        incoming = initialize(13, 3, 1, 39).modules[0]
        expected_modules = (revised.program.modules[0], incoming, revised.program.modules[2])
        replaced = revised.with_updates({}, {1: incoming})
        self.assertEqual(replaced.program.modules, expected_modules)
        published = bank.republish((original.modules[2], incoming))
        for snapshot in (replaced, published, published.republish(())):
            exported = CompiledBank(snapshot.program)
            packed = snapshot.cq_trace(x, integer_only=True)
            np.testing.assert_array_equal(snapshot.readout(packed.outputs, integer_only=True), exported.scores(x))
            np.testing.assert_array_equal(snapshot.scores(x), exported.scores(x))
        self.assertEqual(published.program, replace(original, modules=(original.modules[2], incoming)))

    def test_terminal_feature_gain_and_fp32_vote_gains_match_full_calculation(self):
        rng = np.random.default_rng(68)
        features = rng.integers(2, size=(17, 8), dtype=np.uint8)
        coefficients = rng.integers(-1, 2, size=(8, 4), dtype=np.int8)
        scores = rng.integers(1, 50, size=(17, 8, 4), dtype=np.int64)
        labels = rng.integers(4, size=17)
        off = scores - features[..., None] * coefficients
        for targets in (labels, np.eye(4)[labels] * .8 + .05):
            np.testing.assert_array_equal(candidate_feature_gains(scores, features, coefficients, targets),
                                          objective_gains(off, off + coefficients, targets))
            expected = single_vote_gains(scores, targets)
            rounded = single_vote_gains(scores, targets, dtype=np.float32)
            for actual, reference in zip(rounded, expected, strict=True):
                np.testing.assert_array_equal(actual, reference.astype(np.float32))

    def test_zero_receiving_utility_preserves_visits(self):
        addresses = np.array([[0, 1], [0, 2], [2, 1]], dtype=np.intp)
        moments, visits = receiving_statistics(addresses, np.zeros(addresses.shape), 3)
        np.testing.assert_array_equal(visits, [[2, 0, 1], [0, 2, 1]])
        np.testing.assert_array_equal(moments.signed, np.zeros((2, 3)))
        np.testing.assert_array_equal(moments.squared, np.zeros((2, 3)))

    def test_parallel_updates_match_sequential_events_and_state(self):
        config = PlasticityConfig(population=7, module_threshold=.45, retirement_budget_bits=3000,
                                  budget_admission_offset=True)
        reference = UnifiedPlasticity(17, 3, 4, width=11, config=config)
        rng = np.random.default_rng(17)
        batches = [rng.integers(2, size=(23, 17), dtype=np.uint8) for _ in range(20)]
        for x in batches[:8]:
            reference.step(x, x[:, 0].astype(int) + x[:, 1])
        parallel = deepcopy(reference)
        with ThreadPoolExecutor(2) as executor:
            for x in batches[8:]:
                labels = x[:, 0].astype(int) + x[:, 1]
                sequential_result = reference.step(x, labels)
                parallel_result = parallel.step(x, labels, executor=executor)
                self.assertIn("parallel_updates", parallel_result[2])
                np.testing.assert_equal([asdict(event) for event in parallel_result[0]],
                                        [asdict(event) for event in sequential_result[0]])
                self.assertEqual(parallel_result[1], sequential_result[1])
                self.assertEqual(parallel.network.payload(), reference.network.payload())
                np.testing.assert_array_equal(parallel.embedding_readiness, reference.embedding_readiness)
                np.testing.assert_equal(parallel.reader_readiness, reference.reader_readiness)
        self.assertGreater(reference.network.banks[-1].width, 0)
        for parallel_bank, sequential_bank in zip(parallel.layers, reference.layers, strict=True):
            self.assertEqual(parallel_bank.prospective.program, sequential_bank.prospective.program)
            np.testing.assert_equal(parallel_bank.bit_readiness, sequential_bank.bit_readiness)
            np.testing.assert_array_equal(parallel_bank.references, sequential_bank.references)

    def test_readers_and_endpoint_derivative(self):
        rng = np.random.default_rng(31)
        tables = rng.integers(2, size=(4, 16), dtype=np.uint8)
        reader = Reader(tables)
        mass = 23
        counts = np.repeat(np.arange(mass + 1)[:, None], 4, axis=1)
        trace = reader.forward(counts, mass)
        wish = rng.normal(size=counts.shape).astype(np.float32)
        gs, gm, differences = reader.backward(trace, wish)
        expected = np.zeros_like(gs)
        for n, c in np.ndindex(counts.shape):
            u = 16 * int(counts[n, c]) // mass
            table = tables[c].tolist()
            self.assertEqual(trace.outputs[n, c], table[min(u, 15)])
            diff = scalar_cq_difference(int(counts[n, c]), table, mass)
            self.assertEqual(differences[n, c], diff)
            expected[n, c] = wish[n, c] * diff * 50 / mass
        np.testing.assert_allclose(gs, expected, atol=1e-7)
        np.testing.assert_allclose(gm, -(expected * counts / mass).sum(axis=1), atol=1e-7)
        np.testing.assert_array_equal(trace.indices[-1], 16)
        np.testing.assert_array_equal(differences[-1], 0)

    def test_surrogate_window_scales_with_mass(self):
        reader = Reader(np.array([[0] * 8 + [1] * 8], dtype=np.uint8))
        for mass, active in ((200, range(98, 102)), (784, range(385, 400))):
            counts = np.arange(mass + 1)[:, None]
            utility, _, _ = reader.backward(reader.forward(counts, mass), np.ones_like(counts))
            np.testing.assert_array_equal(np.flatnonzero(utility), list(active))
            np.testing.assert_allclose(utility[list(active)], 50 / mass)

    def test_moments_match_scalar_including_rare_zero_address(self):
        x = np.array([[1, 0], [0, 0], [1, 1], [1, 0]], dtype=np.uint8)
        g = np.array([[1, 2], [1e-6, 0], [-3, 5], [1, -1]], dtype=np.float32)
        m = complement_moments(x, g)
        for c, source, bit in np.ndindex(2, 2, 2):
            observations = g[x[:, source] == bit, c].astype(float)
            i = 2 * c + source
            exponent = int(m.exponent[i, bit])
            self.assertAlmostEqual(float(m.signed[i, bit]) * 2.**exponent, sum(observations), delta=1e-6)
            expected = sum(observations**2)
            actual = float(m.squared[i, bit]) * 2.**(2 * exponent)
            np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-18)

    def test_depth_one_has_trainable_embedding_and_no_residual_bank(self):
        learner = UnifiedPlasticity(10, 3, 1, width=8)
        rng = np.random.default_rng(27)
        x = rng.integers(2, size=(17, 10), dtype=np.uint8)
        self.assertEqual(learner.network.embedding.bits.shape, (8, 10, 2))
        self.assertEqual(learner.network.masses, (10,))
        self.assertEqual(len(learner.layers), 1)
        self.assertEqual(learner.layers[0].program().n_inputs, 8)
        from lcl.plasticity import Established

        layer = learner.layers[0]
        # Place both the stream reader and the head receiver on their midpoint boundaries.
        bits = learner.network.embedding.bits
        bits[:] = 0
        bits[:, :6] = 1
        bits[:, 0, 1] = 0
        learner.network.refresh_embedding()
        module = initialize(8, 3, 1, 1).modules[0]
        module = replace(module, receiver=replace(module.receiver, mixer=2 | (3 << 2) | (3 << 4) | (3 << 6)),
                         outputs=(2, 0, 0))
        layer.active = [Established(module, 0, 0., 0)]
        layer.next_identity = 1
        learner.network.banks[0] = CompiledBank(layer.program())
        x[:, 0] = 1
        before = bits.copy()
        learner.step(x, np.zeros(len(x), dtype=int))
        self.assertTrue(np.any(learner.network.embedding.bits != before))
        network = UnifiedProgram.from_payload(learner.network.payload())
        trace = network.forward(x)
        self.assertEqual(trace.receivers, ())
        np.testing.assert_array_equal(trace.scores, network.banks[0].scores(trace.head_inputs))
        np.testing.assert_array_equal(network.forward(x, packed=True).scores, trace.scores)

    def test_only_embedding_uses_sparse_initialization(self):
        learner = UnifiedPlasticity(31, 3, 2, width=16)
        for layer in learner.layers:
            mixer = layer.prospective.mixer
            self.assertGreater(np.mean(mixer[..., 0] != mixer[..., 1]), .35)
        bits = learner.network.embedding.bits
        self.assertLess(np.mean(bits[..., 0] != bits[..., 1]), .2)

    def test_residual_stream_against_scalar_votes_and_mass(self):
        rng = np.random.default_rng(13)
        network = UnifiedPlasticity(19, 3, 4, width=7).network
        for i, width in enumerate((3, 0, 5, 9)):
            bank = initialize(7, 7 if i < 3 else 3, max(1, width), i)
            if not width:
                bank = replace(bank, modules=())
            network.banks[i] = CompiledBank(bank)
        network.refresh_masses()
        x = rng.integers(2, size=(25, 19), dtype=np.uint8)
        trace = network.forward(x)
        np.testing.assert_array_equal(network.forward(x, packed=True).scores, trace.scores)
        self.assertEqual(network.masses, (19, 22, 22, 27))
        for i, example in enumerate(x):
            stream = [sum(int(row[j, bit]) for j, bit in enumerate(example)) for row in network.embedding.bits]
            for l, reader in enumerate(trace.readers):
                np.testing.assert_array_equal(reader.counts[i], stream)
                bank = network.banks[l]
                read = [int(t[min(15, 16 * count // reader.mass)])
                        for t, count in zip(network.readers[l].tables, stream, strict=True)]
                hidden = []
                for mix, table in zip(bank.mixer, bank.receiving, strict=True):
                    count = sum(int(mix[j, bit]) for j, bit in enumerate(read))
                    hidden.append(int(table[min(15, 16 * count // len(read))]))
                output = [sum((int(word) >> h) & 1 for word, h in zip(words, hidden, strict=True))
                          for words in bank.head_matrix]
                if l < 3:
                    stream = [a + b for a, b in zip(stream, output, strict=True)]
                else:
                    np.testing.assert_array_equal(output, trace.scores[i])

    def test_full_backward_count_and_mass_against_scalar_chain(self):
        from math import log

        learner = UnifiedPlasticity(17, 3, 4, width=9)
        network = learner.network
        for i in range(4):
            network.banks[i] = CompiledBank(initialize(9, 9 if i < 3 else 3, 5, i + 3))
        network.refresh_masses()
        rng = np.random.default_rng(2)
        x = rng.integers(2, size=(18, 17), dtype=np.uint8)
        y = rng.integers(3, size=18)
        trace = network.forward(x)
        local, _, embedding, _ = learner.backward(trace, y)

        def scalar_cq(q, count, table, mass):
            return q * scalar_cq_difference(count, table, mass) * 50 / mass

        def mixer(bank, receiver, wishes, example):
            slopes = [scalar_cq(q, int(u), t, bank.program.n_inputs) for q, u, t in
                      zip(wishes, receiver.counts[example], bank.receiving, strict=True)]
            return [sum(g * (int(row[i, 1]) - int(row[i, 0])) for g, row in
                        zip(slopes, bank.mixer, strict=True)) for i in range(bank.program.n_inputs)]

        for n, target in enumerate(y):
            head = network.banks[-1]
            current = trace.head_receiver.outputs[n].copy()
            wishes = []
            for i in range(len(current)):
                losses = []
                for bit in (0, 1):
                    current[i] = bit
                    scores = head.readout(current[None, :])[0]
                    losses.append(log((sum(scores) + 3) / (scores[target] + 1)))
                wishes.append(losses[0] - losses[1])
                current[i] = trace.head_receiver.outputs[n, i]
            q = mixer(head, trace.head_receiver, wishes, n)
            direct, mass_credit = np.zeros(9), 0.
            for i in reversed(range(len(network.banks))):
                read = trace.readers[i]
                branch = [scalar_cq(wish, int(u), table, read.mass) for wish, u, table in
                          zip(q, read.counts[n], network.readers[i].tables, strict=True)]
                direct += branch
                mass_credit -= sum(g * int(c) for g, c in zip(branch, read.counts[n], strict=True)) / read.mass
                if not i:
                    np.testing.assert_allclose(embedding[n], direct, atol=1e-7)
                    break
                np.testing.assert_allclose(local[i - 1].utility[n], direct, atol=1e-7)
                np.testing.assert_allclose(local[i - 1].mass_utility[n], mass_credit, atol=1e-7)
                bank = network.banks[i - 1]
                wishes = [sum(g * (int(w >> 1) - int(w & 1)) for g, w in zip(direct, words, strict=True))
                          for words in bank.head_matrix.T]
                q = mixer(bank, trace.receivers[i - 1], wishes, n)

    def test_mass_credit_commits_and_retires_without_count_credit(self):
        cfg = PlasticityConfig(population=1, restart=0, reflected_replacement=False,
                               module_threshold=.9)
        layer = Plasticity(4, 3, cfg)
        x = np.ones((3, 4), dtype=np.uint8)
        g = np.zeros((3, 3), dtype=np.float32)
        bank = CompiledBank(layer.program())
        event = layer.step(x, g, local_credit=LocalVoteCredit(bank, np.empty((3, 0), dtype=np.uint8),
                           g, np.empty((3, 0)), np.ones(3)))
        self.assertEqual(len(event.added), 1)
        bank = CompiledBank(layer.program())
        trace = bank.cq_trace(x)
        event = layer.step(x, bank.readout(trace.outputs), local_credit=LocalVoteCredit(
            bank, trace.outputs, g, np.zeros((3, 1)), -np.ones(3)))
        self.assertEqual(len(event.removed), 1)
        self.assertEqual(len(event.refinements), 0)


if __name__ == "__main__":
    unittest.main()
