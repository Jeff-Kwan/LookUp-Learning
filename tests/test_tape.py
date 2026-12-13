"""Scalar interventions and packed equivalence for dense Boolean tape LCL."""

from dataclasses import replace
import unittest

import numpy as np

from lcl.adaptation import complement_moments
from lcl.binary_vote import binary_vote, vote_proportion_credit
from lcl.constructive import CompiledBank, initialize
from lcl.count_quant import cq_directional
from lcl.plasticity import Established, Plasticity, PlasticityConfig
from lcl.readers import Reader
from lcl.tape import TapePlasticity, TapeProgram
from lcl.tape_credit import TapeVoteCredit
from lcl.unary_count import UnaryCount, directional_input_wish


def read(tables, counts, mass):
    return np.array([int(t[0 if not mass else min(len(t) - 1, max(0, len(t) * int(s) // mass))])
                     for s, t in zip(counts, tables, strict=True)])


def scalar_votes(words, features):
    return np.array([(int(word) >> int(feature)) & 1
                     for word, feature in zip(words, features, strict=True)])


class TapeTests(unittest.TestCase):
    def test_binary_vote_ties_empty_and_complementary_vote_credit(self):
        for mass in range(9):
            counts = np.arange(mass + 1)
            wishes = np.linspace(-2, 3, len(counts), dtype=np.float32)
            np.testing.assert_array_equal(binary_vote(counts, mass), counts > mass - counts)
            expected = [(w * ((a + 1) / mass - a / mass) if mass else 0)
                        for a, w in zip(counts, wishes, strict=True)]
            np.testing.assert_allclose(vote_proportion_credit(wishes, mass), expected, atol=1e-7)

    def test_binary_vote_tape_training_and_packed_round_trip(self):
        config = PlasticityConfig(population=8, bit_threshold=.1, module_threshold=.15)
        learner = TapePlasticity(17, 3, 2, width=12, growth=6, config=config, binary_vote=True)
        baseline = TapePlasticity(17, 3, 2, width=12, growth=6, config=config)
        network = learner.network
        self.assertEqual(network.readers, [])
        for binary_layer, cq_layer in zip(learner.layers, baseline.layers, strict=True):
            np.testing.assert_array_equal(binary_layer.prospective.mixer, cq_layer.prospective.mixer)
            np.testing.assert_array_equal(binary_layer.prospective.head, cq_layer.prospective.head)
        rng = np.random.default_rng(37)
        x = rng.integers(2, size=(53, 17), dtype=np.uint8)
        y = x[:, :2].sum(axis=1).astype(int)
        initial = network.forward(x)
        np.testing.assert_array_equal(initial.exports[0].outputs, 0)
        for _ in range(8):
            events, _, _, _ = learner.step(x, y)
            self.assertTrue(all(event.changed_entries[1] == 0 for event in events))
        self.assertGreater(network.banks[-1].program.width, 0)
        self.assertTrue(all(m.receiver.activation is None for b in network.banks for m in b.program.modules))
        packed = TapeProgram.from_payload(network.payload())
        trace = network.forward(x)
        np.testing.assert_array_equal(trace.embedding.outputs, trace.embedding.counts > x.shape[1] // 2)
        np.testing.assert_array_equal(trace.head.outputs, trace.head.counts > trace.tape.shape[1] // 2)
        np.testing.assert_array_equal(packed.forward(x, packed=True).tape, trace.tape)
        np.testing.assert_array_equal(packed.forward(x, packed=True).scores, trace.scores)

    def test_directional_wishes_and_moments_against_all_local_bit_interventions(self):
        rng = np.random.default_rng(672)
        x = rng.integers(2, size=(21, 9), dtype=np.uint8)
        x[:, 0], x[:, 1] = 0, 1
        layer = UnaryCount(rng.integers(2, size=(5, x.shape[1], 2), dtype=np.uint8))
        tables = rng.integers(2, size=(5, 16), dtype=np.uint8)
        counts = layer.forward(x)
        wish = rng.normal(size=counts.shape).astype(np.float32)
        reader = Reader(tables)
        trace = reader.forward(counts, x.shape[1])
        gains = cq_directional(tables, counts.astype(np.uint8), trace.mass, trace.outputs, wish)
        actual = directional_input_wish(x, layer.weights.astype(np.float32),
                                        np.abs(layer.weights).astype(np.float32), *gains)
        evidence = layer.normalized_evidence(x, complement_moments(x, *gains, bits=layer.bits))
        expected_wish = np.empty_like(actual)
        raw = np.zeros((*layer.bits.shape, len(x)))
        for n, j in np.ndindex(x.shape):
            weights = layer.weights[:, j]
            forced_zero = read(tables, counts[n] - weights * x[n, j], trace.mass)
            forced_one = read(tables, counts[n] + weights * (1 - x[n, j]), trace.mass)
            expected_wish[n, j] = wish[n] @ (forced_one - forced_zero)
            addressed_bit = x[n, j]
            invert = 1 - 2 * layer.bits[:, j, addressed_bit].astype(int)
            after = read(tables, counts[n] + invert, trace.mass)
            raw[:, j, addressed_bit, n] = wish[n] * (after - trace.outputs[n])
        visits = np.stack([(x == a).sum(axis=0) for a in (0, 1)], axis=1)
        denominator = np.sqrt((raw**2).sum(axis=-1) * visits)
        expected = np.divide(raw.sum(axis=-1), denominator, out=np.zeros_like(denominator), where=denominator > 0)
        np.testing.assert_allclose(actual, expected_wish, atol=1e-6)
        np.testing.assert_allclose(evidence, expected, atol=1e-6)
        receiving_evidence = reader.evidence(trace, wish)
        for output, address in np.ndindex(tables.shape):
            flipped = tables.copy()
            flipped[output, address] ^= 1
            addressed = [n for n in range(len(x)) if min(15, 16 * int(counts[n, output]) // trace.mass) == address]
            values = np.array([wish[n, output] * (read(flipped, counts[n], trace.mass)[output]
                                                - read(tables, counts[n], trace.mass)[output])
                               for n in addressed], dtype=float)
            scale = np.linalg.norm(values) * np.sqrt(len(values))
            self.assertAlmostEqual(receiving_evidence[output, address], values.sum() / scale if scale else 0., places=6)

    def test_structural_scores_and_development_with_changing_mass(self):
        rng = np.random.default_rng(195)
        x = rng.integers(2, size=(19, 11), dtype=np.uint8)
        q = rng.normal(size=(len(x), 5)).astype(np.float32)
        tables = rng.integers(2, size=(5, 16), dtype=np.uint8)
        candidate = CompiledBank(initialize(11, 5, 7, 66))
        new = candidate.cq_trace(x)
        for width in (0, 1, 3, 17):
            with self.subTest(width=width):
                program = initialize(11, 5, max(1, width), 91)
                bank = CompiledBank(program if width else replace(program, modules=()))
                old = bank.cq_trace(x).outputs
                u = bank.readout(old)
                trace = Reader(tables).forward(u, width)
                local = TapeVoteCredit(bank, old, tables, trace, q)
                linked = np.array([i % 2 == 1 and i // 2 < width for i in range(7)])
                refs = np.arange(linked.sum())[::-1]
                gains, context = local.proposals(candidate, new, linked, refs)
                wish, moments = local.development(new, context)
                expected_raw = np.zeros((5, 7, 2, len(x)), dtype=np.float64)
                references = dict(zip(np.flatnonzero(linked), refs, strict=True))
                for n in range(len(x)):
                    self.assertTrue(np.array_equal(trace.outputs[n], read(tables, u[n], width)))
                    for i, words in enumerate(candidate.head_matrix.T):
                        feature = int(new.outputs[n, i])
                        v = scalar_votes(words, [feature] * 5)
                        base, mass = u[n], width + 1
                        if linked[i]:
                            index = references[i]
                            base = base - scalar_votes(bank.head_matrix[:, index], [old[n, index]] * 5)
                            mass -= 1
                        after = read(tables, base + v, mass)
                        self.assertAlmostEqual(gains[n, i], q[n] @ (after - trace.outputs[n]), delta=1e-6)
                        forced = [read(tables, base + scalar_votes(words, [h] * 5), mass) for h in (0, 1)]
                        self.assertAlmostEqual(wish[n, i], q[n] @ (forced[1] - forced[0]), delta=1e-6)
                        for c in range(5):
                            changed = base + v
                            changed[c] = base[c] + 1 - v[c]
                            export = read(tables, changed, mass)
                            # Stored moments are oriented toward increasing the outgoing vote.
                            expected_raw[c, i, feature, n] = q[n, c] * (export[c] - after[c]) * (1 - 2 * v[c])
                expected_sum = expected_raw.sum(axis=-1).reshape(-1, 2)
                expected_sq = (expected_raw**2).sum(axis=-1).reshape(-1, 2)
                np.testing.assert_allclose(np.ldexp(moments.signed.astype(float), moments.exponent),
                                           expected_sum, atol=1e-6)
                np.testing.assert_allclose(np.ldexp(moments.squared.astype(float), 2 * moments.exponent),
                                           expected_sq, atol=2e-6, rtol=2e-6)
                if width:
                    sample = np.arange(width)[::-1]
                    gains = local.retirement_gains(sample)
                    for n, i in np.ndindex(len(x), width):
                        slot = sample[i]
                        votes = scalar_votes(bank.head_matrix[:, slot], [old[n, slot]] * 5)
                        after = read(tables, u[n] - votes, width - 1)
                        self.assertAlmostEqual(gains[n, i], q[n] @ (after - trace.outputs[n]), delta=1e-6)
                else:
                    plus, minus = cq_directional(tables, u, 0, trace.outputs, q)
                    np.testing.assert_array_equal(plus, 0)
                    np.testing.assert_array_equal(minus, 0)
                add = scalar_votes(candidate.head_matrix[:, 0], [new.outputs[0, 0]] * 5)
                joint = np.zeros_like(u)
                joint[0] = add
                expected = np.mean([q[n] @ (read(tables, u[n] + joint[n], width + 1) - trace.outputs[n])
                                    for n in range(len(x))])
                self.assertAlmostEqual(local.joint_gain(joint, 1), expected, delta=1e-6)

    def test_forward_packed_and_backward_prefix_against_scalar_chain(self):
        rng = np.random.default_rng(90)
        learner = TapePlasticity(13, 3, 4, width=11, growth=5)
        network = learner.network
        for i, width in enumerate((3, 0, 5, 7)):
            layer = learner.layers[i]
            bank = initialize(layer.interface.n_inputs, layer.interface.classes, max(1, width), i + 12)
            network.banks[i] = CompiledBank(bank if width else replace(bank, modules=()))
            network.readers[i].tables[:] = rng.integers(2, size=network.readers[i].tables.shape)
        x = rng.integers(2, size=(17, 13), dtype=np.uint8)
        y = rng.integers(3, size=len(x))
        trace = network.forward(x)
        exported = TapeProgram.from_payload(network.payload()).forward(x, packed=True)
        self.assertEqual(network.prefixes, (11, 16, 21, 26))
        np.testing.assert_array_equal(exported.tape, trace.tape)
        np.testing.assert_array_equal(exported.scores, trace.scores)
        credit, embedding_wish, _ = learner.backward(trace, y)
        input_wish = network.embedding_input_wish(trace, embedding_wish)

        def force(fn, inputs, downstream):
            initial = inputs.copy()
            result = np.empty(len(inputs))
            for j in range(len(inputs)):
                initial[j] = 0
                zero = fn(initial)
                initial[j] = 1
                one = fn(initial)
                result[j] = (one.astype(int) - zero) @ downstream
                initial[j] = inputs[j]
            return result

        def first_stage(bank, bits):
            counts = bank.mixer[:, np.arange(len(bits)), bits].sum(axis=1)
            return read(bank.receiving, counts, len(bits))

        for n, target in enumerate(y):
            tape = trace.tape[n].copy()
            initial = read(network.readers[0].tables, network.embedding.forward(x[n:n + 1])[0], x.shape[1])
            np.testing.assert_array_equal(tape[:11], initial)
            head = network.banks[-1]
            hidden = first_stage(head, tape).astype(np.uint8)
            scores = head.readout(hidden[None, :])[0]
            np.testing.assert_array_equal(scores, trace.scores[n])

            def utility(features):
                votes = head.readout(features[None, :])[0] + 1
                return np.log(votes[target] / votes.sum())

            feature_wish = []
            for j in range(len(hidden)):
                before = hidden.copy()
                before[j] = 0
                zero = utility(before)
                before[j] = 1
                feature_wish.append(utility(before) - zero)
            q = force(lambda bits: first_stage(head, bits), tape, np.array(feature_wish))
            for i in range(2, -1, -1):
                bank, reader = network.banks[i], network.readers[i + 1]
                prefix, next_prefix = network.prefixes[i:i + 2]
                incoming = tape[:prefix]
                active = first_stage(bank, incoming).astype(np.uint8)

                def export(features):
                    return read(reader.tables, bank.readout(features[None, :])[0], bank.program.width)

                np.testing.assert_array_equal(tape[prefix:next_prefix], export(active))
                np.testing.assert_allclose(credit[i].wish[n], q[prefix:], atol=2e-7)
                branch = force(lambda bits: first_stage(bank, bits), incoming, force(export, active, q[prefix:]))
                q = q[:prefix] + branch
            np.testing.assert_allclose(embedding_wish[n], q, atol=2e-7)
            direct = force(lambda bits: read(network.readers[0].tables,
                                            network.embedding.forward(bits[None, :])[0], len(bits)), x[n], q)
            np.testing.assert_allclose(input_wish[n], direct, atol=2e-7)

    def test_exports_only_classifier_keeps_embedding_out_of_scores_and_direct_credit(self):
        with self.assertRaises(ValueError):
            TapePlasticity(13, 3, 1, head_reads_embedding=False)
        learner = TapePlasticity(13, 3, 4, width=11, growth=5, head_reads_embedding=False)
        network = learner.network
        head = learner.layers[-1]
        program = initialize(15, 3, 5, 18)
        head.active = [Established(m, 0, 0., i) for i, m in enumerate(program.modules)]
        head.next_identity = len(head.active)
        network.banks[-1] = CompiledBank(head.program())
        x = np.random.default_rng(90).integers(2, size=(21, 13), dtype=np.uint8)
        y = np.arange(len(x)) % 3
        trace = network.forward(x)
        np.testing.assert_array_equal(trace.head.inputs, trace.tape[:, 11:])
        altered = trace.tape.copy()
        altered[:, :11] ^= 1
        np.testing.assert_array_equal(network.classify(altered)[1], trace.scores)
        _, embedding_wish, _ = learner.backward(trace, y)
        np.testing.assert_array_equal(embedding_wish, 0)
        learner.step(x, y)
        packed = TapeProgram.from_payload(network.payload())
        self.assertEqual(packed.head_start, 11)
        np.testing.assert_array_equal(packed.forward(x, packed=True).scores, network.forward(x).scores)

    def test_prospective_telemetry_matches_the_parameter_families(self):
        cfg = PlasticityConfig(population=4, restart=0., reflected_replacement=False,
                               module_threshold=2., bit_threshold=.1)
        layer = Plasticity(9, 3, cfg, directional=True)
        rng = np.random.default_rng(2)
        inputs = rng.integers(2, size=(33, 9), dtype=np.uint8)
        labels = inputs[:, :2].sum(axis=1, dtype=np.intp)
        before = layer.prospective
        event = layer.step(inputs, np.zeros((len(inputs), 3), dtype=np.int64), labels)
        after = layer.prospective
        families = ("mixer", "receiving", "head")
        flips = tuple(np.count_nonzero(getattr(before, name) ^ getattr(after, name)) for name in families)
        self.assertNotEqual(flips[1], flips[2])
        self.assertEqual(event.changed_entries, flips)
        self.assertEqual(tuple(total for _, total in event.evidence_counts),
                         tuple(getattr(before, name).size for name in families))

    def test_update_trains_fixed_bits_and_uses_existing_bank_transitions(self):
        rng = np.random.default_rng(99)
        config = PlasticityConfig(population=8, module_threshold=.25, bit_threshold=.1)
        learner = TapePlasticity(17, 3, 2, width=12, growth=6, config=config)
        x = rng.integers(2, size=(73, 17), dtype=np.uint8)
        y = x[:, :2].sum(axis=1).astype(int)
        # Give the head a boundary it can train through, while the first bank starts empty.
        head = learner.layers[-1]
        bank = initialize(18, 3, 4, 51)
        head.active = [Established(m, 0, 0., i) for i, m in enumerate(bank.modules)]
        head.next_identity = len(head.active)
        learner.network.banks[-1] = CompiledBank(head.program())
        total_flips = np.zeros(3, dtype=int)
        commits = 0
        for _ in range(12):
            events, fixed, coverage, _ = learner.step(x, y)
            commits += sum(len(e.added) for e in events)
            total_flips += [fixed["embedding_mixer_flips"], fixed["reader_flips"],
                            sum(sum(e.changed_entries) for e in events)]
            self.assertEqual(len(coverage), 2)
        self.assertGreater(commits, 0)
        self.assertTrue(np.all(total_flips > 0), total_flips)
        payload = learner.network.payload()
        np.testing.assert_array_equal(TapeProgram.from_payload(payload).forward(x, packed=True).scores,
                                      learner.network.forward(x).scores)


if __name__ == "__main__":
    unittest.main()
