import json
import unittest

import numpy as np

from lcl.adaptation import linear_output_moments
from lcl.constructive import CompiledBank, Module, ShallowProgram
from lcl.constructive_scale import linear_module_credit, linear_reference_gains, module_votes
from lcl.dense import DenseReceiver
from lcl.kernels import unary_counts
from lcl.plasticity import PlasticityConfig
from lcl.residual import (
    ResidualPlasticity, ResidualProgram, UnaryProjection, backward, binary_vote, binary_vote_backward,
    vote_norm, vote_norm_backward,
)
from lcl.unary_head import count_feature_wish


class ResidualTests(unittest.TestCase):
    def test_projection_sparse_init_and_restored_parameters(self):
        learner = ResidualPlasticity(128, 10, 1, PlasticityConfig(population=3))
        bits = learner.network.head_bits
        words = bits[..., 0] + 2 * bits[..., 1]
        self.assertFalse(np.any(words == 3))
        self.assertGreater(np.mean(words == 0), .85)
        self.assertLess(np.mean(words == 0), .95)
        self.assertTrue(np.any(words == 1))
        self.assertTrue(np.any(words == 2))
        saved = json.loads(json.dumps(learner.payload()))
        resumed = ResidualPlasticity(128, 10, 1, PlasticityConfig(population=3), saved=saved)
        np.testing.assert_array_equal(resumed.network.head_bits, bits)

    def test_trainable_sparse_input_mixer_flips_votes_and_resumes(self):
        cfg = PlasticityConfig(population=8, receiving_entries=16)
        options = dict(input_mixer_seed=42, sparse_input_mixer=True, train_input_mixer=True)
        learner = ResidualPlasticity(16, 2, 2, cfg, **options)
        x = np.random.default_rng(1).integers(2, size=(40, 16), dtype=np.uint8)
        np.testing.assert_array_equal(learner.network.forward(x).blocks[0].stream.sum(axis=-1),
                                      np.broadcast_to(learner.network.input_mixer_mass, x.shape))
        for _ in range(12):
            learner.step(x, x[:, 0])
        self.assertGreater(learner.input_flips, 0)
        saved = json.loads(json.dumps(learner.payload()))
        resumed = ResidualPlasticity(16, 2, 2, cfg, saved=saved, **options)
        exported = ResidualProgram.from_payload(learner.program().to_payload()).compile()
        np.testing.assert_array_equal(exported.scores(x), learner.network.scores(x))
        learner.step(x, x[:, 0])
        resumed.step(x, x[:, 0])
        self.assertEqual(learner.payload(), resumed.payload())

    def test_sparse_input_mixer_off_edges_cast_no_vote(self):
        program = ResidualProgram((), ShallowProgram(32, 2), input_mixer_seed=42, sparse_input_mixer=True)
        network = program.compile()
        bits = np.random.default_rng(1).integers(2, size=(12, 32), dtype=np.uint8)
        mixer = network.input_mixer
        np.testing.assert_array_equal(mixer.sum(axis=-1).max(), 1)
        self.assertLess(mixer.sum(), 32 ** 2)
        ones = np.stack([np.where(row, mixer[..., 1], mixer[..., 0]).sum(axis=1) for row in bits])
        expected = np.stack((ones, mixer.sum(axis=(1, 2)) - ones), axis=-1)
        np.testing.assert_array_equal(network.forward(bits).final_stream, expected)
        restored = ResidualProgram.from_payload(program.to_payload()).compile()
        np.testing.assert_array_equal(restored.forward(bits).final_stream, expected)

    def test_seeded_input_mixer_casts_one_vote_per_input(self):
        cfg = PlasticityConfig(population=8, receiving_entries=16)
        learner = ResidualPlasticity(8, 2, 2, cfg, input_mixer_seed=42)
        inputs = np.random.default_rng(1).integers(2, size=(12, 8), dtype=np.uint8)
        stream = learner.network.forward(inputs).final_stream
        mixer = learner.network.input_mixer
        expected = np.array([[sum(mixer[j, i, bit] for i, bit in enumerate(row))
                              for j in range(8)] for row in inputs])
        np.testing.assert_array_equal(stream[..., 0], expected)
        np.testing.assert_array_equal(stream[..., 1], 8 - expected)
        restored = ResidualProgram.from_payload(learner.program().to_payload()).compile()
        np.testing.assert_array_equal(restored.forward(inputs).final_stream, stream)
        resumed = ResidualPlasticity(8, 2, 2, cfg, input_mixer_seed=42, saved=learner.payload())
        np.testing.assert_array_equal(resumed.network.forward(inputs).final_stream, stream)

    def test_strong_input_round_trip_and_zero_residual_credit(self):
        cfg = PlasticityConfig(population=8, receiving_entries=16)
        learner = ResidualPlasticity(6, 2, 2, cfg, mass_cap=255, input_vote_mass=64, binary_vote_credit="narrow")
        inputs = np.random.default_rng(1).integers(2, size=(40, 6), dtype=np.uint8)
        labels = inputs[:, 0]
        for _ in range(12):
            learner.step(inputs, labels)
        self.assertGreater(learner.projection_flips, 0)
        self.assertEqual(learner.blocks[0].program().width, 0)
        program = ResidualProgram.from_payload(learner.program().to_payload())
        legacy = learner.payload()
        del legacy["binary_vote_credit"]
        with self.assertRaisesRegex(ValueError, "Binary Vote credit changed"):
            ResidualPlasticity(6, 2, 2, cfg, mass_cap=255, input_vote_mass=64, saved=legacy)
        restored = ResidualPlasticity(6, 2, 2, cfg, mass_cap=255, input_vote_mass=64,
                                      binary_vote_credit="narrow", saved=legacy)
        network = program.compile()
        trace = network.forward(inputs)
        expected = 64 * np.stack((inputs, 1 - inputs), axis=-1)
        self.assertEqual(trace.final_stream.dtype, np.int64)
        np.testing.assert_array_equal(trace.final_stream, expected)
        np.testing.assert_array_equal(trace.head_inputs, inputs)
        np.testing.assert_array_equal(restored.network.scores(inputs), trace.scores)
        blocks, _ = backward(network, trace, labels, vote_backward=restored.vote_backward)
        self.assertTrue(all(not block.utility.any() for block in blocks))

    def test_integer_vote_mass_and_majority_endpoints(self):
        stream = np.array([[0, 0], [10, 11], [32, 32], [33, 32], [32, 33], [0, 100], [100, 0]])
        expected = [[0, 0], [10, 11], [31, 32], [32, 31], [31, 32], [0, 63], [63, 0]]
        np.testing.assert_array_equal(vote_norm(stream), expected)
        np.testing.assert_array_equal(binary_vote(stream), binary_vote(vote_norm(stream)))
        large = np.array([[10**18, 10**18], [10**18 + 1, 10**18]], dtype=np.int64)
        np.testing.assert_array_equal(vote_norm(large), [[31, 32], [32, 31]])
        margins = np.arange(-5, 6)
        stream = np.stack((margins + 5, np.full(11, 5)), axis=-1)
        np.testing.assert_array_equal(binary_vote(stream), margins > 0)

    def test_smoothed_vote_credit_matches_directional_derivative(self):
        stream = np.array([[0, 0], [16, 0], [0, 16], [8, 8], [32, 31]])
        wish = np.array([1., 1., 1., -2., .5], dtype=np.float32)
        credit = binary_vote_backward(stream, wish)
        np.testing.assert_allclose(credit[:3], [[.25, -.25], [1/324, -17/324], [17/324, -1/324]])
        displacement = np.array([[1, 0], [0, 1], [2, 1], [-1, 1], [1, -2]])

        def smooth(votes):
            return wish * (votes[:, 0] + 1) / (votes.sum(axis=-1) + 2)

        epsilon = 1e-4
        finite = (smooth(stream + epsilon * displacement) - smooth(stream - epsilon * displacement)) / (2 * epsilon)
        np.testing.assert_allclose((credit * displacement).sum(axis=-1), finite, rtol=1e-6)

    def test_mass_cap_backward(self):
        stream = np.array([[0, 0], [31, 32], [40, 60], [100, 0]])
        utility = np.tile((2., -3.), (len(stream), 1))
        actual = vote_norm_backward(stream, utility)
        np.testing.assert_array_equal(actual[:2], utility[:2])
        np.testing.assert_allclose(actual[2:], [[1.89, -1.26], [0., -3.15]], rtol=1e-6)

    def test_integer_packed_counts_match_scalar_luts(self):
        rng = np.random.default_rng(10)
        x = rng.integers(2, size=(7, 70), dtype=np.uint8)
        a, b = rng.integers(2, size=(2, 11, 70), dtype=np.uint8)
        expected = np.where(x[:, None, :], b[None, :, :], a[None, :, :]).sum(axis=2)
        observed = unary_counts(x, a, b, integer_only=True)
        self.assertEqual(observed.dtype.kind, "i")
        np.testing.assert_array_equal(observed, expected)
        np.testing.assert_array_equal(unary_counts(x[:, :0], a[:, :0], b[:, :0], integer_only=True),
                                      np.zeros((len(x), len(a))))

    def test_composed_forward_and_both_backward_paths(self):
        # One input, an identity receiver, and two complementary branch votes.
        receiver = DenseReceiver((0,), 2, 2)
        empty = ShallowProgram(1, 2)
        body = ShallowProgram(1, 2, (Module(receiver, (2, 1)),))
        head = UnaryProjection(1, 2, (1, 2))
        program = ResidualProgram((empty, body), head)
        network = ResidualProgram.from_payload(program.to_payload()).compile()
        inputs = np.array([[0], [1]], dtype=np.uint8)
        labels = np.array([0, 1])
        forward = network.forward(inputs)
        np.testing.assert_array_equal(forward.blocks[0].stream, forward.blocks[1].stream)
        np.testing.assert_array_equal(forward.final_stream, [[[0, 2]], [[2, 0]]])
        np.testing.assert_array_equal(forward.scores, [[1, 0], [0, 1]])
        self.assertIsNone(forward.head_receiver)

        terminal = count_feature_wish(forward.scores, inputs, np.array([[-1], [1]]), labels)
        # The head sees vote pairs (0,2) and (2,0), while the branch sees mass one.
        final_credit = terminal * np.array([[3, -1], [1, -3]]) / 16
        local, input_credit = backward(network, forward, labels)
        np.testing.assert_allclose(local[1].utility, final_credit)
        np.testing.assert_allclose(local[1].gains[:, 0], final_credit[[0, 1], [1, 0]])
        branch_wish = (final_credit[:, :1] - final_credit[:, 1:]) / 4
        initial_credit = final_credit + branch_wish * np.array([[2, -1], [1, -2]]) / 9
        np.testing.assert_allclose(local[0].utility, initial_credit)
        np.testing.assert_allclose(input_credit[:, 0], local[0].utility)

    def test_linear_output_credit_agrees_with_addressed_interventions(self):
        receiver = DenseReceiver((0,), 2, 2)
        bank = CompiledBank(ShallowProgram(1, 2, (Module(receiver, (2, 3)), Module(receiver, (1, 0)))))
        emitted = np.array([[0, 1], [1, 0], [1, 1]])
        utility = np.array([[2, -3], [1, 1], [3, 2]], dtype=np.float32)
        gain, wish = linear_module_credit(bank, emitted, utility)
        expected = (module_votes(bank, emitted) * utility[:, None, :]).sum(axis=-1)
        np.testing.assert_array_equal(gain, expected)
        np.testing.assert_array_equal(wish, [[2, -2], [1, -1], [3, -3]])
        before = module_votes(bank, emitted)
        after = module_votes(bank, 1 - emitted)
        np.testing.assert_array_equal(linear_reference_gains(utility, bank.head_matrix, 1 - emitted,
                                                           bank.head_matrix, emitted),
                                      ((after - before) * utility[:, None, :]).sum(axis=-1))
        swapped_words = ((bank.head_matrix & 1) << 1) | (bank.head_matrix >> 1)
        np.testing.assert_array_equal(linear_reference_gains(utility, swapped_words, 1 - emitted,
                                                           bank.head_matrix, emitted), np.zeros(emitted.shape))
        moments = linear_output_moments(emitted, utility)
        signed = np.ldexp(moments.signed, moments.exponent).reshape(2, 2, 2)
        squared = np.ldexp(moments.squared, 2 * moments.exponent).reshape(2, 2, 2)
        for channel, feature, address in np.ndindex(signed.shape):
            examples = utility[emitted[:, feature] == address, channel]
            self.assertAlmostEqual(signed[channel, feature, address], examples.sum())
            self.assertAlmostEqual(squared[channel, feature, address], (examples ** 2).sum())

    def test_residual_depth_and_stochastic_continuation(self):
        cfg = PlasticityConfig(population=8, tanh_scale=.1, stochastic_presence=True, receiving_entries=16,
                               retirement_budget_bits=250, budget_admission_offset=True)
        rng = np.random.default_rng(1)
        inputs = rng.integers(2, size=(40, 6), dtype=np.uint8)
        labels = inputs[:, 0]
        single = ResidualPlasticity(6, 2, 1, cfg)
        deep = ResidualPlasticity(6, 2, 4, cfg)
        self.assertEqual(len(single.blocks), 1)
        self.assertEqual(len(deep.blocks), 4)
        np.testing.assert_array_equal(single.network.head_bits, deep.network.head_bits)
        for _ in range(12):
            frozen = deep.network.forward(inputs)
            events = deep.step(inputs, labels)
            for bank, block, event in zip(deep.network.blocks, frozen.blocks, events, strict=True):
                np.testing.assert_array_equal(bank.scores(block.inputs), block.votes + event.delta)
        self.assertGreater(deep.projection_flips, 0)
        self.assertTrue(all(block.program().width for block in deep.blocks))
        saved = json.loads(json.dumps(deep.payload()))
        resumed = ResidualPlasticity(6, 2, 4, cfg, saved=saved)
        np.testing.assert_array_equal(deep.network.scores(inputs), resumed.network.scores(inputs))
        for _ in range(5):
            deep.step(inputs, labels)
            resumed.step(inputs, labels)
        self.assertEqual(deep.payload(), resumed.payload())

    def test_last_vote_norm_runs_before_direct_projection_even_when_empty(self):
        projection = UnaryProjection(1, 2, (1, 2))
        program = ResidualProgram((ShallowProgram(1, 2),), projection, mass_cap=63, input_vote_mass=64)
        trace = program.compile().forward(np.array([[0], [1]], dtype=np.uint8))
        np.testing.assert_array_equal(trace.final_stream, [[[0, 63]], [[63, 0]]])
        np.testing.assert_array_equal(trace.scores, [[1, 0], [0, 1]])
        self.assertEqual(program.to_payload()["format"], "lcl-residual-v2")

    def test_projection_bit_evidence_matches_count_loss_interventions(self):
        learner = ResidualPlasticity(2, 2, 1, PlasticityConfig(population=3, bit_threshold=2))
        x = np.array([[0, 1], [0, 0], [1, 0]], dtype=np.uint8)
        y = np.array([1, 0, 0])
        before = learner.network.forward(x)
        expected = np.zeros_like(learner.projection_readiness)
        for c, source, address in np.ndindex(expected.shape):
            visited = x[:, source] == address
            old = before.scores[visited]
            new = old.copy()
            new[:, c] += 1 - 2 * int(learner.network.head_bits[c, source, address])
            labels = y[visited]
            gain = (np.log((old.sum(axis=1) + 2) / (old[np.arange(len(old)), labels] + 1))
                    - np.log((new.sum(axis=1) + 2) / (new[np.arange(len(new)), labels] + 1)))
            if np.any(gain):
                expected[c, source, address] = gain.mean() / np.sqrt(np.square(gain).mean())
        learner.step(x, y)
        np.testing.assert_allclose(learner.projection_readiness, expected, atol=1e-6)
