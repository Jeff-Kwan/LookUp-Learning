"""Exact addressing, interventions, and checkpointing for shallow CountQuant."""

from dataclasses import replace
from itertools import product
import unittest

import numpy as np

from lcl import count_quant, forward, select_outputs
from lcl.architecture import model_from_payload, model_to_payload
from lcl.constructive import CompiledBank, ShallowProgram, initialize
from lcl.constructive_scale import develop_with_inertia, frozen_credit, grouped_evidence, packed_cache_scores
from lcl.kernels import pack_columns, unpack_columns
from lcl.plasticity import Plasticity, PlasticityConfig


class CountQuantTests(unittest.TestCase):
    def test_endpoints_and_midpoint_tie(self):
        for fan_in in (7, 8, 784):
            counts = np.arange(fan_in + 1, dtype=np.int32)
            for entries in (2, 16, fan_in + 1):
                with self.subTest(fan_in=fan_in, entries=entries):
                    bank = CompiledBank(initialize(fan_in, 2, 1, 42, zero=False, receiving_entries=entries,
                                                   train_activation=False))
                    expected = [min(entries - 1, entries * s // fan_in) for s in range(fan_in + 1)]
                    np.testing.assert_array_equal(count_quant(counts, fan_in, entries), expected)
                    self.assertEqual(count_quant(0, fan_in, entries), 0)
                    self.assertEqual(count_quant(fan_in, fan_in, entries), entries - 1)
                    np.testing.assert_array_equal(bank.receiving[0, expected], counts >= (fan_in + 1) // 2)
        # Odd fixed resolutions can put counts below the raw midpoint in its bin.
        np.testing.assert_array_equal(count_quant(np.arange(7), 6, 3), [0, 0, 1, 1, 2, 2, 2])

    def test_full_resolution_and_packed_round_trip(self):
        old = initialize(6, 2, 3, 42, zero=False)
        explicit = initialize(6, 2, 3, 42, receiving_entries=7)
        self.assertEqual(explicit.to_payload(), old.to_payload())
        x = np.asarray(list(product((0, 1), repeat=6)), dtype=np.uint8)
        program = initialize(6, 2, 3, 42, receiving_entries=3)
        self.assertEqual(ShallowProgram.from_payload(program.to_payload()), program)
        model = model_from_payload(model_to_payload(program.to_model()))
        self.assertEqual(ShallowProgram.from_model(model), program)
        signals = forward(model.program, pack_columns(x), len(x))
        votes = unpack_columns(select_outputs(model.program, signals), len(x))
        expected = votes.reshape(len(x), program.classes, program.width).sum(axis=2)
        bank = CompiledBank(program)
        np.testing.assert_array_equal(bank.scores(x), expected)
        np.testing.assert_array_equal(packed_cache_scores(bank, x.astype(np.float32)), expected)

    def test_raw_count_interventions_match_direct_count_loss(self):
        x = np.asarray(list(product((0, 1), repeat=6)), dtype=np.uint8)
        program = initialize(6, 2, 1, 42, receiving_entries=3)
        first, = program.modules
        receiver = replace(first.receiver, mixer=sum(2 << (2 * i) for i in range(6)), activation=0b010)
        bank = CompiledBank(replace(program, modules=(replace(first, receiver=receiver, outputs=(2, 1)),)))
        background = np.stack((x[:, 0] + 1, x[:, 1] + 2), axis=1).astype(np.int64)
        labels = (x[:, 0] ^ x[:, 1] ^ x[:, 2]).astype(np.intp)
        trace, _, wish, plus, minus = frozen_credit(bank, x, background, labels, True, "count")
        evidence = grouped_evidence(bank, trace, wish, plus, minus)
        raw = x.sum(axis=1).astype(int)
        np.testing.assert_array_equal(trace.counts[:, 0], raw)
        np.testing.assert_array_equal(trace.addresses[:, 0], np.minimum(2, raw // 2))
        np.testing.assert_array_equal(trace.d0[raw == 2], 0)
        np.testing.assert_array_equal(trace.d0[raw == 3], -1)
        np.testing.assert_array_equal(trace.d1[raw == 2], 1)
        np.testing.assert_array_equal(trace.d1[raw == 3], 0)
        rows = np.arange(len(x))

        def loss(scores):
            return -np.log((scores[rows, labels] + 1) / (scores.sum(axis=1) + 2))

        start = loss(background + bank.scores(x))
        readiness = {}
        develop_with_inertia(bank, x, background, labels, np.ones(1, dtype=bool), readiness,
                             decay_factor=1., threshold=2.)
        for name, (signed, mass) in evidence.items():
            bits = {family: getattr(bank, family) for family in evidence}
            for key in np.ndindex(bits[name].shape):
                changed = bits[name].copy()
                changed[key] ^= 1
                after = CompiledBank(bank.revised(**{**bits, name: changed}))
                gain = start - loss(background + after.scores(x))
                np.testing.assert_allclose(signed[key], gain.sum(), atol=1e-13, rtol=0)
                np.testing.assert_allclose(mass[key], abs(gain).sum(), atol=1e-13, rtol=0)
                if name == "mixer":
                    visits = np.count_nonzero(x[:, key[1]] == key[2])
                else:
                    addresses = trace.addresses if name == "receiving" else trace.outputs
                    visits = np.count_nonzero(addresses[:, 0] == key[1])
                norm = np.sqrt(visits * np.dot(gain, gain))
                expected = gain.sum() / norm if norm else 0.
                np.testing.assert_allclose(readiness[name][key], expected, atol=1e-6, rtol=0)

    def test_constructive_resolution_trainability_budget_and_resume(self):
        x = np.asarray(list(product((0, 1), repeat=6)), dtype=np.uint8)
        labels = (x.sum(axis=1) >= 3).astype(np.intp)
        for frozen in (False, True):
            with self.subTest(frozen=frozen):
                config = PlasticityConfig(population=8, retire=True,
                                           receiving_entries=2, fixed_threshold=frozen,
                                           retirement_budget_bits=500, budget_admission_offset=True)
                learner = Plasticity(6, 2, config)
                for _ in range(6):
                    learner.step(x, CompiledBank(learner.program()).scores(x), labels)
                resumed = Plasticity(6, 2, config, learner.payload())
                for _ in range(6):
                    scores = CompiledBank(learner.program()).scores(x)
                    event = learner.step(x, scores, labels)
                    resumed.step(x, scores, labels)
                    np.testing.assert_array_equal(scores + event.delta, CompiledBank(learner.program()).scores(x))
                    self.assertEqual(resumed.payload(), learner.payload())
                self.assertGreater(learner.program().width, 0)
                self.assertEqual(learner.committed_lut_bits, learner.program().width * (12 + 2 + 4))
                self.assertEqual("receiving" in learner.bit_readiness, not frozen)
                if frozen:
                    self.assertTrue(all(m.receiver.activation == 0b10 and not m.receiver.train_activation
                                        for m in (*learner.program().modules, *learner.prospective.program.modules)))
