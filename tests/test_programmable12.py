"""Independent finite-intervention and executable checks for programmable LUT layers."""

from itertools import product
from math import exp, log
import unittest

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("programmable array training requires NumPy") from None

from lrp.architecture import model_from_payload, model_to_payload
from lrp.behavior import fit_credit
from lrp.inertia import OptimizerState, fit_dense, fit_head
from lrp.kernels import adjacent, pack_columns, trace_bank
from lrp.learner import ArrayTrainer, build_programmable_classifier
from lrp.program import Cell, forward
from lrp.unary_head import UnaryHead


def _scaled_loss(scores, label):
    """Independent double-precision CE / beta evaluated on scalar integer scores."""
    gaps = [(int(score) - int(scores[label])) / 32 for score in scores]
    return 32 * log(sum(exp(gap) for gap in gaps))


class UnaryProjectionTests(unittest.TestCase):
    def setUp(self):
        # Constant zero and one, common identity, and a feature with all three
        # possible coefficients. The common identity shifts every class equally.
        self.words = ((0, 2, 1, 3), (0, 2, 2, 3), (0, 2, 0, 3))
        self.tables = np.array(self.words, dtype=np.uint8).ravel()
        cells = tuple(Cell(word, (j,)) for population in self.words for j, word in enumerate(population))
        self.head = UnaryHead(cells, range(4), 3, 4)
        self.features = np.array(list(product((0, 1), repeat=4)), dtype=np.uint8)
        self.labels = np.arange(len(self.features)) % 3
        self.trace = self.head.trace(self.features, self.tables)
        self.direct = self.head.direct(self.trace, self.labels)

    def _votes(self, features):
        return [[(word >> bit) & 1 for word, bit in zip(class_words, features, strict=True)]
                for class_words in self.words]

    def test_exact_class_scores_and_grouped_output_entry_evidence(self):
        grouped = np.zeros((3, 4, 2))
        for i, (features, label) in enumerate(zip(self.features.tolist(), self.labels, strict=True)):
            votes = self._votes(features)
            scores = [sum(population) for population in votes]
            self.assertEqual(self.trace.votes[i].tolist(), sum(votes, []))
            self.assertEqual(self.trace.scores[i].tolist(), scores)
            for c, j in product(range(3), range(4)):
                score_zero, score_one = scores.copy(), scores.copy()
                score_zero[c] -= votes[c][j]
                score_one[c] += 1 - votes[c][j]
                expected = _scaled_loss(score_zero, label) - _scaled_loss(score_one, label)
                case = self.direct.one if votes[c][j] else self.direct.zero
                self.assertAlmostEqual(case[i, c], expected, places=6)
                self.assertTrue(expected > 0 if c == label else expected < 0)
                grouped[c, j, features[j]] += expected
        measured = self.head.evidence(self.trace, self.direct)
        np.testing.assert_allclose(measured, grouped.reshape(-1, 2), atol=1e-6, rtol=1e-6)
        self.assertEqual(measured.dtype, np.float32)
        # Constant contributions have no source sensitivity, yet either
        # addressed entry can receive a useful isolated contribution repair.
        self.assertTrue(np.any(measured.reshape(3, 4, 2)[:, 3] != 0))

    def test_terminal_credit_matches_complete_forcing_and_common_shifts(self):
        raw, mass = self.head.backward(self.trace, self.direct)
        for i, (features, label) in enumerate(zip(self.features.tolist(), self.labels, strict=True)):
            for j in range(4):
                zero, one = features.copy(), features.copy()
                zero[j], one[j] = 0, 1
                score_zero = list(map(sum, self._votes(zero)))
                score_one = list(map(sum, self._votes(one)))
                expected = _scaled_loss(score_zero, label) - _scaled_loss(score_one, label)
                self.assertAlmostEqual(raw[i, j], expected, places=6)
        self.assertTrue(np.all(np.abs(raw) <= 2))
        np.testing.assert_array_equal(mass, 2)
        np.testing.assert_array_equal(raw[:, (0, 1, 3)], 0)
        np.testing.assert_array_equal(fit_credit(raw, mass), raw / 2)
        self.assertEqual(raw.dtype, np.float32)

    def test_classwise_control_stops_after_redundant_eligible_head_edit(self):
        from experiments.step12_output_control import classwise_greedy

        bits = np.zeros((4, 2), dtype=np.bool_)
        pressure = np.full(bits.shape, 30.03, dtype=np.float32)
        labels = np.zeros(4, dtype=np.uint8)
        cells = tuple(Cell(0, (j,)) for _ in range(2) for j in range(2))
        head = UnaryHead(cells, range(2), 2, 2)
        trace = head.trace(np.zeros((4, 2), dtype=np.uint8), np.zeros(4, dtype=np.uint8))
        evidence = head.evidence(trace, head.direct(trace, labels))
        ordinary = fit_head(bits, evidence, pressure, threshold=32)
        selected, considered = classwise_greedy(trace, labels, bits, pressure, ordinary.eligible, threshold=32)
        self.assertEqual(np.argwhere(ordinary.accepted).tolist(), [[0, 0], [1, 0]])
        self.assertEqual(np.argwhere(selected).tolist(), [[0, 0]])
        self.assertEqual(considered, 3)
        self.assertFalse(bits.any())
        self.assertFalse(trace.scores.any())


class ProgrammableArchitectureTests(unittest.TestCase):
    def test_all_receiving_addresses_and_nonmonotonic_adjacent_cases(self):
        word = (1, 0, 1, 1, 0, 1)
        counts = np.arange(len(word), dtype=np.int16).reshape(-1, 1)
        tables = np.array([word], dtype=np.uint8)
        features = np.tri(len(word), len(word) - 1, k=-1, dtype=np.uint8)
        identity = np.repeat([[[0, 1]]], len(word) - 1, axis=1)
        trace = trace_bank(features, identity, tables)
        np.testing.assert_array_equal(trace.counts, counts)
        here, up, down = adjacent(counts, tables)
        self.assertEqual(here.ravel().tolist(), list(word))
        self.assertEqual(up.ravel().tolist(), [b - a for a, b in zip(word, (*word[1:], word[-1]), strict=True)])
        self.assertEqual(down.ravel().tolist(), [b - a for a, b in zip((word[0], *word[:-1]), word, strict=True)])
        np.testing.assert_array_equal(trace.outputs, here)

    def test_model_layout_identity_parity_and_head_budget(self):
        learned = build_programmable_classifier(12, (128, 128), 10, 42, initialization="identity")
        inherited = build_programmable_classifier(12, (128, 128), 10, 42, initialization="identity", head="inherited")
        self.assertEqual(learned.program.cells[:256], inherited.program.cells[:256])
        self.assertEqual(learned.votes_per_class, 128)
        self.assertEqual(sum(node.adjustable_bits for node in learned.program.cells[256:]), 2560)
        self.assertEqual(sum(node.adjustable_bits for node in inherited.program.cells[256:]), 10240)
        trainer = ArrayTrainer(model_from_payload(model_to_payload(learned)), conditional=True)
        features = np.random.default_rng(12).integers(0, 2, size=(31, 12), dtype=np.uint8)
        actual = trainer.forward(features)
        np.testing.assert_array_equal(actual.banks[0].outputs, actual.banks[1].outputs)
        self.assertEqual(actual.packed(), forward(learned.program, pack_columns(features), len(features)))

    def test_conditional_dense_proposals_use_one_frozen_global_state_and_resume(self):
        model = build_programmable_classifier(12, (8, 8), 3, 43, initialization="identity")
        count = model.program.n_inputs
        pressures = tuple((31.875,) * model.program.cells[signal - count].adjustable_bits
                          for signal in model.program.trainable_signals)
        seed_state = OptimizerState(model.program, pressures)
        calls = []

        def recording(*args, **kwargs):
            self.assertEqual(trainer.snapshot()[1], seed_state)
            self.assertTrue(kwargs["conditional"])
            calls.append(1)
            return fit_dense(*args, **kwargs)

        trainer = ArrayTrainer(model, state=seed_state, conditional=True, bank_transition=recording)
        rng = np.random.default_rng(304)
        features = rng.integers(0, 2, size=(216, 12), dtype=np.uint8)
        labels = rng.integers(0, 3, size=216, dtype=np.uint8)
        batch = (features, labels)
        update = trainer.step(batch, audit=True)
        self.assertEqual(len(calls), 2)
        self.assertTrue(update.head_result.accepted.any())
        changed, state = trainer.snapshot()
        self.assertNotEqual(state, seed_state)
        second = ArrayTrainer(changed, state=state, conditional=True)
        resumed = ArrayTrainer(model_from_payload(model_to_payload(changed)), state=state, conditional=True)
        first_step = second.step(batch, audit=True)
        next_step = resumed.step(batch, audit=True)
        self.assertEqual(first_step.forward.packed(), next_step.forward.packed())
        self.assertEqual(second.snapshot(), resumed.snapshot())
