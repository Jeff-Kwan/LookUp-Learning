"""Type and numerical fixtures for unquantized binary32 learning operations."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

try:
    import numpy as np
except ModuleNotFoundError as error:
    if error.name != "numpy":
        raise
    raise unittest.SkipTest("array precision requires NumPy") from error

from experiments.step106_precision_probe import _decimal_rows, _fitted_banks, _stack
from experiments.training_checkpoint import load_training_checkpoint, save_training_checkpoint
from lrp.credit106 import ce_cases, direct_ce, fit_credit
from lrp.dense_architecture import build_dense_classifier
from lrp.kernels106 import activation_evidence, mixer_evidence
from lrp.learning106 import ArrayTrainer


class Binary32LearningTests(unittest.TestCase):
    def test_direct_forced_votes_match_independent_decimal_loss(self):
        rng = np.random.default_rng(107)
        model = build_dense_classifier(11, (5,), 3, 128, 42)
        inputs = rng.integers(0, 2, size=(17, 11), dtype=np.uint8)
        labels = inputs.sum(axis=1) % model.classes
        _, _, _, trace = _stack(model, inputs)
        direct = direct_ce(trace.scores, labels, trace.votes, fixed=False, dtype=np.float32)
        self.assertEqual(direct.dtype, np.float32)
        decimal = _decimal_rows(model, inputs, labels, "full")
        np.testing.assert_allclose(direct, decimal[:, -384:], atol=2e-7, rtol=0)

    def test_correct_case_sums_small_rivals_without_subtracting_unit_mass(self):
        scores = np.asarray([[8192, 7680, 7680]], dtype=np.int64)
        labels = np.asarray([0])
        cases32 = ce_cases(scores, labels, fixed=False, dtype=np.float32)
        cases64 = ce_cases(scores, labels, fixed=False)
        for single, double in zip(cases32, cases64, strict=True):
            self.assertGreater(single[0, 0], 0)
            self.assertLess(single[0, 0], 1e-6)
            np.testing.assert_allclose(single, double, rtol=1e-6, atol=0)

    def test_full_and_bounded_preserve_fp32_against_decimal_recursion(self):
        rng = np.random.default_rng(106)
        model = build_dense_classifier(13, (7, 7, 7, 7), 3, 11, 42, activation="random")
        inputs = rng.integers(0, 2, size=(16, 13), dtype=np.uint8)
        labels = inputs.sum(axis=1) % model.classes
        banks, head, _, trace = _stack(model, inputs)
        direct = direct_ce(trace.scores, labels, trace.votes, fixed=False, dtype=np.float32)
        for method in ("full", "bounded"):
            with self.subTest(method=method):
                evidence = _fitted_banks(banks, head, trace, direct, fixed=False, mode=method)
                self.assertTrue(all(fit.dtype == np.float32 for fit in evidence))
                expected = _decimal_rows(model, inputs, labels, method)
                np.testing.assert_allclose(np.column_stack((*evidence, direct)), expected, atol=3e-7, rtol=0)

        raw = np.array([9, 6, 5], dtype=np.float32)
        mass = np.array([0, 3, 2], dtype=np.int64)
        actual = fit_credit(raw, mass, fixed=False)
        self.assertEqual(actual.dtype, np.float32)
        np.testing.assert_array_equal(actual, [0, 2, 2.5])

    def test_evidence_preserves_fp32_and_agrees_with_scalar_interventions(self):
        rng = np.random.default_rng(108)
        model = build_dense_classifier(9, (4,), 3, 5, 42, activation="random")
        inputs = rng.integers(0, 2, size=(257, 9), dtype=np.uint8)
        labels = inputs.sum(axis=1) % model.classes
        banks, head, _, trace = _stack(model, inputs)
        bank = banks[0]
        direct = direct_ce(trace.scores, labels, trace.votes, fixed=False, dtype=np.float32)
        fitting = _fitted_banks(banks, head, trace, direct, fixed=False, mode="bounded")[0]
        mixer = mixer_evidence(bank.inputs, bank.u0, bank.u1, bank.d0, bank.d1, fitting)
        activation = activation_evidence(bank.counts, fitting, bank.tables.shape[1])
        head_entries = head.evidence(trace, direct)
        self.assertTrue(all(value.dtype == np.float32 for value in (mixer, activation, head_entries)))
        mixer_reference = np.zeros(mixer.shape)
        activation_reference = np.zeros(activation.shape)
        vote_reference = np.zeros(head_entries.shape)
        for example, row in enumerate(inputs):
            for receiver, table in enumerate(bank.tables):
                count = int(bank.counts[example, receiver])
                credit = float(fitting[example, receiver])
                activation_reference[receiver, count] += credit
                for source, value in enumerate(row):
                    current = bank.u1[receiver, source] if value else bank.u0[receiver, source]
                    count0 = count - int(current)
                    mixer_reference[receiver, source, value] += credit * (int(table[count0 + 1]) - int(table[count0]))
            for vote, address in enumerate(trace.addresses[example]):
                vote_reference[vote, address] += float(direct[example, vote])
        np.testing.assert_allclose(mixer, mixer_reference, atol=1e-5, rtol=0)
        np.testing.assert_allclose(activation, activation_reference, atol=1e-5, rtol=0)
        np.testing.assert_allclose(head_entries, vote_reference, atol=3e-5, rtol=0)

    def test_float32_checkpoint_resumes_exact_frozen_proposals(self):
        rng = np.random.default_rng(107)
        model = build_dense_classifier(11, (5, 5), 3, 8, 42, train_activation=False)
        settings = dict(precision="float32", fixed=False, allocation="greedy", backward="bounded")
        config = {"threshold": 32, "representation": "float32", "credit_merge": "bounded-normalized"}
        batches = [(rng.integers(0, 2, size=(64, 11), dtype=np.uint8),
                    rng.integers(0, 3, size=64, dtype=np.uint8)) for _ in range(4)]
        uninterrupted = ArrayTrainer(model, **settings)
        uninterrupted.step(batches[0])
        executable, state = uninterrupted.snapshot()
        self.assertTrue(any(value > 0 for row in state.pressures for value in row))
        with TemporaryDirectory() as temp:
            checkpoint = Path(temp) / "state.json.gz"
            save_training_checkpoint(checkpoint, executable, state, configuration=config,
                                     dataset={"seed": 42}, history=[{"epoch": 1}])
            saved = load_training_checkpoint(checkpoint, configuration=config, dataset={"seed": 42})
        resumed = ArrayTrainer(saved.model, state=saved.state, **settings)
        for batch in batches[1:]:
            first = uninterrupted.step(batch)
            second = resumed.step(batch)
            self.assertEqual(first.forward.packed(), second.forward.packed())
            self.assertEqual(resumed.head_pressure.dtype, np.float32)
            self.assertTrue(all(bank.mixer_pressure.dtype == np.float32 for bank in resumed.banks))
            self.assertEqual(uninterrupted.snapshot(), resumed.snapshot())


if __name__ == "__main__":
    unittest.main()
