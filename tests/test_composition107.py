"""Exact identity, trained zero-correction, and reconvergent XOR checks."""

from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest

try:
    import numpy as np
except ImportError as error:
    raise unittest.SkipTest("dense composition requires NumPy") from error

from lrp.composition107 import CompositionTrainer, build_composed_classifier
from lrp.credit106 import dense_backward, direct_ce
from lrp.graded_credit import weight_at
from lrp.kernels106 import mixer_evidence, pack_columns
from lrp.optimization import OptimizerState
from lrp.program import forward
from lrp.training import train_batch
from experiments.training_checkpoint import load_training_checkpoint, save_training_checkpoint


class DenseCompositionTests(unittest.TestCase):
    def setUp(self):
        rng = Random(107)
        self.inputs = np.array([[rng.randrange(2) for _ in range(7)] for _ in range(37)], dtype=np.uint8)
        self.labels = np.array([rng.randrange(3) for _ in self.inputs], dtype=np.uint8)
        self.packed = pack_columns(self.inputs)

    def model(self, **options):
        return build_composed_classifier(7, (5, 5, 5, 5), 3, 32, 107, **options)

    def test_identity_preserves_every_binary_input_and_both_credit_algebras(self):
        model = self.model(initialization="identity")
        trainer = CompositionTrainer(model)
        values = trainer.forward(self.inputs)
        expected = values.banks[0].outputs
        full_patterns = ((np.arange(32)[:, None] >> np.arange(5)) & 1).astype(np.uint8)
        from lrp.kernels106 import trace_bank

        raw = np.arange(160, dtype=np.int32).reshape(32, 5) % 17 - 8
        mass = np.arange(160, dtype=np.int32).reshape(32, 5) % 7 + 1
        for frozen, learned in zip(values.banks[1:], trainer.banks[1:], strict=True):
            np.testing.assert_array_equal(frozen.outputs, expected)
            bank = trace_bank(full_patterns, learned.mixer, learned.activation)
            np.testing.assert_array_equal(bank.outputs, full_patterns)
            np.testing.assert_array_equal(bank.counts, full_patterns + 2)
            bounded_value, bounded_count = dense_backward(bank, raw)
            full_value, full_count = dense_backward(bank, raw, mass)
            np.testing.assert_array_equal(bounded_value, raw)
            np.testing.assert_array_equal(bounded_count, np.ones_like(raw))
            np.testing.assert_array_equal(full_value, raw)
            np.testing.assert_array_equal(full_count, mass)

    def test_zero_correction_is_identity_but_mixer_evidence_passes(self):
        model = self.model(composition="residual", initialization="zero-correction")
        trainer = CompositionTrainer(model, fixed=False)
        trace = trainer.forward(self.inputs)
        direct = direct_ce(trace.head.scores, self.labels, trace.head.votes, fixed=False)
        fitted, _, _ = trainer.backward_credit(trace, direct)
        for bank, effective, weights, state in zip(
            trace.banks[1:], trace.effective_banks[1:], fitted[1:], trainer.banks[1:], strict=True,
        ):
            np.testing.assert_array_equal(bank.outputs, np.zeros_like(bank.outputs))
            np.testing.assert_array_equal(effective, trace.banks[0].outputs)
            upstream, mass = dense_backward(bank, weights)
            np.testing.assert_array_equal(upstream, np.zeros_like(upstream))
            np.testing.assert_array_equal(mass, np.zeros_like(mass))
            evidence = mixer_evidence(bank.inputs, bank.u0, bank.u1, bank.d0, bank.d1, weights)
            self.assertTrue(np.any(evidence[~state.mixer.astype(bool)] > 0))
        self.assertEqual(trace.packed(), forward(model.program, self.packed, len(self.labels)))

    def test_explicit_xor_agrees_with_packed_training_in_both_rules(self):
        model = self.model(composition="residual")
        for backward in ("bounded", "full"):
            with self.subTest(backward=backward):
                state = OptimizerState(
                    model.program, tuple((37,) * model.program.cells[signal - model.program.n_inputs].adjustable_bits
                                         for signal in model.program.trainable_signals),
                )
                trainer = CompositionTrainer(model, state=state, backward=backward, threshold=3,
                                             allocation="greedy")
                for _ in range(2):
                    reference = train_batch(
                        model, state, self.packed, self.labels.tolist(), threshold=3, margin=32,
                        objective="cross_entropy", credit_merge=f"{backward}-normalized",
                        instruction_update="greedy", propagate_inputs=False,
                    )
                    actual = trainer.step((self.inputs, self.labels))
                    self.assertEqual(reference.trace, actual.forward.packed())
                    for start, computed in zip(trainer._bank_starts, actual.fitting[:-1], strict=True):
                        first = model.program.n_inputs + start
                        desired = np.array([
                            [weight_at(reference.fitting_weights[signal], row) for signal in
                             range(first, first + computed.shape[1])] for row in range(len(self.labels))
                        ])
                        np.testing.assert_array_equal(desired, computed)
                    self.assertEqual(reference.state, trainer.snapshot()[1])
                    state = reference.state
                self.assertNotEqual(model.program, state.program)

    def test_isolated_override_is_exact_and_read_only(self):
        model = self.model(composition="residual", initialization="random")
        trainer = CompositionTrainer(model)
        before = trainer.snapshot()
        dense = model.program.n_inputs + trainer._bank_starts[1]
        xor = dense + trainer.banks[1].mixer.shape[0]
        for signal in (0, dense, xor):
            for bit in (0, 1):
                forced = (1 << len(self.labels)) - 1 if bit else 0
                trace = forward(model.program, self.packed, len(self.labels), overrides={signal: forced})
                self.assertEqual(trainer.forward(self.inputs, force=(signal, bit)).packed(), trace)
        self.assertEqual(before, trainer.snapshot())

    def test_zero_correction_keeps_parameter_budget_and_fp32_checkpoint_state(self):
        sequential = self.model()
        model = self.model(composition="residual", initialization="zero-correction")
        self.assertEqual(model.program.cells[:5], sequential.program.cells[:5])
        self.assertEqual(
            sum(getattr(cell, "adjustable_bits", 0) for cell in model.program.cells),
            sum(getattr(cell, "adjustable_bits", 0) for cell in sequential.program.cells),
        )
        self.assertEqual(
            [cell.table for cell in model.program.cells[-96:]],
            [cell.table for cell in sequential.program.cells[-96:]],
        )
        options = dict(fixed=False, precision="float32", allocation="greedy", threshold=3)
        trainer = CompositionTrainer(model, **options)
        trainer.step((self.inputs, self.labels))
        executable, state = trainer.snapshot()
        config = {"threshold": 3, "credit_merge": "bounded-normalized", "representation": "float32"}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.json.gz"
            save_training_checkpoint(path, executable, state, configuration=config, dataset={}, history=())
            restored = load_training_checkpoint(path, configuration=config)
        resumed = CompositionTrainer(restored.model, state=restored.state, **options)
        for controller in (trainer, resumed):
            controller.step((self.inputs, self.labels))
        self.assertEqual(resumed.snapshot(), trainer.snapshot())
        self.assertEqual(resumed.banks[1].mixer_pressure.dtype, np.float32)


if __name__ == "__main__":
    unittest.main()
