"""Deterministic execution and simultaneous proposal checks."""

from dataclasses import replace
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("the array learner requires NumPy") from None

from lcl.architecture import model_from_payload, model_to_payload
from lcl.inertia import OptimizerState, fit_dense, fit_entries
from lcl.kernels import exact_matmul, pack_columns
from lcl.learner import ArrayTrainer, build_learner
from lcl.program import forward


class LearnerTests(unittest.TestCase):
    def test_exact_contraction_preserves_large_integers(self):
        for value in (2**24, 2**32, 2**62):
            with self.subTest(value=value):
                result = exact_matmul([[value, 1]], [[1], [1]])
                self.assertEqual(int(result[0, 0]), value + 1)

    def test_array_and_packed_execution_agree_and_snapshot_resumes(self):
        rng = np.random.default_rng(11)
        for depth in (1, 4):
            with self.subTest(depth=depth):
                fresh = build_learner(input_bits=24, width=16, depth=depth, classes=3)
                x = rng.integers(0, 2, size=(216, 24), dtype=np.uint8)
                y = rng.integers(0, 3, size=len(x), dtype=np.uint8)
                model, initial = fresh.snapshot()
                initial = replace(initial, pressures=tuple((31.9375,) * len(p) for p in initial.pressures))
                active = ArrayTrainer(model, state=initial)
                self.assertEqual(active.forward(x).packed(), forward(model.program, pack_columns(x), len(x)))
                changed = active.step((x, y))
                model, saved = active.snapshot()
                self.assertTrue(changed.head_result.accepted.any())
                resumed = ArrayTrainer(model_from_payload(model_to_payload(model)), state=saved)
                step = active.step((x, y))
                replay = resumed.step((x, y))
                self.assertEqual(step.forward.packed(), replay.forward.packed())
                for want, actual in zip(step.fitting[:-1], replay.fitting[:-1], strict=True):
                    self.assertEqual(actual.dtype, np.float32)
                    np.testing.assert_array_equal(want, actual)
                self.assertEqual(active.snapshot(), resumed.snapshot())

    def test_bank_and_head_proposals_all_see_the_frozen_executable(self):
        model = build_learner(input_bits=12, width=8, depth=2, classes=3, initialization="identity").model
        pressure = tuple((31.875,) * model.program.cells[signal - model.program.n_inputs].adjustable_bits
                         for signal in model.program.trainable_signals)
        before = OptimizerState(model.program, pressure)
        trainer = ArrayTrainer(model, state=before)
        calls = []

        def recorded(fit):
            def evaluate(*args, **kwargs):
                self.assertEqual(trainer.snapshot()[1], before)
                calls.append(fit.__name__)
                return fit(*args, **kwargs)
            return evaluate

        rng = np.random.default_rng(2)
        inputs = rng.integers(0, 2, size=(216, 12), dtype=np.uint8)
        labels = rng.integers(0, 3, size=216, dtype=np.uint8)
        with patch("lcl.learner.fit_dense", side_effect=recorded(fit_dense)), \
             patch("lcl.learner.fit_entries", side_effect=recorded(fit_entries)):
            update = trainer.step((inputs, labels))
        self.assertEqual(calls, ["fit_dense", "fit_dense", "fit_entries"])
        self.assertEqual(update.forward.packed(), forward(model.program, pack_columns(inputs), len(inputs)))
        self.assertNotEqual(trainer.snapshot()[1], before)
