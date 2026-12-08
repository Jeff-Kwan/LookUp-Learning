"""Independent exposure-weight and continuation checks for decayed history."""

from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("forgetting checks require NumPy") from None

from experiments.step122_checkpoint import load_checkpoint, save_checkpoint
from experiments.step123_forgetting import (ExposureAdaptation, ForgettingCondition, decay_history, exposure_weights,
                                             frozen_forecast, trainer_for)
from lcl.adaptation import _ZERO, ScaledMoments
from lcl.architecture import build_programmable_classifier
from lcl.learner import ArrayTrainer


def moments(stream):
    signed = stream.sum(axis=0, dtype=np.float64).astype(np.float32)
    squared = np.square(stream.astype(np.float64)).sum(axis=0).astype(np.float32)
    return ScaledMoments(signed, squared, np.where(squared > 0, 0, _ZERO).astype(np.int16))


class ExposureHistoryTests(unittest.TestCase):
    def test_frozen_stream_partition_matches_direct_weighted_moments(self):
        stream = np.array([[1, 1, 4], [2, -2, 0], [-3, 6, 0], [1, -2, 0],
                           [.5, -1, 0], [.25, -10, 0], [-.25, 8, 0]], dtype=np.float32)
        bits = np.array([0, 1, 0], dtype=np.uint8)
        weights = np.array([2 ** (-(len(stream) - row - 1) / 55_000) for row in range(len(stream))])
        expected = stream * weights[:, None]
        for cuts in ((), (1, 3, 4), tuple(range(1, len(stream)))):
            with self.subTest(cuts=cuts):
                adapter = ExposureAdaptation()
                for piece in np.split(stream, cuts):
                    batch = (moments(piece), moments(piece * exposure_weights(len(piece))[:, None]), len(piece))
                    fit = adapter.step({"toy": (bits, batch)})["toy"]
                    self.assertFalse(fit.accepted.any())
                observed = adapter.states["toy"]
                sign = 1 - 2 * bits.astype(np.int8)
                np.testing.assert_allclose(np.ldexp(observed.signed, observed.exponent),
                                           expected.sum(axis=0) * sign, rtol=2e-6, atol=8e-7)
                np.testing.assert_allclose(np.ldexp(observed.squared, 2 * observed.exponent),
                                           np.square(expected).sum(axis=0), rtol=2e-6, atol=8e-7)
                self.assertEqual(adapter.examples_processed, len(stream))

    def test_half_life_scales_signed_and_squared_history_by_distinct_powers(self):
        start = moments(np.array([[2, -4], [3, -7]], dtype=np.float32))
        endpoint = decay_history(start, 55_000)
        np.testing.assert_array_equal(endpoint.signed, start.signed * .5)
        np.testing.assert_array_equal(endpoint.squared, start.squared * .25)
        np.testing.assert_array_equal(endpoint.exponent, start.exponent)

    def test_unweighted_gate_controls_eligibility_even_if_weighted_sign_reverses(self):
        stream = np.array([[-1.00001, -1.00001], [1, 1]], dtype=np.float32)
        raw = moments(stream)
        weighted = moments(stream * exposure_weights(2)[:, None])
        self.assertTrue(np.all(raw.signed < 0))
        self.assertTrue(np.all(weighted.signed > 0))
        adapter = ExposureAdaptation()
        adapter.states["toy"] = moments(np.ones((100, 2), dtype=np.float32))
        bits = np.array([0, 1], dtype=np.uint8)
        before = raw.signed.copy()
        fit = adapter.step({"toy": (bits, (raw, weighted, 2))})["toy"]
        np.testing.assert_array_equal(fit.eligible, [False, True])
        np.testing.assert_array_equal(fit.bits, [0, 0])
        np.testing.assert_array_equal(raw.signed, before)
        self.assertGreater(adapter.states["toy"].signed[0], 0)
        self.assertEqual(adapter.states["toy"].exponent[1], _ZERO)

    def test_checkpoint_reproduces_the_next_exposure_and_executable_edit(self):
        condition = ForgettingCondition("tiny", depth=2, width=7)
        model = build_programmable_classifier(5, (7, 7), 3, 30, initialization="identity")
        trainer = trainer_for(condition, model)
        rnd = np.random.default_rng(77)
        inputs = rnd.integers(0, 2, (37, 5), dtype=np.uint8)
        labels = rnd.integers(0, 3, 37, dtype=np.uint8)
        trainer.step((inputs[:19], labels[:19]))
        with TemporaryDirectory() as directory:
            path = Path(directory, "forgetting.npz")
            save_checkpoint(path, trainer, asdict(condition), {}, {}, ())
            checkpoint = load_checkpoint(path, configuration=asdict(condition))
        restored = trainer_for(condition, checkpoint.model, state=checkpoint.state, adaptation=checkpoint.adaptation)
        self.assertEqual(restored.adaptation.examples_processed, 19)
        original = trainer.step((inputs[19:], labels[19:]))
        continued = restored.step((inputs[19:], labels[19:]))
        for name, fit in original.entries.items():
            np.testing.assert_array_equal(fit.accepted, continued.entries[name].accepted)
        self.assertEqual(restored.adaptation.examples_processed, 37)
        self.assertEqual(trainer.snapshot(), restored.snapshot())
        self.assertEqual(trainer.adaptation.to_payload(), restored.adaptation.to_payload())

    def test_frozen_forecast_tracks_exposures_without_updating_the_checkpoint(self):
        model = build_programmable_classifier(5, (6, 6), 3, 34, initialization="identity")
        control = ArrayTrainer(model, objective="count", backward="fanout", policy="statistical", eta=1)
        rnd = np.random.default_rng(77)
        inputs = rnd.integers(0, 2, (39, 5), dtype=np.uint8)
        labels = rnd.integers(0, 3, 39, dtype=np.uint8)
        control.step((inputs[:15], labels[:15]))
        before = control.snapshot(), control.adaptation.to_payload()
        replay = frozen_forecast(control, ((inputs[15:23], labels[15:23]), (inputs[23:30], labels[23:30])),
                                 (inputs[30:], labels[30:]))
        self.assertEqual(replay["exposures"], 15)
        self.assertEqual(replay["optimizer_updates"], 0)
        self.assertEqual(before, (control.snapshot(), control.adaptation.to_payload()))
