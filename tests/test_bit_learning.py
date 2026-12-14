"""Direct bit updates and threshold scheduling."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from experiments.threshold_schedule import ThresholdSchedule
from experiments.train_icl import run
from lcl.bit_learning import BitReadiness, DirectBitLearner
from lcl.icl import ICLLearner
from lcl.projection import Projection
from lcl.refinement import RefinementConfig


class BitLearningTests(unittest.TestCase):
    def test_schedule_endpoints_and_validation(self):
        schedule = ThresholdSchedule(.5, 7, "linear", 2.)
        self.assertEqual([schedule(i) for i in (-1, 0, 3, 6, 8)], [.5, .5, 1.25, 2., 2.])
        self.assertEqual(ThresholdSchedule(.5, 1, "linear", 2.)(0), .5)
        self.assertEqual(ThresholdSchedule(1., 7)(6), 1.)
        for args in [(0., 1), (float("inf"), 1), (1., 0), (1., 3, "linear"),
                     (1., 3, "linear", float("nan")), (1., 3, "linear", -1.), (1., 3, "constant", 2.)]:
            with self.assertRaises(ValueError):
                ThresholdSchedule(*args)

    def test_threshold_change_preserves_readiness_and_ordinary_decay(self):
        p = Projection(np.zeros((1, 2, 2), dtype=np.uint8))
        state = BitReadiness(p, decay_factor=.5)
        state.outgoing[:] = [[[-.5, 0.], [0., 0.]]]
        evidence = np.array([[[0., .6], [.85, 0.]]], dtype=np.float32)
        unchanged, flips = state.develop(p, (evidence, None), threshold=1.)
        self.assertIs(unchanged, p)
        self.assertEqual(flips, (0, 0))
        evidence = np.array([[[0., .25], [.05, 0.]]], dtype=np.float32)
        updated, flips = state.develop(p, (evidence, None), threshold=.5)
        self.assertEqual(flips, (1, 0))
        np.testing.assert_array_equal(updated.bits, [[[0, 1], [0, 0]]])
        np.testing.assert_allclose(state.outgoing, [[[-.125, 0.], [.475, 0.]]])

    def test_constant_direct_optimizer_matches_fixed_inplace_and_reverse_order(self):
        rng = np.random.default_rng(17)
        cfg = RefinementConfig(bit_threshold=1., fully_inplace=True)
        legacy = ICLLearner(17, 4, 2, width=15, hidden_width=9, config=cfg)
        direct = DirectBitLearner(legacy.network)
        reverse = DirectBitLearner(legacy.network)
        flips = 0
        for update in range(14):
            inputs = rng.integers(2, size=(24, 17), dtype=np.uint8)
            labels = rng.integers(4, size=len(inputs))
            targets = labels if update % 2 == 0 else .8 * np.eye(4)[labels] + .05
            frozen = reverse.network
            trace = frozen.forward(inputs)
            credits, _ = frozen.backward(trace, targets)
            for layer, state, credit in reversed(list(zip(reverse.layers, trace.projections, credits, strict=True))):
                layer.apply(layer.evidence(state, credit), credit, threshold=1.)
            reverse.network = type(frozen)(tuple(layer.published for layer in reverse.layers))
            old_events, _, old_trace, _ = legacy.step(inputs, targets)
            new_events, _, new_trace, _ = direct.step(inputs, targets, threshold=1.)
            np.testing.assert_array_equal(old_trace.scores, new_trace.scores)
            self.assertEqual(direct.network.payload(), legacy.network.payload())
            self.assertEqual(direct.network.payload(), reverse.network.payload())
            for old, new, a, b, c in zip(old_events, new_events, legacy.layers, direct.layers, reverse.layers, strict=True):
                self.assertEqual((old.outgoing_flips, old.receiver_flips), (new.outgoing_flips, new.receiver_flips))
                flips += new.outgoing_flips + new.receiver_flips
                for family in ("outgoing", "receiving"):
                    np.testing.assert_array_equal(getattr(a.inertia, family), getattr(b.inertia, family))
                    np.testing.assert_array_equal(getattr(b.inertia, family), getattr(c.inertia, family))
        self.assertGreater(flips, 0)
        np.testing.assert_array_equal(direct.network.forward(inputs).scores,
                                      direct.network.forward(inputs, packed=True).scores)

    def test_runner_records_schedule_and_bit_telemetry(self):
        rng = np.random.default_rng(23)
        inputs = rng.integers(2, size=(9, 8), dtype=np.uint8)
        targets = np.arange(len(inputs))
        data = SimpleNamespace(train=inputs, targets=targets, validation=inputs, val_targets=targets,
                               metadata={}, order=lambda epoch: np.arange(len(inputs)))
        schedule = ThresholdSchedule(.5, 6, "linear", 2.)
        with TemporaryDirectory() as output, patch("experiments.train_icl.BATCH", 4), patch("builtins.print"):
            run(data, 0, 2, output, width=8, hidden_width=4, schedule=schedule,
                config=RefinementConfig(fully_inplace=True))
            report = json.loads((Path(output) / "metrics.json").read_text())
        first, last = report["history"]
        self.assertEqual(first["bit_thresholds"], [.5, 1.1])
        np.testing.assert_allclose(last["bit_thresholds"], [1.4, 2.])
        self.assertEqual(len(last["telemetry"]["head"]["readiness"]["receiving"]["quantiles"]), 7)
        self.assertIn("accuracy", report["best_validation"])
