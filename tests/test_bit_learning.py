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
from icl.bit_learning import DirectBitLearner, update_bits
from icl import ICLProgram
from icl.unary_count import UnaryCount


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
        bits = np.zeros((1, 2, 2), dtype=np.uint8)
        readiness = np.array([[[-.5, 0.], [0., 0.]]], dtype=np.float32)
        evidence = np.array([[[0., .6], [.85, 0.]]], dtype=np.float32)
        unchanged, readiness, flips = update_bits(bits, readiness, evidence, threshold=1., decay_factor=.5)
        self.assertIs(unchanged, bits)
        self.assertEqual(flips, 0)
        evidence = np.array([[[0., .25], [.05, 0.]]], dtype=np.float32)
        updated, readiness, flips = update_bits(bits, readiness, evidence, threshold=.5, decay_factor=.5)
        self.assertEqual(flips, 1)
        np.testing.assert_array_equal(updated, [[[0, 1], [0, 0]]])
        np.testing.assert_allclose(readiness, [[[-.125, 0.], [.475, 0.]]])

    def test_direct_optimizer_is_independent_of_update_order(self):
        rng = np.random.default_rng(17)
        network = ICLProgram.initialize(17, 4, 2, width=15, hidden_width=9)
        direct = DirectBitLearner(network)
        reverse = network
        readiness = list(direct.readiness)
        flips = 0
        for update in range(14):
            inputs = rng.integers(2, size=(24, 17), dtype=np.uint8)
            labels = rng.integers(4, size=len(inputs))
            targets = labels if update % 2 == 0 else .8 * np.eye(4)[labels] + .05
            trace = reverse.forward(inputs)
            evidence, _, _ = reverse.backward(trace, targets)
            mixers, tables = list(reverse.mixers), list(reverse.tables)
            for i in reversed(range(len(mixers))):
                out, rec = readiness[i]
                unary, receiver = evidence[i]
                if tables[i] is not None:
                    tables[i], rec, _ = update_bits(tables[i], rec, receiver, threshold=1., decay_factor=.99)
                bits, out, count = update_bits(mixers[i].bits, out, unary, threshold=1., decay_factor=.99)
                if count:
                    mixers[i] = UnaryCount(bits)
                readiness[i] = out, rec
            reverse = ICLProgram(tuple(mixers), tuple(tables))
            events, _, direct_trace, _ = direct.step(inputs, targets, threshold=1.)
            np.testing.assert_array_equal(trace.scores, direct_trace.scores)
            self.assertEqual(direct.network.payload(), reverse.payload())
            for event, a, b in zip(events, direct.readiness, readiness, strict=True):
                flips += event.outgoing_flips + event.receiver_flips
                for left, right in zip(a, b, strict=True):
                    np.testing.assert_array_equal(left, right)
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
            run(data, 0, 2, output, width=8, hidden_width=4, schedule=schedule)
            report = json.loads((Path(output) / "metrics.json").read_text())
        first, last = report["history"]
        self.assertEqual(first["bit_thresholds"], [.5, 1.1])
        np.testing.assert_allclose(last["bit_thresholds"], [1.4, 2.])
        self.assertEqual(len(last["telemetry"]["head"]["readiness"]["receiving"]["quantiles"]), 7)
        self.assertIn("accuracy", report["best_validation"])
