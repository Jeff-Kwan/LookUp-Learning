"""Checkpoint continuation across a deterministic training boundary."""

from dataclasses import replace
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("training checkpoint checks require NumPy") from None

from experiments.epoch_data import PreparedEpochs
from experiments.train_lcl import Configuration, train
from experiments.training_checkpoint import load_training_checkpoint
from lcl.kernels import pack_columns


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(121)
        batches = tuple(
            (pack_columns(rng.integers(0, 2, (49, 784), dtype=np.uint8)),
             bytes(rng.integers(0, 10, 49, dtype=np.uint8)))
            for _ in range(3)
        )
        self.all_data = PreparedEpochs((batches[:2], batches[1:]), batches[:1], {"order_seeds": [4201, 4202]})
        self.first = replace(self.all_data, train=self.all_data.train[:1], metadata={"order_seeds": [4201]})

    def test_resumption_recreates_executable_pressure_and_moments(self):
        for statistical in (False, True):
            with self.subTest(statistical=statistical), TemporaryDirectory() as directory:
                base = Path(directory)
                uninterrupted, resumed = base / "direct.json.gz", base / "resumed.json.gz"
                config = Configuration(width=8, depth=2, initialization="identity", statistical_receiving=statistical)
                train(config, self.all_data, uninterrupted)
                train(config, self.first, resumed)
                first = load_training_checkpoint(resumed)
                self.assertEqual(first.completed_epochs, 1)
                self.assertEqual(first.activation_states is not None, statistical)
                if statistical:
                    self.assertTrue(any(state.squared.any() for state in first.activation_states))
                train(config, self.all_data, resumed, resume=True)
                expected, actual = load_training_checkpoint(uninterrupted), load_training_checkpoint(resumed)
                self.assertEqual(actual.completed_epochs, 2)
                self.assertEqual(actual.model, expected.model)
                self.assertEqual(actual.state, expected.state)
                self.assertEqual(actual.history[-1]["validation"], expected.history[-1]["validation"])
                if statistical:
                    self.assertEqual([x.to_payload() for x in actual.activation_states],
                                     [x.to_payload() for x in expected.activation_states])

    def test_archived_pressure_units_are_rejected(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.json.gz"
            with gzip.open(path, "wt", encoding="utf-8") as stream:
                json.dump({"format": "lrp-training-checkpoint-float32-v1"}, stream)
            with self.assertRaisesRegex(ValueError, "Unsupported training checkpoint format"):
                load_training_checkpoint(path)

    def test_invalid_second_moment_and_data_order_are_rejected(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "statistical.json.gz"
            train(Configuration(width=8, statistical_receiving=True), self.first, path)
            with self.assertRaisesRegex(ValueError, "completed epoch orders"):
                load_training_checkpoint(path, dataset={"order_seeds": [4202]})
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                document = json.load(stream)
            document["activation_states"][0]["squared"][0][0] = -1
            with gzip.open(path, "wt", encoding="utf-8") as stream:
                json.dump(document, stream)
            with self.assertRaisesRegex(ValueError, "nonnegative second moments"):
                load_training_checkpoint(path)
