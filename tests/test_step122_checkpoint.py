"""Global stochastic state and numerical exponents survive a training restart."""

from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("Step 12.2 training checks require NumPy") from None

from experiments.step122_checkpoint import load_checkpoint, save_checkpoint
from experiments.step122_learning import Condition, trainer_for
from lcl.architecture import build_programmable_classifier


class StatisticalCheckpointTests(unittest.TestCase):
    def test_native_moments_and_uniform_rng_resume_exactly(self):
        config = Condition("test", depth=2, width=8)
        rng = np.random.default_rng(121)
        batches = [(rng.integers(0, 2, (48, 12), dtype=np.uint8),
                    rng.integers(0, 3, 48, dtype=np.intp)) for _ in range(4)]
        model = build_programmable_classifier(12, (8, 8), 3, 42, initialization="identity")
        expected = trainer_for(config, model)
        for batch in batches[:2]:
            expected.step(batch)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "test.npz"
            dataset = {"order_seeds": [4201]}
            save_checkpoint(path, expected, asdict(config), dataset, {}, [{"epoch": 1}])
            saved = load_checkpoint(path, configuration=asdict(config), dataset=dataset)
            with self.assertRaisesRegex(ValueError, "completed orders"):
                load_checkpoint(path, dataset={"order_seeds": [4202]})
        actual = trainer_for(config, saved.model, state=saved.state, adaptation=saved.adaptation)
        for batch in batches[2:]:
            ref, replay = expected.step(batch), actual.step(batch)
            self.assertEqual(ref.entries.keys(), replay.entries.keys())
            for key in ref.entries:
                a, b = ref.entries[key], replay.entries[key]
                np.testing.assert_array_equal(a.eligible, b.eligible)
                np.testing.assert_array_equal(a.accepted, b.accepted)
                for field in ("signed", "squared", "exponent"):
                    np.testing.assert_array_equal(getattr(a.moments, field), getattr(b.moments, field))
        self.assertEqual(expected.snapshot(), actual.snapshot())
        self.assertEqual(expected.adaptation.to_payload(), actual.adaptation.to_payload())
