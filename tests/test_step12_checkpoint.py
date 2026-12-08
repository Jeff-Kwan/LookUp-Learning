"""Statistical receiving memory survives both epoch-one exports and continuation."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("the programmable learner requires NumPy") from None

from experiments.epoch_data import PreparedEpochs
from experiments.step12_learning import Condition, run
from experiments.training_checkpoint import load_training_checkpoint

from lrp.learner import prepare_batch
from lrp.kernels import pack_columns


class ProgrammableCheckpointTests(unittest.TestCase):
    def test_first_epoch_export_preserves_optimizer_memory_and_final_state(self):
        rng = np.random.default_rng(42)
        batches = tuple((pack_columns(rng.integers(0, 2, size=(24, 784), dtype=np.uint8)),
                         bytes(rng.integers(0, 10, size=24, dtype=np.uint8))) for _ in range(3))
        for batch in batches:
            self.assertEqual(prepare_batch(batch)[0].shape, (24, 784))
        data = PreparedEpochs((batches[:2], batches[1:]), batches[:1],
                              {"order_seeds": [4201, 4202], "train_order_sha256": ["first", "second"]})
        condition = Condition("checkpoint-test", width=8, activation_policy="statistical")
        stem = condition.name + ".json.gz"
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)
            run(condition, data, root / "continuous.json", checkpoint_dir=root / "continuous",
                resume=False, save_first=root / "resume", record_proposals=False)
            first = load_training_checkpoint(root / "resume" / stem)
            self.assertEqual(first.completed_epochs, 1)
            self.assertTrue(any(any(row) for row in first.optimizer_memory["receiving_luts"][0]["squared"]))
            run(condition, data, root / "resumed.json", checkpoint_dir=root / "resume",
                resume=True, save_first=None, record_proposals=False)
            continuous = load_training_checkpoint(root / "continuous" / stem)
            resumed = load_training_checkpoint(root / "resume" / stem)
        self.assertEqual(continuous.model, resumed.model)
        self.assertEqual(continuous.state, resumed.state)
        self.assertEqual(continuous.optimizer_memory, resumed.optimizer_memory)
        self.assertEqual(continuous.history[-1]["entry_observations"], resumed.history[-1]["entry_observations"])


if __name__ == "__main__":
    unittest.main()
