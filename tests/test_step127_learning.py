"""Check the synthetic Step 12.7 runner's continued study state."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

try:
    import numpy
except ModuleNotFoundError:
    numpy = None

if numpy is not None:
    from experiments.step122_checkpoint import load_checkpoint
    from experiments.step123_equivalence import _same
    from experiments.step127_learning import Condition, run


@unittest.skipUnless(numpy is not None, "NumPy is required for learning checks")
class Step127RunnerTests(unittest.TestCase):

    def test_resume_behavioral_state_and_exposure_schedule(self):
        condition = Condition("runner", "teacher", 8, 42, mode="module", history="behavior", regime="incomplete")
        with TemporaryDirectory() as directory:
            root = Path(directory)
            direct = run(condition, 4, root, root / "direct")
            run(condition, 2, root, root / "resumed")
            resumed = run(condition, 4, root, root / "resumed", resume=True)
            left, right = (load_checkpoint(item["checkpoint"]) for item in (direct, resumed))
            self.assertEqual(left.model, right.model)
            self.assertEqual(left.state, right.state)
            self.assertTrue(_same(left.adaptation, right.adaptation))
            self.assertIn("step127_behavior", right.adaptation)
            for a, b in zip(left.history, right.history, strict=True):
                self.assertEqual(a["full"], b["full"])
                self.assertEqual(a["unobserved"], b["unobserved"])
                for first, second in zip(a["trajectory"], b["trajectory"], strict=True):
                    for key in ("accepted_keys", "program_sha256", "objective_evaluations_total", "withheld_gain"):
                        self.assertEqual(first[key], second[key])
            self.assertEqual(right.history[-1]["examples"], 256)
            self.assertEqual(right.history[-1]["updates"], 16)
