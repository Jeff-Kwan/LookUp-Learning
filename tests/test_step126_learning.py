"""Regression checks for soft observations and the synthetic learning schedule."""

import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    from experiments.step122_checkpoint import load_checkpoint
    from experiments.step123_equivalence import _same
    from experiments.step126_learning import (
        Condition, evaluate, losses, partition, run, schedule, trainer_for,
    )
    from experiments.step126_tasks import initial_model, tasks
    from lcl.adaptation import output_moments
    from lcl.behavior import cross_entropy


@unittest.skipIf(np is None, "NumPy is required")
class SyntheticLearningTests(unittest.TestCase):
    def test_teacher_behaviour_and_class_major_head_prefixes(self):
        for task in tasks().values():
            if task.teacher is not None:
                scores = trainer_for(task.teacher).forward(task.inputs).head.scores
                self.assertEqual(evaluate(scores, task.targets)["accuracy"], 1.0)
            small = trainer_for(initial_model(task, 8, 42))
            large = trainer_for(initial_model(task, 128, 42))
            np.testing.assert_array_equal(small.banks[0].mixer, large.banks[0].mixer[:8])
            np.testing.assert_array_equal(small.head_bits.reshape(2, 8, 2),
                                          large.head_bits.reshape(2, 128, 2)[:, :8])

    def test_exact_example_counts_and_disjoint_observation_codes(self):
        for name in ("teacher", "triangle"):
            task = tasks()[name]
            for exposure in (1, 12):
                full, = schedule(task, "full", exposure)
                seen = np.concatenate(schedule(task, "stochastic", exposure))
                np.testing.assert_array_equal(np.sort(seen), full)
                seen = np.concatenate(schedule(task, "incomplete", exposure))
                observed, unobserved = partition(task, "incomplete")
                np.testing.assert_array_equal(np.sort(seen), np.repeat(observed, 2))
                self.assertEqual(len(observed), len(unobserved))
                self.assertFalse({tuple(row) for row in task.inputs[observed]}
                                 & {tuple(row) for row in task.inputs[unobserved]})

    def test_soft_interventions_accumulate_one_complete_squared_gain(self):
        task = tasks()["triangle"]
        sample = np.array([7, 18, 53])
        x, q = task.inputs[sample], task.targets[sample]
        trainer = trainer_for(initial_model(task, 8, 42))
        trace = trainer.forward(x)
        old = losses(trace.head.scores, q)
        direct = trainer.head.direct(trace.head, q, "count")
        np.testing.assert_allclose(cross_entropy(trace.head.scores, q, "count"), old, atol=8e-8)
        moments = output_moments(trace.head, direct)
        for row, bits in enumerate(trainer.head_bits):
            for bit, value in enumerate(bits):
                proposal = trainer.head_bits.copy()
                proposal[row, bit] ^= 1
                after = trainer.forward(x, head_bits=proposal)
                gain = (old - losses(after.head.scores, q)) * (1 - 2 * int(value))
                exponent = int(moments.exponent[row, bit])
                signed = np.ldexp(np.float64(moments.signed[row, bit]), exponent)
                squared = np.ldexp(np.float64(moments.squared[row, bit]), 2 * exponent)
                self.assertAlmostEqual(signed, gain.sum(), delta=1e-7)
                self.assertAlmostEqual(squared, np.square(gain).sum(), delta=3e-8)

    def test_exact_soft_checkpoint_continuation(self):
        case = Condition("triangle", width=8, regime="stochastic")
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            run(case, 2, root / "partial", quiet=True)
            a = run(case, 5, root / "partial", resume=True, quiet=True)
            b = run(case, 5, root / "fresh", quiet=True)
            first, second = [load_checkpoint(row["checkpoint"]) for row in (a, b)]
            self.assertEqual(first.model, second.model)
            self.assertEqual(first.state, second.state)
            self.assertTrue(_same(first.adaptation, second.adaptation))
            for lhs, rhs in zip(first.history, second.history, strict=True):
                self.assertEqual(lhs["full"], rhs["full"])
                self.assertEqual(
                    [x["committed_mask_sha256"] for x in lhs["trajectory"]],
                    [x["committed_mask_sha256"] for x in rhs["trajectory"]],
                )


if __name__ == "__main__":
    unittest.main()
