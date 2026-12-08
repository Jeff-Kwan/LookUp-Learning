import unittest

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("NumPy is optional") from None

from lrp.standard107 import build_learner


class StandardLearnerTests(unittest.TestCase):
    def test_default_uses_selected_unquantized_greedy_stack(self):
        learner = build_learner(input_bits=8, width=4, classes=2, votes_per_class=4)
        self.assertEqual(learner.dtype, np.float32)
        self.assertEqual((learner.threshold, learner.backward, learner.allocation, learner.pressure_policy),
                         (32, "bounded", "greedy", "original"))
        self.assertIsNone(learner.banks[0].activation_pressure)
        rows = np.asarray([[0, 1] * 4, [1, 0] * 4], dtype=np.uint8)
        result = learner.step((rows, np.asarray([0, 1])))
        self.assertTrue(all(q.dtype == np.float32 for q in result.fitting))
        self.assertEqual(learner.head_pressure.dtype, np.float32)

    def test_additional_banks_start_as_explicit_xor_identity(self):
        shallow = build_learner(input_bits=8, width=4, classes=2, votes_per_class=4, seed=8)
        deep = build_learner(input_bits=8, width=4, depth=4, classes=2, votes_per_class=4, seed=8)
        rows = np.asarray([[0, 1] * 4, [1, 0] * 4], dtype=np.uint8)
        before = deep.forward(rows)
        for bank in before.banks[1:]:
            self.assertFalse(bank.outputs.any())
        np.testing.assert_array_equal(before.head.scores, shallow.forward(rows).head.scores)
