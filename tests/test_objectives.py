from random import Random
import unittest

from lrp.architecture import Model
from lrp.objectives import classification_scores, predict_classes
from lrp.program import Program


def external_model(classes, votes):
    size = classes * votes
    return Model(Program(size, (), tuple(range(size))), classes, votes)


class ClassificationTests(unittest.TestCase):
    def test_wide_populations_and_non_aligned_batches(self):
        rng = Random(637)
        k, batch = 260, 129
        model = external_model(2, k)
        trace = ((1 << batch) - 1,) * k + tuple(rng.getrandbits(batch) for _ in range(k))
        cols = classification_scores(model, trace, batch)
        self.assertEqual(cols[0], (k,) * batch)
        self.assertEqual(cols[1], tuple(sum(member >> i & 1 for member in trace[k:]) for i in range(batch)))

    def test_ties_decode_to_lowest_class(self):
        scores = ((2, 0, 1), (2, 2, 1), (1, 2, 2))
        self.assertEqual(predict_classes(scores), (0, 1, 2))

    def test_invalid_dimensions_or_masks_are_rejected(self):
        model = external_model(2, 3)
        with self.assertRaises(ValueError):
            classification_scores(model, (0,) * 5, 3)
        with self.assertRaises(ValueError):
            classification_scores(model, (0,) * 5 + (8,), 3)
        with self.assertRaises(ValueError):
            predict_classes(((0, 1),))
        with self.assertRaises(ValueError):
            predict_classes(((0, 1), (0,)))
