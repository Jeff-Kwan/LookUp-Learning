"""Packed class-score count and deterministic prediction checks."""

import unittest

from lcl import build_programmable_classifier, forward, pack
from lcl.objectives import classification_scores, predict_classes


class ScoreTests(unittest.TestCase):
    def test_class_counts_match_scalar_projection(self):
        model = build_programmable_classifier(3, (4,), 2, 50)
        inputs = ((0, 0, 1), (1, 1, 1), (0, 1, 0), (1, 0, 1))
        trace = forward(model.program, [pack(column) for column in zip(*inputs)], len(inputs))
        expected = tuple(tuple(sum(trace[index] >> row & 1 for index in group) for row in range(len(inputs)))
                         for group in model.populations)
        actual = classification_scores(model, trace, len(inputs))
        self.assertEqual(actual, expected)
        self.assertEqual(predict_classes(actual), tuple(int(ones > zeros) for zeros, ones in zip(*expected)))

    def test_invalid_count_geometry_is_rejected(self):
        with self.assertRaises(ValueError):
            predict_classes(((1, 0), (1,)))
