from itertools import product
from random import Random
import unittest

from lrp.architecture import Model
from lrp.bitvectors import pack
from lrp.objectives import (
    classification_credit,
    classification_scores,
    evaluate_predictions,
    predict_classes,
)
from lrp.program import Program


def scalar_loss(votes, label, classes, k, objective, margin):
    """Direct definition. The oracle sums each class independently."""
    totals = [sum(votes[i * k:(i + 1) * k]) for i in range(classes)]
    if objective == "multiclass":
        rival = max(value for i, value in enumerate(totals) if i != label)
        return max(0, margin + rival - totals[label])
    agreements = [total if i == label else k - total for i, total in enumerate(totals)]
    return sum(max(0, margin - value) for value in agreements)


def external_model(classes, votes):
    size = classes * votes
    return Model(Program(size, (), tuple(range(size))), classes, votes)


class ClassificationTests(unittest.TestCase):
    def test_exhaustive_small_population_credit_matches_direct_intervention(self):
        # Includes ties for the maximum rival score, two-class cases,
        # even populations, and nontrivial robust-margin boundaries.
        for classes, k in ((2, 3), (3, 2), (3, 3)):
            all_rows = tuple(
                (votes, label)
                for votes in product((0, 1), repeat=classes * k)
                for label in range(classes)
            )
            model = external_model(classes, k)
            batch = len(all_rows)
            trace = tuple(pack(votes[i] for votes, _ in all_rows) for i in range(classes * k))
            labels = tuple(label for _, label in all_rows)
            scores = classification_scores(model, trace, batch)
            observed = sum(1 << row for row in range(batch) if row % 7)
            for objective in ("multiclass", "one_vs_all"):
                for margin in range(1, k + 1):
                    with self.subTest(classes=classes, votes=k, objective=objective, margin=margin):
                        targets, masks = classification_credit(
                            model, trace, labels, batch, objective=objective, margin=margin,
                            observation_mask=observed, scores=scores,
                        )
                        measured = evaluate_predictions(
                            scores, labels, votes_per_class=k, objective=objective,
                            margin=margin, observation_mask=observed,
                        )
                        expected_loss = 0
                        for row, (votes, label) in enumerate(all_rows):
                            if observed >> row & 1:
                                expected_loss += scalar_loss(votes, label, classes, k, objective, margin)
                            for member in range(classes * k):
                                show = masks[member] >> row & 1
                                sign = (1 if targets[member] >> row & 1 else -1) if show else 0
                                if observed >> row & 1:
                                    zero = votes[:member] + (0,) + votes[member + 1:]
                                    one = votes[:member] + (1,) + votes[member + 1:]
                                    want = (
                                        scalar_loss(zero, label, classes, k, objective, margin)
                                        - scalar_loss(one, label, classes, k, objective, margin)
                                    )
                                else:
                                    want = 0
                                self.assertEqual(sign, want)
                        self.assertEqual(measured.loss, expected_loss)

    def test_wide_populations_and_non_aligned_batches(self):
        rng = Random(637)
        k, batch = 260, 129
        model = external_model(2, k)
        trace = ((1 << batch) - 1,) * k + tuple(rng.getrandbits(batch) for _ in range(k))
        cols = classification_scores(model, trace, batch)
        self.assertEqual(cols[0], (k,) * batch)
        self.assertEqual(cols[1], tuple(sum(member >> i & 1 for member in trace[k:]) for i in range(batch)))

    def test_ties_decode_to_lowest_class_and_observation_masks_apply(self):
        scores = ((2, 0, 1), (2, 2, 1), (1, 2, 2))
        self.assertEqual(predict_classes(scores), (0, 1, 2))
        a = evaluate_predictions(scores, (0, 1, 1), votes_per_class=2, observation_mask=0b101)
        b = evaluate_predictions(scores, (0, 2, 1), votes_per_class=2, observation_mask=0b101)
        self.assertEqual(a, b)
        self.assertEqual(a.correct, 1)
        self.assertEqual(a.observed, 2)
        self.assertEqual(a.ties, 1)
        self.assertEqual(a.target_scores, (2, 1))
        self.assertEqual(a.competitor_scores, (2, 2))
        self.assertEqual(a.margins, (0, -1))
        self.assertEqual(a.confusion, ((1, 0, 0), (0, 0, 1), (0, 0, 0)))

    def test_default_margins_use_integer_roundup(self):
        model = external_model(2, 9)
        trace = (0,) * 18
        scores = classification_scores(model, trace, 1)
        for objective, expected in (("multiclass", 3), ("one_vs_all", 7)):
            with self.subTest(objective=objective):
                metrics = evaluate_predictions(scores, (1,), votes_per_class=9, objective=objective)
                self.assertEqual(metrics.loss, expected)
                self.assertEqual(
                    classification_credit(model, trace, (1,), 1, objective=objective),
                    classification_credit(model, trace, (1,), 1, objective=objective, margin=expected),
                )

    def test_invalid_dimensions_or_masks_are_rejected(self):
        model = external_model(2, 3)
        with self.assertRaises(ValueError):
            classification_scores(model, (0,) * 5, 3)
        with self.assertRaises(ValueError):
            classification_scores(model, (0,) * 5 + (8,), 3)
        with self.assertRaises(ValueError):
            classification_credit(model, (0,) * 6, (0,), 1, observation_mask=2)
        with self.assertRaises(ValueError):
            classification_credit(model, (0,) * 6, (2,), 1)
        with self.assertRaises(ValueError):
            classification_credit(model, (0,) * 6, (1,), 1, objective="unknown")
