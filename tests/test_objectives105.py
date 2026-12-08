from decimal import Decimal, ROUND_HALF_UP, localcontext
from math import nextafter
from random import Random
import unittest

from lrp.architecture import Model
from lrp.bitvectors import batch_mask, pack
from lrp.graded_credit import weight_at
from lrp.objectives import classification_credit, classification_scores
from lrp.objectives105 import (
    BETA,
    common_scores,
    direct_supervision,
    objective_losses,
    pack_direct_weights,
    quantize_credit,
    vote_credit_cases,
)
from lrp.program import Program


def independent_loss(scores, label, objective, margin=32):
    this_score = scores[label]
    if objective == "cross_entropy":
        with localcontext() as context:
            context.prec = 70
            denominator = sum((Decimal(value) / 32).exp() for value in scores)
            return denominator.ln() * 32 - this_score
    rivals = [value for index, value in enumerate(scores) if label != index]
    if objective == "multiclass":
        return Decimal(max(0, margin + max(rivals) - this_score))
    return Decimal(sum(max(0, margin + rival - this_score) for rival in rivals)) / len(rivals)


def independent_credit(scores, label, index, current, objective, margin=32):
    with localcontext() as context:
        context.prec = 70
        zero = list(scores)
        zero[index] -= current
        one = zero.copy()
        one[index] += 1
        return independent_loss(zero, label, objective, margin) - independent_loss(one, label, objective, margin)


def packed_model(score_rows, votes=128):
    classes = len(score_rows[0])
    count = classes * votes
    model = Model(Program(count, (), tuple(range(count))), classes, votes)
    trace = tuple(pack(int(vote < row[k]) for row in score_rows)
                  for k in range(classes) for vote in range(votes))
    return model, trace


class GradedClassificationTests(unittest.TestCase):
    def test_exact_finite_ce_under_multiple_score_geometries(self):
        rng = Random(105)
        scenarios = (
            (0,) * 10, (64,) * 10, (128, *([0] * 9)), (*([128] * 3), 1, *([0] * 6)),
            (41, 68, 68, 2, 3, 31, 62, 68, 62, 40),
            (91, 68, 68, 2, 3, 31, 62, 68, 62, 40),
            (128, 5, 10, 30, 6, 33, 45, 73, 66, 121),
            (4096, *([0] * 9)),
            *(tuple(rng.randrange(129) for _ in range(10)) for _ in range(5)),
        )
        for index, scores in enumerate(scenarios):
            label = index % len(scores)
            pairs = vote_credit_cases(scores, label, objective="cross_entropy")
            for k, pair in enumerate(pairs):
                for current, credit in enumerate(pair):
                    with self.subTest(scores=scores, label=label, k=k, current=current):
                        reference = float(independent_credit(scores, label, k, current, "cross_entropy"))
                        self.assertAlmostEqual(credit, reference, places=13)
                        if abs(reference) > 1e-30:
                            self.assertAlmostEqual(credit / reference, 1.0, places=12)
                        self.assertGreaterEqual(credit, -1)
                        self.assertLessEqual(credit, 1)

    def test_tied_finite_credit_is_not_gradient_or_zero_sum(self):
        equal = (32,) * 10
        ce = vote_credit_cases(equal, 0, objective="cross_entropy")
        hinge = vote_credit_cases(equal, 0, objective="multiclass")
        all_rival = vote_credit_cases(equal, 0, objective="all_rival")
        self.assertEqual(hinge[0], (1, 1))
        self.assertEqual(hinge[1:], ((-1, 0),) * 9)
        self.assertAlmostEqual(all_rival[1][1], -1 / 9)
        self.assertGreater(ce[0][1], 0.9)
        self.assertLess(ce[0][0], 0.9)
        self.assertLess(sum(a for a, b in ce), -0.01)
        self.assertGreater(sum(b for a, b in ce), 0.01)

    def test_shared_cases_equal_per_vote_interventions_and_masks_preserve_mass(self):
        rows = (
            (64, 64, 64, 64), (128, 0, 128, 128), (11, 42, 42, 42),
            (128, 0, 0, 0), (32, 62, 12, 62), (30, 62, 12, 62), (120, 5, 6, 7),
        )
        labels = (0, 0, 1, 1, 2, 0, 0)
        model, trace = packed_model(rows)
        scores = classification_scores(model, trace, len(labels))
        observed = 0b1101111
        for objective in ("cross_entropy", "multiclass", "all_rival"):
            actual, masses = direct_supervision(
                model, trace, labels, len(labels), objective=objective,
                scores=scores, observation_mask=observed,
            )
            expected = tuple(tuple(tuple(
                independent_credit(row_scores, label, k, current, objective) for current in (0, 1)
            ) for k in range(model.classes)) for row_scores, label in zip(rows, labels, strict=True))
            for signal, weight in enumerate(actual):
                k = signal // model.votes_per_class
                for row in range(len(labels)):
                    current = (trace[signal] >> row) & 1
                    amount = expected[row][k][current]
                    reference = int((amount * 16).to_integral_value(rounding=ROUND_HALF_UP))
                    if observed >> row & 1:
                        self.assertEqual(weight_at(weight, row), reference)
                        self.assertEqual((masses[signal] >> row) & 1, bool(amount))
                    else:
                        self.assertEqual(weight_at(weight, row), 0)
                        self.assertEqual((masses[signal] >> row) & 1, 0)

        actual, masses = direct_supervision(model, trace, labels, len(labels), objective="cross_entropy")
        self.assertEqual(weight_at(actual[128], 1), 0)
        self.assertTrue(masses[128] & 0b10)
        self.assertEqual(masses, (batch_mask(len(labels)),) * len(actual))

    def test_hinge_matches_legacy_for_all_masked_rows(self):
        rows = ((14, 19, 15), (12, 12, 9), (64, 32, 0), (32, 0, 0), (0, 0, 0))
        labels = (0, 2, 0, 0, 2)
        model, trace = packed_model(rows)
        target, mask = classification_credit(
            model, trace, labels, len(labels), objective="multiclass",
            margin=32, observation_mask=0b11101,
        )
        weights, masses = direct_supervision(
            model, trace, labels, len(labels), objective="multiclass",
            margin=32, observation_mask=0b11101,
        )
        self.assertEqual(mask, masses)
        for weight, o, m in zip(weights, target, mask, strict=True):
            case = tuple(((16 if o >> row & 1 else -16) if m >> row & 1 else 0)
                         for row in range(len(labels)))
            self.assertEqual(weight, pack_direct_weights(case))

    def test_quantization_uses_half_away_without_losing_values_adjacent_to_ties(self):
        for encoded in range(16):
            tied = (encoded + 0.5) / 16
            below = nextafter(tied, 0)
            above = nextafter(tied, 1)
            self.assertEqual(quantize_credit(tied), encoded + 1)
            self.assertEqual(quantize_credit(-tied), -encoded - 1)
            self.assertEqual(quantize_credit(below), encoded)
            self.assertEqual(quantize_credit(-below), -encoded)
            self.assertEqual(quantize_credit(above), encoded + 1)
        self.assertEqual(quantize_credit(1), 16)
        self.assertEqual(quantize_credit(-1), -16)
        for invalid in (1.01, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                quantize_credit(invalid)

    def test_common_objective_scores_use_the_same_units_as_row_loss(self):
        rows = ((64, 64, 64), (128, 0, 128), (11, 17, 42), (128, 0, 0))
        labels = (0, 0, 1, 1)
        scores = tuple(zip(*rows, strict=True))
        common = common_scores(scores, labels)
        for objective, name in (("cross_entropy", "scaled_cross_entropy"),
                                ("multiclass", "max_hinge"), ("all_rival", "all_rival_hinge")):
            expected = [float(independent_loss(row, label, objective))
                        for row, label in zip(rows, labels, strict=True)]
            actual = objective_losses(scores, labels, objective=objective)
            for a, b in zip(actual, expected, strict=True):
                self.assertAlmostEqual(a, b)
            self.assertAlmostEqual(common[name], sum(actual))
        self.assertAlmostEqual(common["cross_entropy"], BETA * common["scaled_cross_entropy"])
        variance = sum(sum((value - sum(row) / 3) ** 2 for value in row) / 3 for row in rows)
        self.assertAlmostEqual(common["score_variance"], variance)

    def test_statistics_of_encoded_zero_use_the_exact_mass_mask(self):
        labels = (0, 0)
        model, trace = packed_model(((128, 0, 0, 0), (0, 128, 128, 128)))
        diagnostics = {}
        weights, masses = direct_supervision(
            model, trace, labels, len(labels), objective="cross_entropy", diagnostics=diagnostics,
        )
        for role, selected in (("correct_class", range(128)), ("rival_class", range(128, 512))):
            stats = diagnostics["by_role"][role]
            direct = [weight_at(weights[i], row) for i in selected for row in range(2)]
            self.assertEqual(stats["votes"], len(direct))
            self.assertEqual(stats["nonzero_direct_credit"], len(direct))
            self.assertEqual(stats["nonzero_rounded_to_zero"], direct.count(0))
        self.assertTrue(all(mass == 0b11 for mass in masses))
