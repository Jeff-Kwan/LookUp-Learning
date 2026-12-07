import unittest

from lrp import Cell, Program, batch_mask, pack, truth_table_inputs
from lrp.margin import margin_supervision, margin_thresholds, score_margin
from lrp.overparameterization import expand_program


def scalar_loss(votes, target, margin):
    correct = sum(vote == target for vote in votes)
    if margin is None:
        return int(correct < len(votes) // 2 + 1)
    return max(0, margin - correct)


class MarginTests(unittest.TestCase):
    def test_exhaustive_scoring_and_direct_credit(self):
        base = Program(1, (Cell(0, (0, 0, 0)), Cell(0, (0, 0, 0))), (1, 2))
        for k in (1, 3, 5, 9):
            size = 1 << k
            full = batch_mask(size)
            columns = truth_table_inputs(k)
            trace = (0, *columns, *(full ^ column for column in columns))
            arch = expand_program(base, k, aggregation="flat")
            masks = (
                pack(j % 3 != 0 for j in range(size)),
                pack(j % 3 != 1 for j in range(size)),
            )
            targets = (
                pack(j % 7 < 3 for j in range(size)),
                pack(j % 5 < 2 for j in range(size)),
            )
            rows = [
                [
                    (tuple(((column >> j) & 1) ^ output for column in columns),
                     (target >> j) & 1, (mask >> j) & 1)
                    for j in range(size)
                ]
                for output, (target, mask) in enumerate(zip(targets, masks, strict=True))
            ]
            for margin in (None, *range(1, k + 1)):
                with self.subTest(k=k, margin=margin):
                    score = score_margin(arch, trace, targets, size, masks, margin=margin)
                    expected = {
                        m: sum(
                            scalar_loss(votes, target, m)
                            for group in rows for votes, target, observed in group if observed
                        )
                        for m in (None, margin, k)
                    }
                    self.assertEqual(score.hard_loss, expected[None])
                    self.assertEqual(score.objective_loss, expected[margin])
                    self.assertEqual(score.population_loss, expected[k])
                    self.assertEqual(sum(score.correct_vote_histogram), sum(mask.bit_count() for mask in masks))
                    self.assertEqual(score.loss_for(margin), expected[margin])
                    self.assertEqual(
                        score.predictions,
                        tuple(pack(sum(votes) > k // 2 for votes, _, _ in group) for group in rows),
                    )
                    expected_credit = []
                    for group in rows:
                        for member in range(k):
                            active = []
                            for votes, target, observed in group:
                                forced_zero = (*votes[:member], 0, *votes[member + 1:])
                                forced_one = (*votes[:member], 1, *votes[member + 1:])
                                delta = scalar_loss(forced_zero, target, margin) - scalar_loss(forced_one, target, margin)
                                if observed:
                                    self.assertIn(delta, (0, 2 * target - 1))
                                active.append(observed and delta != 0)
                            expected_credit.append(pack(active))
                    actual_targets, actual_masks = margin_supervision(
                        arch, trace, targets, size, masks, margin=margin, counts=score.counts
                    )
                    self.assertEqual(actual_targets, tuple(t for t in targets for _ in range(k)))
                    self.assertEqual(actual_masks, tuple(expected_credit))

    def test_hard_and_full_margin_match_step_four_supervision(self):
        base = Program(1, (Cell(0, (0, 0, 0)),), (1,))
        k = 9
        size = 1 << k
        trace = (0, *truth_table_inputs(k))
        observed = pack(j % 7 == 2 for j in range(size))
        target = pack(j % 3 == 0 for j in range(size))
        flat = expand_program(base, k, aggregation="flat")
        population = expand_program(base, k, aggregation="population")
        self.assertEqual(
            margin_supervision(flat, trace, (target,), size, observed),
            flat.supervision(trace, (target,), size, observed),
        )
        self.assertEqual(
            margin_supervision(flat, trace, (target,), size, observed, margin=k),
            population.supervision(trace, (target,), size, observed),
        )
        self.assertEqual(
            margin_supervision(population, trace, (target,), size, observed),
            flat.supervision(trace, (target,), size, observed),
        )

    def test_heldout_labels_leave_scores_and_observed_preferences_unchanged(self):
        base = Program(1, (Cell(0, (0, 0, 0)),), (1,))
        arch = expand_program(base, 5, aggregation="flat")
        size = 1 << 5
        trace = (0, *truth_table_inputs(5))
        observed = pack(j % 2 == 0 for j in range(size))
        labels = (0, batch_mask(size) ^ observed)
        for margin in (None, *margin_thresholds(5)):
            pair = [
                score_margin(arch, trace, (target,), size, observed, margin=margin)
                for target in labels
            ]
            self.assertEqual(pair[0], pair[1])
            wishes = [
                margin_supervision(arch, trace, (target,), size, observed, margin=margin)
                for target in labels
            ]
            self.assertEqual(wishes[0][1], wishes[1][1])
            self.assertEqual(
                tuple(target & mask for target, mask in zip(*wishes[0], strict=True)),
                tuple(target & mask for target, mask in zip(*wishes[1], strict=True)),
            )

    def test_thresholds_and_validation(self):
        self.assertEqual(margin_thresholds(1), (1,))
        self.assertEqual(margin_thresholds(3), (2, 3))
        self.assertEqual(margin_thresholds(9), (5, 7, 9))
        with self.assertRaises(ValueError):
            margin_thresholds(4)
        base = Program(1, (Cell(0, (0, 0, 0)),), (1,))
        arch = expand_program(base, 3, aggregation="flat")
        trace = (0,) * 4
        for operation in (score_margin, margin_supervision):
            with self.assertRaisesRegex(ValueError, "margin"):
                operation(arch, trace, (0,), 1, margin=4)
            with self.assertRaisesRegex(ValueError, "observation masks"):
                operation(arch, trace, (0,), 1, (1, 0))
            with self.assertRaisesRegex(ValueError, "observation[ _]mask"):
                operation(arch, trace, (0,), 1, 2)
            with self.assertRaisesRegex(ValueError, "trace"):
                operation(arch, (0,), (0,), 1)
            repeated = expand_program(Program(1, (), (0,)), 3, aggregation="flat")
            with self.assertRaisesRegex(ValueError, "distinct"):
                operation(repeated, (0,), (0,), 1)
            tree = expand_program(base, 3, aggregation="tree")
            with self.assertRaisesRegex(ValueError, "flat"):
                operation(tree, (0,) * 5, (0,), 1)
