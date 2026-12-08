"""Independent receiver and checkpoint-replay checks for Step 12.5."""

from itertools import product
import unittest

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("frozen Step 12.5 assays require NumPy") from None

from experiments.step122_diagnostics import _apply, _edit
from experiments.step123_diagnostics import _adaptation_fingerprint
from experiments.step125_drift import decompose_counts, finite_step_assay, fixtures, history_assay
from experiments.step125_replay import FamilyProposal, ReplayPair, flip_mask, freeze_proposal
from lcl.adaptation import ScaledMoments
from lcl.architecture import build_programmable_classifier
from lcl.learner import ArrayTrainer


class Step125DriftTests(unittest.TestCase):
    def test_both_secant_orders_match_the_scalar_exhaustive_oracle(self):
        words = list(product((0, 1), repeat=3))
        old = np.repeat(np.asarray(words, dtype=np.uint8), len(words), axis=0)
        new = np.tile(np.asarray(words, dtype=np.uint8), (len(words), 1))
        addresses = list(product(range(3), repeat=2))
        counts, edited = (np.array(addresses)[:, index, None].repeat(len(old), axis=1) for index in (0, 1))
        measured = decompose_counts(old, new, counts, edited)
        for i, (s, target) in enumerate(addresses):
            for j, (base, revised) in enumerate(product(words, repeat=2)):
                expected = {
                    "count_first_alpha": (base[target] - base[s]) / (target - s) if target != s else 0.,
                    "count_first_lut": revised[target] - base[target],
                    "table_first_lut": revised[s] - base[s],
                    "table_first_alpha": (revised[target] - revised[s]) / (target - s) if target != s else 0.,
                    "delta_count": target - s,
                    "delta_branch": revised[target] - base[s],
                }
                for field, value in expected.items():
                    self.assertEqual(getattr(measured, field)[i, j], value, (s, target, base, revised, field))
        parity = fixtures()["parity"]
        self.assertEqual(parity["isolated_output_change_each"], 1)
        self.assertEqual(parity["joint_secant"], 0)
        self.assertEqual(parity["inclusion_effect_each_with_other_edit"], -1)

    def setUp(self):
        model = build_programmable_classifier(6, (6, 3, 3, 3), 3, 14, connectivity="coupling",
                                              receiving_init="random")
        self.trainer = ArrayTrainer(model, objective="count", backward="additive",
                                    policy="statistical", threshold=2.)
        words = ((np.arange(64)[:, None] >> np.arange(6)) & 1).astype(np.uint8)
        labels = np.arange(64) % 3
        self.fitting, self.separate = (words[::2], labels[::2]), (words[1::2], labels[1::2])
        self.pair = ReplayPair(self.trainer, self.fitting, self.separate)

    def fingerprint(self):
        return self.trainer.snapshot(), _adaptation_fingerprint(self.trainer)

    def test_real_coupling_inclusion_matches_direct_integer_score_objectives(self):
        before = self.fingerprint()
        trainer, pair = self.trainer, self.pair
        shapes = {name: family.bits.shape for name, family in freeze_proposal(trainer, self.fitting).items()}
        masks = {name: flip_mask(shapes[name], index) for name, index in
                 (("bank0.mixer", 3), ("bank1.mixer", 1), ("bank1.receiving", 2),
                  ("bank2.receiving", 1), ("head", 11))}
        result = finite_step_assay(trainer, pair, masks)
        self.assertEqual(len(result["sampled_edits"]), 4)
        executable = (tuple(trainer.banks), trainer.head_bits)
        for split, (inputs, labels) in pair.splits.items():
            rows = np.arange(len(labels))

            def objective(candidate):
                scores = _apply(trainer, inputs, _edit(executable, candidate)).head.scores.astype(np.float64)
                return np.log((1 + scores[rows, labels]) / (scores.shape[1] + scores.sum(axis=1))).mean()

            baseline, revision = objective({}), objective(masks)
            self.assertAlmostEqual(result["full_effect"][split]["gain"], revision - baseline, places=14)
            self.assertTrue(any(row["count_change_fraction"] for row in result["by_split_and_bank"][split]))
            for row in result["sampled_edits"]:
                name = row["family"]
                removed = {**masks, name: masks[name] ^ flip_mask(shapes[name], row["flat_index"])}
                self.assertAlmostEqual(row[split]["inclusion_gain_with_other_edits"],
                                       revision - objective(removed), places=14)
                self.assertAlmostEqual(row[split]["isolated_gain"], objective({name: masks[name]}) - baseline,
                                       places=14)
            for bank in result["by_split_and_bank"][split]:
                first, second = bank["count_first"], bank["table_first"]
                self.assertAlmostEqual(first["all_count_wish_weighted"] + first["receiving_wish_weighted"],
                                       second["all_count_wish_weighted"] + second["receiving_wish_weighted"],
                                       places=11)
        self.assertEqual(self.fingerprint(), before)

    def test_frozen_history_classifies_each_gating_case_and_reads_real_commit_ages(self):
        before = self.fingerprint()
        bits = self.trainer.head_bits

        def moments(signed, squared):
            m = np.zeros_like(bits, dtype=np.float32)
            q = np.ones_like(m)
            m.flat[:6], q.flat[:6] = signed, squared
            return ScaledMoments(m, q, np.zeros_like(bits, dtype=np.int16))

        old = moments([4, 4, -4, 0, 0, 4], [1, 1, 1, 4, 1, 1])
        current = moments([3, 1, 3, 3, 1, -1], [1, 1, 1, 1, 1, 1])
        eligible = np.zeros_like(bits, dtype=bool)
        eligible.flat[:2] = True
        ages = np.zeros_like(bits, dtype=np.int32)
        ages.flat[:2] = [80, 100]
        family = FamilyProposal(bits, current, old, old.merged(current), eligible)
        report = history_assay(self.trainer, {"head": family}, (), self.pair, last_accepted={"head": ages},
                               completed_examples=100, prior_trainer=self.trainer, prior_pair=self.pair)
        rows = {(row["cohort"], row["flat_index"]): row for row in report["sampled_entries"]}
        for i, group in enumerate(("retained_and_recent", "retained_only", "recent_only_negative_history",
                                  "recent_only_without_negative_history", "positive_current_neither",
                                  "historical_support_current_gate_closed")):
            self.assertEqual(report["counts_by_family"]["head"][group], 1)
            observed = rows[(group, i)]
            self.assertEqual(observed["fitting"], observed["prior_fitting"])
            self.assertEqual(observed["separate"], observed["prior_separate"])
            self.assertEqual(observed["examples_since_last_commit"], (20, 0, None, None, None, None)[i])
            self.assertEqual(observed["never_committed"], i >= 2)
        self.assertEqual(report["counts_by_family"]["head"]["committed_on_previous_update"], 1)
        self.assertEqual(self.fingerprint(), before)


if __name__ == "__main__":
    unittest.main()
