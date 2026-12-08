"""Integrated graded supervision, adaptation, and epoch continuations."""

from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest

from experiments.training_checkpoint import load_training_checkpoint, save_training_checkpoint
from lrp.dense_architecture import build_dense_classifier
from lrp.dense_diagnostics import dense_update_probe
from lrp.diagnostics105 import count_correction_targets, mixer_probe, offset_displacement, score_update
from lrp.objectives import classification_scores
from lrp.objectives105 import common_scores
from lrp.optimization import initialize_state
from lrp.program import forward
from lrp.training import evaluate, train_batch, train_one_epoch


class GradedLearningIntegrationTests(unittest.TestCase):
    def setUp(self):
        rng = Random(105)
        self.model = build_dense_classifier(6, (4, 5), 3, 32, 105)
        self.batches = tuple(
            (tuple(rng.getrandbits(19) for _ in range(6)), tuple(rng.randrange(3) for _ in range(19)))
            for _ in range(3)
        )

    def test_full_hinge_matches_legacy_normalized_trajectory(self):
        program = self.model.program
        historical = new = initialize_state(program, program.trainable_signals)
        for inputs, labels in self.batches:
            a = train_batch(self.model, historical, inputs, labels, threshold=32, margin=32, credit_merge="signed-normalized")
            b = train_batch(self.model, new, inputs, labels, threshold=32, margin=32, credit_merge="full-normalized")
            self.assertEqual(a.trace, b.trace)
            self.assertEqual(a.preferences, b.preferences)
            self.assertEqual(a.evidence, b.evidence)
            self.assertEqual(a.state, b.state)
            historical, new = a.state, b.state

    def test_omitted_margin_uses_legacy_scale_for_small_grade_models(self):
        model = build_dense_classifier(6, (4,), 3, 4, 105)
        inputs, labels = self.batches[0]
        program = model.program
        state = initialize_state(program, program.trainable_signals)
        legacy = train_batch(model, state, inputs, labels, threshold=2, credit_merge="signed-normalized")
        for objective in ("multiclass", "cross_entropy", "all_rival"):
            with self.subTest(objective=objective):
                kwargs = dict(threshold=2, objective=objective, credit_merge="full-normalized")
                implicit = train_batch(model, state, inputs, labels, **kwargs)
                explicit = train_batch(model, state, inputs, labels, margin=1, **kwargs)
                self.assertEqual(implicit.state, explicit.state)
                self.assertEqual(implicit.evidence, explicit.evidence)
                if objective == "multiclass":
                    self.assertEqual(implicit.state, legacy.state)
                _, report = train_one_epoch(model, self.batches, self.batches, common_metrics=True, **kwargs)
                result = evaluate(model, self.batches, objective=objective, margin=1, common_metrics=True)
                self.assertEqual(report["margin"], 1)
                for metric in ("mean_optimized_loss", "mean_max_hinge", "mean_all_rival_hinge"):
                    self.assertEqual(report["checkpoints"][0]["validation"][metric], result[metric])

    def test_common_metrics_and_adaptation_are_read_only_on_frozen_state(self):
        inputs, labels = self.batches[0]
        program = self.model.program
        before = initialize_state(program, program.trainable_signals)
        fingerprint = before.fingerprint()
        proposal = train_batch(
            self.model, before, inputs, labels, threshold=1, objective="cross_entropy",
            credit_merge="bounded-normalized", instruction_update="top-one-conditional",
        )
        proposed_fingerprint = proposal.state.fingerprint()
        result = evaluate(self.model, [(inputs, labels)], objective="cross_entropy", margin=32, class_diagnostics=True)
        expected = common_scores(classification_scores(self.model, forward(program, inputs, len(labels)), len(labels)), labels)
        self.assertEqual(result["mean_optimized_loss"], expected["scaled_cross_entropy"] / len(labels))
        self.assertEqual(result["mean_max_hinge"], expected["max_hinge"] / len(labels))
        measured = score_update(self.model, proposal, inputs, labels, objective="cross_entropy")
        self.assertEqual(measured["before_loss"], expected["scaled_cross_entropy"])
        mixer_probe(before, proposal, len(labels), threshold=1)
        dense_update_probe(
            self.model, before, proposal.state, inputs, labels, threshold=1, weights=proposal.fitting_weights,
            preferences=proposal.preferences, objective="cross_entropy", credit_merge="bounded-normalized",
        )
        self.assertEqual(before.fingerprint(), fingerprint)
        self.assertEqual(proposal.state.fingerprint(), proposed_fingerprint)
        self.assertEqual(before.program, self.model.program)
        self.assertTrue(all(not any(row) for row in before.pressures))
        self.assertTrue(any(any(row) for row in proposal.state.pressures))
        self.assertTrue(all(mixer.committed <= 1 for mixer, _ in proposal.adaptation_profile.receivers.values()))

    def test_ce_bounded_top_one_checkpoint_continues_without_pressure_reset(self):
        kwargs = dict(
            threshold=3, margin=32, objective="cross_entropy", credit_merge="bounded-normalized",
            instruction_update="top-one",
        )
        next_epoch = self.batches[::-1]
        flags = dict(return_state=True, common_metrics=True)
        first, first_report, state = train_one_epoch(self.model, self.batches, self.batches, **kwargs, **flags)
        second, report, second_state = train_one_epoch(
            first, next_epoch, self.batches, initial_state=state, flip_history=first_report["flip_history"], **kwargs, **flags,
        )
        uninterrupted = initialize_state(self.model.program, self.model.program.trainable_signals)
        for inputs, labels in self.batches + next_epoch:
            uninterrupted = train_batch(self.model, uninterrupted, inputs, labels, **kwargs).state
        self.assertEqual(uninterrupted, second_state)
        reset_model, _, _ = train_one_epoch(first, next_epoch, self.batches, **kwargs, **flags)
        self.assertNotEqual(reset_model, second)
        cfg = {"threshold": 3, "credit_merge": "bounded-normalized", "objective": "cross_entropy"}
        data = {"order_seeds": [4201, 4202], "train_order_sha256": ["first", "second"]}
        with TemporaryDirectory() as directory:
            target = Path(directory) / "continuation.json.gz"
            save_training_checkpoint(target, first, state, configuration=cfg, dataset=data, history=[first_report])
            resumed = load_training_checkpoint(target, configuration=cfg, dataset=data)
            clone, resumed_report, resumed_state = train_one_epoch(
                resumed.model, next_epoch, self.batches, initial_state=resumed.state,
                flip_history=resumed.history[-1]["flip_history"], **kwargs, **flags,
            )
        self.assertEqual(second, clone)
        self.assertEqual(second_state, resumed_state)
        self.assertEqual(report["flip_history"], resumed_report["flip_history"])

    def test_count_correction_ties_and_common_mode_displacement(self):
        targets, ties, unreachable = count_correction_targets(0b0101, 3, (1, 3, 2), (16, 16, 0))
        self.assertEqual(targets, (0, 2, None))
        self.assertEqual((ties, unreachable), (1, 0))
        self.assertEqual(count_correction_targets(0, 1, (0,), (3,)), ((None,), 0, 1))
        receiver = self.model.program.cells[0]
        altered = receiver.with_table(receiver.table ^ 1)
        step = 1 if altered.mixer.bit_count() > receiver.mixer.bit_count() else -1
        movement = offset_displacement(receiver, altered, (1, 1), (1 + step, 1))
        self.assertEqual(movement["bipolar_offset"], step)
        self.assertEqual(movement["offset_share_of_component_absolute_shift"], 0.5)
        self.assertEqual(movement["mean_squared_total_shift"], 2.0)


if __name__ == "__main__":
    unittest.main()
