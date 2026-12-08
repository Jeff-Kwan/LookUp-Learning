"""Regression checks for epoch semantics, frozen inputs, and process isolation."""

from dataclasses import replace
import os
import unittest

from experiments.mnist import Condition, Prepared
from experiments.run_sweep import run_sweep
from lrp.architecture import build_network
from lrp.composition import build_composition
from lrp.credit import consensus_credit
from lrp.mixing import build_hidden_dense
from lrp.objectives import classification_credit, classification_scores
from lrp.optimization import entry_evidence, initialize_state, propose_update
from lrp.program import forward, replace_tables
from lrp.training import evaluate, train_batch, train_one_epoch


def no_timing(value):
    if isinstance(value, dict):
        return {
            key: no_timing(item)
            for key, item in value.items()
            if "seconds" not in str(key) and key not in {"training_examples_per_second", "training_cpu_by_stage"}
        }
    if isinstance(value, list):
        return [no_timing(item) for item in value]
    return value


class TrainingTests(unittest.TestCase):
    def test_complete_epoch_consumes_each_example_including_remainder(self):
        model = build_network(3, (4,), 2, 2, 42)
        train = (((0b10, 0b01, 0b11), bytes((0, 1))), ((0, 0, 1), bytes((1,))))
        validation = (((1, 0, 0), bytes((0,))),)
        learned, metrics = train_one_epoch(model, iter(train), iter(validation), threshold=1)
        self.assertEqual(metrics["examples_seen"], 3)
        self.assertEqual(metrics["optimizer_updates"], 2)
        self.assertEqual([batch["examples"] for batch in metrics["batches"]], [2, 1])
        self.assertEqual([point["examples_seen"] for point in metrics["checkpoints"]], [0, 2, 3])
        self.assertEqual(metrics["final_train"]["examples"], 3)
        restored_metrics = evaluate(learned, validation)
        self.assertEqual(no_timing(restored_metrics), no_timing(metrics["final_validation"]))

    def test_optimizer_keeps_pressure_across_repeated_executable_states(self):
        model = build_network(3, (), 2, 1, 11)
        trainable = range(3, 5)
        model = replace(model, program=replace_tables(model.program, dict.fromkeys(trainable, 0)))
        state = initialize_state(model.program, trainable)
        first = train_batch(model, state, (0, 0, 0), bytes((1,)), threshold=2)
        self.assertEqual(state.program, first.state.program)
        self.assertEqual(first.state.pressures[1][0], 1)
        self.assertEqual(state.pressures[1][0], 0)
        second = train_batch(model, first.state, (0, 0, 0), bytes((1,)), threshold=2)
        self.assertEqual(second.state.program.cells[1].table, 1)
        self.assertEqual(second.state.pressures[1][0], 0)

    def test_train_batch_matches_one_frozen_global_update(self):
        model = build_network(3, (3, 3), 3, 3, 17)
        packed, labels = (0b1010, 0b1100, 0b1101), bytes((0, 1, 2, 0))
        trainable = range(3, 3 + len(model.program.cells))
        state = initialize_state(model.program, trainable)
        trace = forward(state.program, packed, len(labels))
        scores = classification_scores(model, trace, len(labels))
        targets, masks = classification_credit(model, trace, labels, len(labels), scores=scores)
        preferences = consensus_credit(state.program, trace, targets, len(labels), masks)
        evidence = entry_evidence(state.program, trace, preferences, trainable, len(labels))
        expected = propose_update(state, trainable, evidence, 1)
        actual = train_batch(model, state, packed, labels, threshold=1)
        self.assertEqual(actual.trace, trace)
        self.assertEqual(actual.evidence, evidence)
        self.assertEqual(actual.state, expected)

    def test_study_diagnostics_leave_mixed_learning_trajectory_unchanged(self):
        model = build_hidden_dense(4, (2, 1), 2, 3, 11, arity=1, thresholds=2, placement="central")
        train = (
            ((0b10, 0b01, 0b11, 0b00), bytes((0, 1))),
            ((0b01, 0b11, 0b10, 0b00), bytes((1, 0))),
        )
        plain, plain_metrics = train_one_epoch(model, train, train, threshold=2)
        studied, studied_metrics = train_one_epoch(model, train, train, threshold=2, study_diagnostics=True)
        self.assertEqual(plain, studied)
        self.assertEqual(plain_metrics["batches"], studied_metrics["batches"])
        snapshot = studied_metrics["frozen_study"][-1]
        self.assertEqual(snapshot["evidence"]["batches"], 2)
        self.assertIn("fraction_pivotal_for_any_threshold", snapshot["representation"]["layers"]["mix_2_thresholds"])
        self.assertEqual(len(snapshot["sampled_pixel_influence"]), 4)
        self.assertEqual(len(studied_metrics["final_validation"]["class_conditional_score_means"]), 2)

    def test_adaptive_probes_leave_joint_trajectory_unchanged(self):
        model = build_composition(5, (4, 4), 2, 3, 11, state="all", routing="adaptive", arity=2, head_arity=2)
        batches = (
            ((0b10, 0b01, 0b11, 0, 0b10), bytes((0, 1))),
            ((0b01, 0b11, 0b10, 0, 0b01), bytes((1, 0))),
        )
        plain, plain_data = train_one_epoch(model, batches, batches, threshold=1, credit_merge="majority")
        studied, studied_data = train_one_epoch(
            model, batches, batches, threshold=1, credit_merge="majority",
            study_diagnostics=True, composition_diagnostics=True, exact_interventions=True,
        )
        self.assertEqual(plain, studied)
        self.assertEqual(plain_data["routing_summary"], studied_data["routing_summary"])
        self.assertIn("isolated_edits", studied_data["sampled_update_objectives"][-1])
        self.assertTrue(studied_data["frozen_study"][-1]["composition"]["routing_interventions"])

    @unittest.skipIf((os.cpu_count() or 1) < 2, "requires at least two worker slots")
    def test_process_sweep_matches_serial_and_reports_failures(self):
        batch = ((0,) * 784, bytes((0, 1)))
        data = Prepared((batch,), (batch,), {"nominal_batch_size": 2})
        conditions = (
            Condition("direct", hidden_widths=(3,), votes_per_class=2, model_seed=11),
            Condition("ova", "one_vs_all", hidden_widths=(3,), votes_per_class=2, model_seed=11),
            Condition("mixed", family="hidden", hidden_widths=(2,), votes_per_class=2,
                      thresholds=2, placement="central", model_seed=11, study_diagnostics=True),
            Condition("gray", family="hidden", hidden_widths=(2,), votes_per_class=2,
                      encoding="gray", model_seed=11, study_diagnostics=True, communication_diagnostics=True),
            Condition("reversible", family="communication", radices=(5, 5, 4, 4, 2), stages=1,
                      topology="butterfly", reversible=True, votes_per_class=2, model_seed=11,
                      study_diagnostics=True, communication_diagnostics=True),
            Condition("adaptive", family="composition", state_pool="all", routing="adaptive",
                      credit_merge="majority", hidden_widths=(5, 5), votes_per_class=2, model_seed=11,
                      study_diagnostics=True, communication_diagnostics=True, composition_diagnostics=True),
        )
        serial = run_sweep(conditions, data, 1, None)
        parallel = run_sweep(conditions, data, 2, None)
        self.assertEqual(parallel["workers"], 2)
        self.assertEqual(no_timing(serial["runs"]), no_timing(parallel["runs"]))
        bad = replace(conditions[1], name="bad", threshold=0)
        with self.assertRaisesRegex(RuntimeError, "condition bad failed"):
            run_sweep((conditions[0], bad), data, 2, None)
