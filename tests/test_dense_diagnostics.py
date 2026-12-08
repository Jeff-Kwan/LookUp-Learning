"""Independent counterfactual checks for dense receiver research diagnostics."""

from dataclasses import replace
from itertools import product
from unittest import TestCase

from experiments.step10_diagnostics import inference_check
from lrp.architecture import Model
from lrp.dense import DenseReceiver
from lrp.dense_diagnostics import _nearest_shapes, dense_snapshot, dense_update_probe
from lrp.interventions import example_losses
from lrp.optimization import initialize_state
from lrp.program import Cell, CountBit, Program, Threshold, Xor, forward


def _model(receiver):
    nodes = (receiver, Cell(2, (2,)), Cell(1, (2,)))
    return Model(Program(2, nodes, (3, 4)), 2, 1, (1,))


class DenseDiagnosticsTests(TestCase):
    def test_empirical_shape_distances_match_exhaustive_families(self):
        counts = (0, 2, 4)
        occupied = tuple(zip(counts, (0b0011, 0b0100, 0b1000), strict=True))
        rows = (0, 0, 2, 4)
        intervals = [(l, r) for l in range(6) for r in range(l, 6)]
        for bits in product((0, 1), repeat=len(counts)):
            table = sum(bit << count for count, bit in zip(counts, bits, strict=True))
            outputs = tuple((table >> value) & 1 for value in rows)
            result = _nearest_shapes(table, occupied, len(rows))
            thresholds = (
                tuple((count >= boundary) != complement for count in rows)
                for boundary in range(6) for complement in (False, True)
            )
            intervals_predictions = (
                tuple((l <= count < r) != complement for count in rows)
                for l, r in intervals for complement in (False, True)
            )
            candidates = {
                "constant": ((0,) * len(rows), (1,) * len(rows)),
                "threshold": thresholds,
                "parity": (tuple((value & 1) ^ flip for value in rows) for flip in (0, 1)),
                "interval_or_complement": intervals_predictions,
            }
            for family, predictions in candidates.items():
                error = min(sum(a != b for a, b in zip(outputs, pred, strict=True)) for pred in predictions)
                self.assertEqual(result[family], error)

    def test_exact_cancellation_and_destructive_mixer_activation_interaction(self):
        old = DenseReceiver((0, 1), 0b1100, 0b010)
        new = replace(old, mixer=0b1001, activation=0b001)
        model = _model(old)
        updated = _model(new)
        before = initialize_state(model.program, model.program.trainable_signals)
        after = initialize_state(updated.program, updated.program.trainable_signals)
        fingerprint = before.fingerprint()
        inputs, labels = (0b1100, 0b1010), (0, 0, 1, 1)
        preferences = ((0, 0), (0, 0), (0b1100, 0b0011), (0, 0), (0, 0))
        report = dense_update_probe(model, before, after, inputs, labels, preferences=preferences, threshold=1)
        local = report["sampled_local_replays"][2]
        displacement = local["count_displacement"]
        self.assertEqual(displacement["changed_values"], 4)
        self.assertEqual(displacement["positive_changes"], 2)
        self.assertEqual(displacement["negative_changes"], 2)
        self.assertEqual(displacement["absolute_count_displacement"], 2)
        self.assertEqual(displacement["retained_fraction_of_changes"], .5)
        self.assertEqual(displacement["changed_rows_with_exact_cancellation"], 1)
        self.assertEqual(displacement["signed_displacement_histogram"], {-1: 1, 0: 2, 1: 1})
        self.assertEqual(local["local_interaction"], 1)
        self.assertEqual(report["mixer_activation_interaction"], 2)
        self.assertEqual(report["global_replays"]["complete"]["loss_delta"], 2)
        self.assertEqual(report["sampled_between_receivers"]["interaction"], 0)
        self.assertEqual(before.fingerprint(), fingerprint)

    def test_sampled_parameter_deltas_equal_explicit_program_mutations(self):
        receiver = DenseReceiver((0, 1), 0b1011, 0b100)
        model = _model(receiver)
        inputs, labels = (0b1100, 0b1010), (0, 0, 1, 1)
        report = dense_snapshot(
            model, inputs, labels, initial=model, credit_merge=("consensus", "signed-normalized")
        )
        self.assertEqual(report["layers"]["hidden_1"]["receivers"][2]["mixer_states"],
                         {"constant_zero": 0, "negation": 0, "identity": 1, "constant_one": 1})
        seen = set()
        for sample in report["credit"]["probes"]:
            kind = sample["kind"]
            if kind == "upstream_or_receiver_signal":
                continue
            if kind == "contribution_value":
                shift, mask, one = 2 * sample["source"], 3, 3
            elif kind == "mixer_entry":
                shift, mask, one = 2 * sample["source"] + sample["entry"], 1, 1
            else:
                shift, mask, one = sample["address"], 1, 1
            family = "activation" if kind == "activation_entry" else "mixer"
            word = getattr(receiver, family) & ~(mask << shift)
            losses = []
            for field in (word, word | (one << shift)):
                trial = _model(replace(receiver, **{family: field}))
                losses.append(sum(example_losses(trial, forward(trial.program, inputs, 4), labels)))
            self.assertEqual(sample["exact_loss_zero_minus_one"], losses[0] - losses[1])
            if family == "activation" or losses[0] != losses[1]:
                self.assertTrue(sample["modes"]["consensus"]["entry_direction_matches"])
            seen.add(kind)
        self.assertEqual(seen, {"activation_entry", "contribution_value", "mixer_entry"})

    def test_independent_inference_layouts_match_on_mixed_dag(self):
        receiver = DenseReceiver((0, 1, 2), 0b100110, 0b0101, False, False)
        nodes = (
            receiver, Xor((1, 3)), CountBit((0, 3, 4), 1, "gray"), Threshold((1, 4, 5), 2),
            Cell(2, (6,)), Cell(1, (5,)),
        )
        model = Model(Program(3, nodes, (7, 8)), 2, 1, (4,))
        inputs = (0b11110000, 0b11001100, 0b10101010)
        report = inference_check(model, inputs, 8, 8)
        self.assertEqual(report["exact_signal_trace_matches"], 8)
        self.assertEqual(report["exact_classification_prediction_matches"], 8)
