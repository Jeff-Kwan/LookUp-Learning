from dataclasses import replace
import unittest

from lrp.architecture import Model
from lrp.coherent_diagnostics import compare_coherent_proposals, conditional_opportunities
from lrp.graded_credit import PackedWeight
from lrp.optimization import initialize_state
from lrp.program import Cell, Program, forward


class CoherentDiagnosticsTests(unittest.TestCase):
    def test_fit_reveals_route_ignored_by_the_current_table(self):
        routed = Cell(0, (0,), candidate_pairs=((0, 1),), routing_trainable=True)
        program = Program(2, (routed, Cell(0, (0,))), (2, 3))
        model = Model(program, 2, 1, ())
        state = initialize_state(program, program.trainable_signals)
        inputs = (0, 0b1010)
        labels = (1, 0, 1, 0)
        preferences = ((0, 0), (0, 0), (0b0101, 0b1010), (0, 0))
        trace = forward(program, inputs, len(labels))
        original = state.fingerprint()

        opportunities = conditional_opportunities(state, trace, preferences, len(labels), 1)
        self.assertEqual(opportunities["counts"]["present_operand_ignored_by_table"], 1)
        self.assertEqual(opportunities["counts"]["zero_existing_route_evidence"], 1)
        self.assertEqual(opportunities["counts"]["attractive_only_after_unconstrained_fit"], 1)
        self.assertEqual(opportunities["unconstrained_improvement_commit_fraction"], 1.0)
        profile = opportunities["profiles"][0]
        self.assertEqual((profile["current"]["existing"], profile["alternate"]["existing"]), (2, 2))
        self.assertEqual((profile["current"]["unconstrained"], profile["alternate"]["unconstrained"]), (2, 0))
        self.assertEqual((profile["current"]["table_objective"], profile["alternate"]["table_objective"]), (2, 1))

        metrics = compare_coherent_proposals(model, state, inputs, labels, trace, preferences, 1)
        expected = {"table_only": 0, "route_only": 0, "independent": 0, "coherent": -2}
        self.assertEqual(metrics["frozen_local_disagreement_delta"], expected)
        self.assertEqual(metrics["full_classification_loss_delta"], expected)
        self.assertEqual(metrics["within_instruction_global"][0]["coherent_interaction"], -2)
        self.assertEqual(state.fingerprint(), original)
        self.assertEqual(forward(program, inputs, len(labels)), trace)

        frozen = replace(program, cells=(replace(routed, routing_trainable=False), program.cells[1]))
        frozen_state = initialize_state(frozen, frozen.trainable_signals)
        frozen_metrics = compare_coherent_proposals(
            replace(model, program=frozen), frozen_state, inputs, labels, trace, preferences, 1,
        )
        self.assertEqual(frozen_metrics["full_classification_loss_delta"], dict.fromkeys(expected, 0))
        self.assertEqual(
            conditional_opportunities(frozen_state, trace, preferences, len(labels), 1)["counts"],
            opportunities["counts"],
        )

    def test_small_set_uses_same_frozen_loss_for_additive_comparison(self):
        cells = (Cell(0, (0,)), Cell(2, (1,)), Cell(0, (0,)))
        program = Program(1, cells, (2, 3))
        model = Model(program, 2, 1, (1,))
        inputs = (0b1111,)
        labels = (0, 0, 0, 0)
        preferences = ((0, 0), (0, 0b1111), (0, 0b1111), (0, 0))
        state = initialize_state(program, program.trainable_signals)
        trace = forward(program, inputs, len(labels))

        metrics = compare_coherent_proposals(model, state, inputs, labels, trace, preferences, 1)
        self.assertEqual(metrics["frozen_local_disagreement_delta"]["coherent"], -8)
        self.assertEqual(metrics["full_classification_loss_delta"]["coherent"], -4)
        same_batch = metrics["between_instructions_global"]["coherent"]
        self.assertEqual(set(same_batch["signals"]), {1, 2})
        self.assertEqual(same_batch["simultaneous_delta"], -4)
        self.assertEqual(same_batch["sum_isolated_deltas"], -8)
        self.assertEqual(same_batch["interaction"], 4)

    def test_packed_magnitude_and_pressure_invalidation_affect_frozen_profiles(self):
        cells = (Cell(0, (0,), candidate_pairs=((0, 1),), routing_trainable=True), Cell(0, (0,)))
        program = Program(2, cells, (2, 3))
        state = initialize_state(program, program.trainable_signals)
        state = replace(state, pressures=((0, 1, 3), state.pressures[1]))
        inputs = (0, 0b1010)
        labels = (1, 0, 1, 0)
        preferences = ((0, 0), (0, 0), (0b0101, 0b1010), (0, 0))
        weights = (PackedWeight(), PackedWeight(), PackedWeight((0, 0b0101), (0, 0b1010)), PackedWeight())
        trace = forward(program, inputs, len(labels))
        retained = conditional_opportunities(state, trace, preferences, len(labels), 4, weights=weights)
        invalidated = conditional_opportunities(
            state, trace, preferences, len(labels), 4, weights=weights, invalidate_pressure=True,
        )
        self.assertEqual(retained["profiles"][0]["alternate"]["table_objective"], 3)
        self.assertEqual(invalidated["profiles"][0]["alternate"]["table_objective"], 4)
        self.assertEqual(retained["counts"]["would_commit"], 1)
        self.assertEqual(invalidated["counts"]["would_commit"], 0)
        model = Model(program, 2, 1, ())
        measured = compare_coherent_proposals(model, state, inputs, labels, trace, preferences, 4, weights=weights)
        self.assertEqual(measured["frozen_local_disagreement_delta"]["coherent"], -4)
        self.assertEqual(measured["full_classification_loss_delta"]["coherent"], -2)
