from dataclasses import replace
from itertools import product
from random import Random
import unittest

from lrp.architecture import Model, build_network
from lrp.composition import build_composition, composition_summary
from lrp.program import Cell, Program, forward


class CompositionTests(unittest.TestCase):
    def test_layered_reference_preserves_original_wiring_and_tables(self):
        baseline = build_network(19, (9, 7, 11), 3, 4, 42, arity=5, head_arity=3)
        constructed = build_composition(19, (9, 7, 11), 3, 4, 42)
        self.assertEqual(constructed, baseline)
        summary = composition_summary(constructed)
        self.assertEqual([layer["operand_pool_size"] for layer in summary["layers"]], [19, 9, 7, 11])

    def test_declared_pools_match_base_routes_and_alternatives(self):
        input_bits = 19
        widths = (9, 7, 11)
        for state, routing in product(("layered", "body", "all"), ("off", "frozen", "adaptive")):
            with self.subTest(state=state, routing=routing):
                model = build_composition(input_bits, widths, 3, 4, 42, state=state, routing=routing)
                layer_ranges = []
                start = 0
                for width in (input_bits, *widths, 12):
                    layer_ranges.append(range(start, start + width))
                    start += width
                size_by_stage = []
                for stage, offsets in enumerate(layer_ranges[1:], 1):
                    if state == "all" or state == "body" and stage <= len(widths):
                        possible = range(offsets.start)
                    else:
                        possible = layer_ranges[stage - 1]
                    size_by_stage.append(len(possible))
                    for index in offsets:
                        cell = model.program.cells[index - input_bits]
                        self.assertTrue(set(cell.sources).issubset(possible))
                        self.assertEqual(len(set(cell.sources)), len(cell.sources))
                        self.assertEqual(cell.selectors, 0)
                        for pair, source in zip(cell.candidate_pairs, cell.sources):
                            self.assertEqual(pair[0], source)
                            self.assertNotEqual(pair[0], pair[1])
                            self.assertIn(pair[1], possible)
                        self.assertEqual(len(cell.candidate_pairs), 0 if routing == "off" else len(cell.sources))
                        self.assertEqual(cell.routing_trainable, routing == "adaptive")
                summary = composition_summary(model)
                self.assertEqual(
                    [layer["operand_pool_size"] for layer in summary["layers"]], size_by_stage,
                )

    def test_frozen_and_adaptive_controls_start_with_identical_predictions(self):
        rng = Random(123)
        packed = tuple(rng.getrandbits(67) for _ in range(19))
        for state in ("body", "all", "layered"):
            with self.subTest(state=state):
                fixed = build_composition(19, (9, 7, 11), 3, 4, 42, state=state)
                frozen = build_composition(19, (9, 7, 11), 3, 4, 42, state=state, routing="frozen")
                adaptive = build_composition(19, (9, 7, 11), 3, 4, 42, state=state, routing="adaptive")
                expected = forward(fixed.program, packed, 67)
                self.assertEqual(forward(frozen.program, packed, 67), expected)
                self.assertEqual(forward(adaptive.program, packed, 67), expected)
                self.assertEqual(
                    frozen.program.cells,
                    tuple(replace(cell, routing_trainable=False) for cell in adaptive.program.cells),
                )
                self.assertEqual(
                    sum(layer["trainable_selectors"] for layer in composition_summary(frozen)["layers"]), 0,
                )
                self.assertEqual(
                    sum(layer["trainable_selectors"] for layer in composition_summary(adaptive)["layers"]),
                    5 * sum(adaptive.hidden_widths) + 3 * len(adaptive.program.outputs),
                )

    def test_body_and_all_state_heads_share_hidden_program(self):
        body = build_composition(19, (9, 7, 11), 3, 4, 42, state="body", routing="adaptive")
        all_state = build_composition(19, (9, 7, 11), 3, 4, 42, state="all", routing="adaptive")
        prefix = sum(body.hidden_widths)
        self.assertEqual(body.program.cells[:prefix], all_state.program.cells[:prefix])
        self.assertEqual(
            tuple(cell.table for cell in body.program.cells),
            tuple(cell.table for cell in all_state.program.cells),
        )
        self.assertEqual(composition_summary(body)["head_selected_learned_fraction"], 1.0)
        self.assertLess(composition_summary(all_state)["head_selected_learned_fraction"], 1.0)

    def test_single_source_ports_are_intrinsically_fixed(self):
        model = build_composition(1, (1, 1), 2, 1, 42, routing="adaptive")
        self.assertTrue(all(not cell.candidate_pairs for cell in model.program.cells))
        self.assertTrue(all(not cell.routing_trainable for cell in model.program.cells))
        self.assertTrue(all(len(set(cell.sources)) == 1 for cell in model.program.cells))

    def test_active_graph_separates_skips_reuse_and_dormant_candidates(self):
        # Signal 2 has a repeated port at one consumer and one other consumer.
        # Signal 3 is a dormant alternative that the selected graph cannot reach.
        cells = (
            Cell(0b10, (0,)),
            Cell(0b10, (1,)),
            Cell(0b1000, (2, 2), candidate_pairs=((2, 3), (2, 3))),
            Cell(0b1000, (4, 2)),
            Cell(0b10, (0,)),
        )
        model = Model(
            Program(2, cells, (5, 6)), 2, 1, (2, 1),
            metadata={"composition": True, "state": "all", "routing": "frozen"},
        )
        summary = composition_summary(model)
        self.assertEqual(summary["available_instructions"], 5)
        self.assertEqual(summary["accessible_instructions"], 3)
        self.assertEqual(summary["candidate_accessible_instructions"], 3)
        self.assertEqual(summary["structurally_active_instructions"], 4)
        self.assertEqual(summary["potentially_active_instructions"], 5)
        self.assertEqual(summary["reused_instructions"], 1)
        self.assertEqual(summary["active_consumer_histogram"], {0: 1, 1: 1, 2: 1})
        self.assertEqual(summary["selected_depth_histogram"], {1: 2, 2: 1, 3: 1})
        self.assertEqual(summary["longest_active_chain"], 3)
        head = summary["layers"][-1]
        self.assertEqual(head["selected_slots_by_source_stage"]["input"], 1)
        self.assertEqual(head["instructions_with_nonadjacent_dependencies"], 2)
        self.assertEqual(head["instructions_with_nonadjacent_learned_dependencies"], 1)
        self.assertAlmostEqual(summary["head_selected_learned_fraction"], 2 / 3)

        inputs = (0b1010, 0b1100)
        self.assertEqual(forward(model.program, inputs, 4)[-2:], (0b1010, 0b1010))
        # Forcing the reused signal changes the branch that reads it both
        # directly and through a later instruction. The raw-input head path
        # keeps its original behavior.
        self.assertEqual(forward(model.program, inputs, 4, overrides={2: 0b0101})[-2:], (0b0101, 0b1010))
        routed_cells = (*cells[:2], replace(cells[2], sources=(3, 2), selectors=1), *cells[3:])
        routed = replace(model, program=replace(model.program, cells=routed_cells))
        self.assertEqual(forward(routed.program, inputs, 4)[-2:], (0b1000, 0b1010))
        changed_summary = composition_summary(routed)
        self.assertEqual(changed_summary["structurally_active_instructions"], 5)
        self.assertEqual(changed_summary["potentially_active_instructions"], 5)
        self.assertEqual(changed_summary["layers"][1]["selector_ones"], 1)

    def test_rejects_unsupported_control_names(self):
        with self.assertRaisesRegex(ValueError, "state"):
            build_composition(19, (9,), 3, 4, 42, state="recursive")
        with self.assertRaisesRegex(ValueError, "routing"):
            build_composition(19, (9,), 3, 4, 42, routing="soft")
