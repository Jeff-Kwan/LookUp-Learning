"""Independent scalar checks for static trainable operand selection."""

from dataclasses import replace
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase

from lrp import Cell, Program, Xor, batch_mask, forward, pack, resolve_routing, select_outputs
from lrp.architecture import Model, architecture_summary, load_model, save_model
from lrp.credit import consensus_credit
from lrp.datasets import truth_table_inputs
from lrp.optimization import RoutingMetrics, entry_evidence, initialize_state, propose_update, routing_evidence
from lrp.program import replace_parameters


def scalar_cost(table, sources, examples, zero, one):
    cost = 0
    for example, bits in enumerate(examples):
        pattern = sum(bits[source] << slot for slot, source in enumerate(sources))
        output = (table >> pattern) & 1
        cost += ((zero if output else one) >> example) & 1
    return cost


class StaticRoutingTests(TestCase):
    def test_candidates_validate_the_selected_and_potential_dependencies(self):
        pair = [0, 1]
        cell = Cell(2, [0], [pair], 0, True)
        pair[1] = 7
        self.assertEqual(cell.candidate_pairs, ((0, 1),))
        self.assertEqual(cell.sources, (0,))
        self.assertEqual(cell.routing_ports, (0,))
        self.assertEqual(cell.parameter_bits, 2)
        self.assertEqual(cell.adjustable_bits, 3)
        self.assertTrue(Program(2, (cell,), (2,)).has_trainable_routes)
        with self.assertRaisesRegex(ValueError, "match the candidate choices"):
            Cell(2, (1,), ((0, 1),))
        with self.assertRaisesRegex(ValueError, "two distinct candidates"):
            Cell(2, (0,), ((0, 0),))
        with self.assertRaisesRegex(ValueError, "candidate ports"):
            Cell(6, (0, 1), (None, (1, 0)), 1)
        with self.assertRaisesRegex(ValueError, "earlier signals"):
            Program(2, (Cell(2, (0,), ((0, 2),)),), (2,))

    def test_routing_evidence_matches_independent_scalar_costs(self):
        rng = Random(118)
        size = 21
        examples = [tuple(rng.randrange(2) for _ in range(5)) for _ in range(size)]
        packed = tuple(pack(row[index] for row in examples) for index in range(5))
        for arity in range(1, 7):
            for _ in range(8):
                pairs = tuple(tuple(rng.sample(range(5), 2)) for _ in range(arity))
                selectors = rng.randrange(1 << arity)
                selected = tuple(pair[(selectors >> port) & 1] for port, pair in enumerate(pairs))
                table = rng.getrandbits(1 << arity)
                program = Program(5, (Cell(table, selected, pairs, selectors, True),), (5,))
                trace = forward(program, packed, size)
                requested = [rng.randrange(3) for _ in range(size)]
                zero = pack(value == 0 for value in requested)
                one = pack(value == 1 for value in requested)
                votes = routing_evidence(program, trace, [(0, 0)] * 5 + [(zero, one)], (5,), size)
                expected = []
                for port, pair in enumerate(pairs):
                    before = (*selected[:port], pair[0], *selected[port + 1:])
                    after = (*selected[:port], pair[1], *selected[port + 1:])
                    expected.append(
                        scalar_cost(table, before, examples, zero, one)
                        - scalar_cost(table, after, examples, zero, one)
                    )
                self.assertEqual(votes, (tuple(expected),))

    def test_exact_evidence_can_discover_the_correct_operand(self):
        program = Program(2, (Cell(2, (0,), ((0, 1),), 0, True),), (2,))
        inputs = truth_table_inputs(2)
        trace = forward(program, inputs, 4)
        preferences = ((0, 0),) * 2 + ((batch_mask(4) ^ inputs[1], inputs[1]),)
        votes = entry_evidence(program, trace, preferences, (2,), 4)
        route_votes = routing_evidence(program, trace, preferences, (2,), 4)
        self.assertEqual(votes, ((0, 0),))
        self.assertEqual(route_votes, ((2,),))
        updated = propose_update(initialize_state(program, (2,)), (2,), votes, 2, routing_votes=route_votes)
        self.assertEqual(updated.program.cells[0].sources, (1,))
        self.assertEqual(select_outputs(updated.program, forward(updated.program, inputs, 4)), (inputs[1],))
        self.assertEqual(program.cells[0].sources, (0,))

    def test_only_selected_routes_receive_ordinary_backward_credit(self):
        program = Program(2, (Cell(2, (0,), ((0, 1),), 0, True),), (2,))
        inputs = truth_table_inputs(2)
        first = consensus_credit(program, forward(program, inputs, 4), (15,), 4)
        self.assertEqual(first[:2], ((0, 15), (0, 0)))
        other = replace_parameters(program, selectors={2: 1})
        second = consensus_credit(other, forward(other, inputs, 4), (15,), 4)
        self.assertEqual(second[:2], ((0, 0), (0, 15)))

    def test_table_and_routing_pressure_use_the_same_update_and_keep_state(self):
        program = Program(3, (Cell(6, (0, 1), (None, (1, 2)), 0, True),), (3,))
        empty = initialize_state(program, (3,))
        self.assertEqual(empty.pressures, ((0, 0, 0, 0, 0),))
        before = propose_update(empty, (3,), ((1, -3, 0, 0),), 4, routing_votes=((2,),))
        self.assertIs(before.program, program)
        self.assertEqual(before.pressures, ((1, 3, 0, 0, 2),))
        after = propose_update(before, (3,), ((1, -1, 0, 0),), 4, routing_votes=((2,),))
        self.assertEqual(after.program.cells[0], Cell(4, (0, 2), (None, (1, 2)), 2, True))
        self.assertEqual(after.pressures, ((2, 0, 0, 0, 0),))
        self.assertNotEqual(before.fingerprint(), after.fingerprint())

    def test_favorable_isolated_route_edits_can_interfere(self):
        # Current XOR operands are both zero. Each alternate reads one.
        program = Program(3, (Cell(6, (0, 1), ((0, 2), (1, 2)), 0, True),), (3,))
        inputs = (0, 0, 15)
        trace = forward(program, inputs, 4)
        votes = routing_evidence(program, trace, ((0, 0),) * 3 + ((0, 15),), (3,), 4)
        self.assertEqual(votes, ((4, 4),))
        for selector in (1, 2):
            variant = replace_parameters(program, selectors={3: selector})
            self.assertEqual(forward(variant, inputs, 4)[3], 15)
        jointly = propose_update(initialize_state(program, (3,)), (3,), ((0, 0, 0, 0),), 4, routing_votes=votes)
        self.assertEqual(jointly.program.cells[0].selectors, 3)
        self.assertEqual(jointly.program.cells[0].sources, (2, 2))
        self.assertEqual(forward(jointly.program, inputs, 4)[3], 0)

    def test_equal_or_ignored_alternates_produce_zero_evidence(self):
        fixed_output = Cell(0, (0,), ((0, 1),), 0, True)
        variable_output = Cell(2, (0,), ((0, 2),), 0, True)
        inactive_wishes = Cell(2, (0,), ((0, 1),), 0, True)
        program = Program(3, (fixed_output, variable_output, inactive_wishes), (3, 4, 5))
        inputs = (5, 10, 5)
        profile = RoutingMetrics()
        trace = forward(program, inputs, 4)
        votes = routing_evidence(
            program, trace, ((0, 0),) * 3 + ((0, 15), (15, 0), (0, 0)), (3, 4, 5), 4,
            profile=profile,
        )
        self.assertEqual(votes, ((0,), (0,), (0,)))
        self.assertEqual(profile.operand_differences, ((4,), (0,), (4,)))
        self.assertEqual(profile.output_differences, ((0,), (0,), (None,)))
        self.assertEqual(profile.evaluated_alternatives, 1)

    def test_forcing_one_signal_changes_every_downstream_use(self):
        program = Program(1, (Cell(2, (0,)), Cell(2, (1,)), Cell(2, (1,)), Xor((1, 2, 3))), (4,))
        originals = forward(program, (5,), 4)
        self.assertEqual(originals, (5, 5, 5, 5, 5))
        self.assertEqual(forward(program, (5,), 4, overrides={1: 10}), (5, 10, 10, 10, 10))
        self.assertEqual(forward(program, (5,), 4, overrides={0: 0}), (0, 0, 0, 0, 0))
        with self.assertRaises(ValueError):
            forward(program, (5,), 4, overrides={1: 16})
        with self.assertRaises(ValueError):
            forward(program, (5,), 4, overrides={5: 0})

    def test_save_frozen_candidates_and_resolve_selected_executable(self):
        first = Cell(2, (1,), ((0, 1),), 1, True)
        second = Cell(1, (0,), ((0, 1),), 0, False)
        program = Program(2, (first, second), (2, 3))
        model = Model(program, 2, 1)
        initial_inputs = truth_table_inputs(2)
        expected = select_outputs(program, forward(program, initial_inputs, 4))
        summary = architecture_summary(model)
        self.assertEqual(summary["truth_table_bits"], 4)
        self.assertEqual(summary["routing_bits"], 1)
        self.assertEqual(summary["optimizer_state_entries"], 5)
        self.assertEqual(summary["parameter_bits"], 5)
        self.assertEqual(summary["candidate_routing_storage_bits"], 8)
        self.assertEqual(summary["selected_routing_storage_bits"], 4)
        self.assertEqual(initialize_state(program, (2, 3)).pressures, ((0, 0, 0), (0, 0)))

        resolved = resolve_routing(program)
        self.assertEqual(resolved.cells, (Cell(2, (1,)), Cell(1, (0,))))
        self.assertFalse(resolved.has_trainable_routes)
        with TemporaryDirectory() as directory:
            full_path = Path(directory) / "full.json"
            resolved_path = Path(directory) / "resolved.json"
            save_model(model, full_path)
            save_model(replace(model, program=resolved), resolved_path)
            self.assertEqual(json.loads(full_path.read_text())["format"], "lrp-classifier-v4")
            self.assertEqual(load_model(full_path), model)
            self.assertLess(resolved_path.stat().st_size, full_path.stat().st_size)
            for path in (full_path, resolved_path):
                saved = load_model(path).program
                self.assertEqual(select_outputs(saved, forward(saved, initial_inputs, 4)), expected)
