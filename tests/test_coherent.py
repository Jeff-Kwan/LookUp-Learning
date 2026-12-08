"""Scalar and exhaustive checks for route-conditioned frozen optimization."""

from random import Random
from unittest import TestCase

from lrp import Cell, Program, Xor, forward, pack
from lrp.coherent import CoherentMetrics, instruction_profiles, propose_coherent_update, weighted_routing_evidence
from lrp.credit import consensus_credit
from lrp.graded_credit import PackedWeight
from lrp.optimization import OptimizerState, entry_evidence, initialize_state, propose_update, routing_evidence
from lrp.program import replace_parameters


def planes(weights):
    def magnitude_planes(values):
        places = max(values).bit_length()
        return tuple(pack((value >> place) & 1 for value in values) for place in range(places))

    return PackedWeight(
        magnitude_planes(tuple(max(0, -weight) for weight in weights)),
        magnitude_planes(tuple(max(0, weight) for weight in weights)),
    )


def cost(outputs, weights):
    return sum(
        abs(weight) for output, weight in zip(outputs, weights, strict=True)
        if (output == 0 and weight > 0) or (output == 1 and weight < 0)
    )


def output_bits(table, patterns):
    return tuple((table >> entry) & 1 for entry in patterns)


def pressure_transition(table, next_table, entries, evidence, pressures):
    return tuple(
        0 if (table ^ next_table) & (1 << entry) else max(
            0, pressures[entry] + evidence[entry] * (1 if table & (1 << entry) == 0 else -1),
        )
        for entry in range(entries)
    )


class CoherentOptimizerTests(TestCase):
    def test_weighted_profiles_and_joint_updates_match_exhaustive_search(self):
        rng = Random(964)
        batch_size = 11
        for arity in (1, 2, 3):
            for case in range(10):
                inputs = tuple(
                    tuple(rng.randrange(2) for _ in range(arity + 1))
                    for _ in range(batch_size)
                )
                packed = tuple(pack(row[index] for row in inputs) for index in range(arity + 1))
                port = rng.randrange(arity)
                selected = rng.randrange(2)
                bank = tuple((port, arity) if slot == port else None for slot in range(arity))
                source_choices = [
                    tuple(arity if route == 1 and slot == port else slot for slot in range(arity))
                    for route in (0, 1)
                ]
                entries = 1 << arity
                old_table = rng.randrange(1 << entries)
                program = Program(
                    arity + 1,
                    (Cell(old_table, source_choices[selected], bank, selected << port, True),),
                    (arity + 1,),
                )
                signal = program.outputs[0]
                threshold = rng.randrange(1, 13)
                old_pressures = tuple(rng.randrange(threshold) for _ in range(entries + 1))
                state = OptimizerState(program, (old_pressures,))
                trace = forward(program, packed, batch_size)
                weight = tuple(rng.randrange(-9, 10) for _ in inputs)
                packed_weight = planes(weight)
                weights = (PackedWeight(),) * signal + (packed_weight,)
                route_costs = []
                for sources in source_choices:
                    patterns = tuple(sum(row[source] << i for i, source in enumerate(sources)) for row in inputs)
                    weighted_cost = tuple(cost(output_bits(tab, patterns), weight) for tab in range(1 << entries))
                    evidence = tuple(sum(w for p, w in zip(patterns, weight) if p == entry) for entry in range(entries))
                    route_costs.append((weighted_cost, evidence))

                independent = weighted_routing_evidence(program, trace, weights, (signal,), batch_size)
                self.assertEqual(independent, ((route_costs[0][0][old_table] - route_costs[1][0][old_table],),))
                for invalidate in (False, True):
                    with self.subTest(arity=arity, case=case, invalidation=invalidate):
                        profiles = instruction_profiles(
                            program.cells[0], trace, packed_weight, old_pressures[:-1], batch_size, threshold,
                            invalidate_pressure=invalidate,
                        )
                        joint_minima = []
                        for route, (profile, (weighted_cost, evidence)) in enumerate(zip(profiles, route_costs)):
                            table_pressures = (0,) * entries if invalidate and route != selected else old_pressures[:-1]
                            edit_costs = tuple(
                                sum(threshold - pressure for entry, pressure in enumerate(table_pressures)
                                    if (old_table ^ tab) & (1 << entry))
                                for tab in range(1 << entries)
                            )
                            best_table = min(
                                range(1 << entries),
                                key=lambda tab: (weighted_cost[tab] + edit_costs[tab], -(old_table ^ tab).bit_count()),
                            )
                            best_unconstrained = min(
                                range(1 << entries),
                                key=lambda tab: (weighted_cost[tab], (old_table ^ tab).bit_count()),
                            )
                            self.assertEqual(profile.selectors, route << port)
                            self.assertEqual(profile.evidence, evidence)
                            self.assertEqual(profile.existing_cost, weighted_cost[old_table])
                            self.assertEqual(profile.unconstrained_table, best_unconstrained)
                            self.assertEqual(profile.unconstrained_cost, weighted_cost[best_unconstrained])
                            self.assertEqual(
                                profile.unconstrained_cost,
                                (sum(map(abs, weight)) - sum(map(abs, evidence))) // 2,
                            )
                            self.assertEqual(profile.table, best_table)
                            self.assertEqual(profile.disagreement, weighted_cost[best_table])
                            self.assertEqual(profile.edit_cost, edit_costs[best_table])
                            self.assertEqual(profile.objective, weighted_cost[best_table] + edit_costs[best_table])
                            self.assertEqual(
                                profile.pressures,
                                pressure_transition(old_table, best_table, entries, evidence, table_pressures),
                            )
                            selector_cost = threshold - old_pressures[-1] if route != selected else 0
                            joint_minima.append(min(c + e + selector_cost for c, e in zip(weighted_cost, edit_costs)))
                        chosen = min((0, 1), key=lambda route: (joint_minima[route], route == selected))
                        chosen_profile = profiles[chosen]
                        route_evidence = profiles[0].objective - profiles[1].objective
                        route_pressure = pressure_transition(
                            selected, chosen, 1, (route_evidence,), old_pressures[-1:],
                        )
                        metrics = CoherentMetrics()
                        updated = propose_coherent_update(
                            state, trace, (), (signal,), batch_size, threshold, weights=weights,
                            invalidate_pressure=invalidate, profile=metrics,
                        )
                        self.assertEqual(updated.program.cells[0].selectors, chosen << port)
                        self.assertEqual(updated.program.cells[0].table, chosen_profile.table)
                        self.assertEqual(updated.pressures, (chosen_profile.pressures + route_pressure,))
                        self.assertEqual(metrics.candidate_profiles, 2)
                        self.assertEqual(metrics.routing_votes, ((route_evidence,),))
                        self.assertEqual(metrics.table_votes, (chosen_profile.evidence,))
                        improvement = profiles[selected].existing_cost - chosen_profile.disagreement
                        self.assertEqual(metrics.local_disagreement_reduction, improvement)
                        self.assertGreaterEqual(improvement, 0)
                        self.assertEqual(state.pressures, (old_pressures,))
                        self.assertEqual(state.program.cells[0].table, old_table)

    def test_fixed_routes_and_scaled_unit_weights_replay_ordinary_inertia(self):
        rng = Random(287)
        # A frozen candidate pair is still available for diagnostics.
        program = Program(3, (Cell(0b0110, (1, 2), ((0, 1), None), 1),), (3,))
        ordinary = initialize_state(program, (3,))
        coherent = ordinary
        scaled = ordinary
        quantum = 16
        for _ in range(25):
            batch_size = 37
            trace = forward(ordinary.program, tuple(rng.getrandbits(batch_size) for _ in range(3)), batch_size)
            wish = tuple(rng.choice((-1, 0, 1)) for _ in range(batch_size))
            preferences = ((0, 0),) * 3 + ((pack(w < 0 for w in wish), pack(w > 0 for w in wish)),)
            evidence = entry_evidence(ordinary.program, trace, preferences, (3,), batch_size)
            ordinary = propose_update(ordinary, (3,), evidence, 5)
            coherent = propose_coherent_update(coherent, trace, preferences, (3,), batch_size, 5)
            scaled = propose_coherent_update(
                scaled, trace, (), (3,), batch_size, 5 * quantum,
                weights=(PackedWeight(),) * 3 + (planes(tuple(quantum * w for w in wish)),),
            )
            self.assertEqual(coherent, ordinary)
            self.assertEqual(scaled.program, ordinary.program)
            self.assertEqual(scaled.pressures, (tuple(quantum * value for value in ordinary.pressures[0]),))

    def test_route_conditioning_discovers_a_useful_operand_the_table_ignores(self):
        program = Program(2, (Cell(0, (0,), ((0, 1),), 0, True),), (2,))
        trace = forward(program, (0, 0b1010), 4)
        wishes = ((0, 0), (0, 0), (0b0101, 0b1010))
        state = initialize_state(program, (2,))
        metrics = CoherentMetrics()
        self.assertEqual(routing_evidence(program, trace, wishes, (2,), 4), ((0,),))
        updated = propose_coherent_update(state, trace, wishes, (2,), 4, 1, profile=metrics)
        self.assertEqual(updated.program.cells[0].selectors, 1)
        self.assertEqual(updated.program.cells[0].table, 0b10)
        self.assertEqual(metrics.routing_votes, ((1,),))
        self.assertEqual(metrics.output_differences, ((0,),))
        self.assertEqual(forward(updated.program, trace[:2], 4)[2], 0b1010)

    def test_invalidation_changes_alternative_scoring_before_selecting(self):
        program = Program(2, (Cell(0, (0,), ((0, 1),), 0, True),), (2,))
        trace = forward(program, (0, 0b1110), 4)
        wishes = ((0, 0), (0, 0), (0b0001, 0b1110))
        state = OptimizerState(program, ((0, 2, 2),))
        retained_metrics = CoherentMetrics()
        invalidated_metrics = CoherentMetrics()
        retained = propose_coherent_update(state, trace, wishes, (2,), 4, 3, profile=retained_metrics)
        invalidated = propose_coherent_update(
            state, trace, wishes, (2,), 4, 3, invalidate_pressure=True, profile=invalidated_metrics,
        )
        self.assertEqual(retained_metrics.routing_votes, ((2,),))
        self.assertEqual(invalidated_metrics.routing_votes, ((0,),))
        self.assertEqual(retained.program.cells[0].selectors, 1)
        self.assertEqual(retained.program.cells[0].table, 0b10)
        self.assertEqual(retained.pressures, ((0, 0, 0),))
        self.assertIs(invalidated.program, program)
        self.assertEqual(invalidated.pressures, ((2, 2, 2),))

    def test_selected_alternate_discards_old_table_pressure_in_control(self):
        program = Program(2, (Cell(0, (0,), ((0, 1),), 0, True),), (2,))
        trace = forward(program, (0, 0b10000), 5)
        wishes = ((0, 0), (0, 0), (0b10000, 0b01111))
        state = OptimizerState(program, ((0, 2, 2),))
        retained = propose_coherent_update(state, trace, wishes, (2,), 5, 3)
        invalidated = propose_coherent_update(state, trace, wishes, (2,), 5, 3, invalidate_pressure=True)
        self.assertEqual(retained.program, invalidated.program)
        self.assertEqual(retained.program.cells[0].selectors, 1)
        self.assertEqual(retained.program.cells[0].table, 1)
        self.assertEqual(retained.pressures, ((0, 1, 0),))
        self.assertEqual(invalidated.pressures, ((0, 0, 0),))

    def test_independent_table_and_route_edits_can_be_destructive(self):
        program = Program(2, (Cell(0b10, (0,), ((0, 1),), 0, True),), (2,))
        inputs, target = (0b1000, 0b0110), 0b0110
        trace = forward(program, inputs, 4)
        wishes = ((0, 0), (0, 0), (target ^ 0b1111, target))
        state = initialize_state(program, (2,))
        table_votes = entry_evidence(program, trace, wishes, (2,), 4)
        route_votes = routing_evidence(program, trace, wishes, (2,), 4)
        table_only = propose_update(state, (2,), table_votes, 1, routing_votes=((0,),))
        route_only = propose_update(state, (2,), ((0, 0),), 1, routing_votes=route_votes)
        both_independent = propose_update(state, (2,), table_votes, 1, routing_votes=route_votes)
        coherent = propose_coherent_update(state, trace, wishes, (2,), 4, 1)
        losses = tuple(
            (forward(s.program, inputs, 4)[2] ^ target).bit_count()
            for s in (state, table_only, route_only, both_independent, coherent)
        )
        self.assertEqual(losses, (3, 1, 0, 4, 0))

    def test_locally_coherent_instruction_edits_can_interfere_in_global_commit(self):
        program = Program(1, (Cell(0, (0,)), Cell(0, (0,)), Xor((1, 2))), (3,))
        inputs = (0,)
        trace = forward(program, inputs, 3)
        wishes = consensus_credit(program, trace, (0b111,), 3)
        self.assertEqual(wishes[1:3], ((0, 0b111), (0, 0b111)))
        state = initialize_state(program, (1, 2))
        metrics = CoherentMetrics()
        updated = propose_coherent_update(state, trace, wishes, (1, 2), 3, 1, profile=metrics)
        self.assertEqual(tuple(cell.table for cell in updated.program.cells[:2]), (1, 1))
        self.assertEqual(metrics.local_disagreement_reduction, 6)
        for signal in (1, 2):
            isolated = replace_parameters(program, tables={signal: 1})
            self.assertEqual(forward(isolated, inputs, 3)[3], 0b111)
        self.assertEqual(forward(updated.program, inputs, 3)[3], trace[3])
