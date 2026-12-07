from random import Random
import unittest

from lrp import Cell, Program, batch_mask, forward, pack, select_outputs, truth_table_inputs
from lrp.credit import intervention_forward
from lrp.dag_credit import consensus_credit
from lrp.overparameterization import expand_program, population_counts


def reconvergent_base():
    return Program(
        3,
        (
            Cell(0x96, (0, 1, 2)),
            Cell(0x66, (3, 0, 1)),
            Cell(0xE8, (3, 4, 3)),
        ),
        (5, 4, 2),
    )


class ReplicaArchitectureTests(unittest.TestCase):
    def test_factor_one_recovers_original_routes_and_output_order(self):
        base = reconvergent_base()
        for family in ("independent", "interconnected"):
            for aggregation in ("tree", "flat", "population"):
                architecture = expand_program(base, 1, family, aggregation)
                self.assertEqual(architecture.embed(base), base)
                self.assertEqual(architecture.fixed_count, 0)
                self.assertEqual(architecture.aggregation_depth, 0)

    def test_embeddings_and_all_intended_replica_paths(self):
        base = reconvergent_base()
        inputs = truth_table_inputs(3)
        expected = select_outputs(base, forward(base, inputs, 8))
        for replicas in (3, 9, 27, 81):
            for aggregation in ("tree", "flat", "population"):
                for family in ("independent", "interconnected"):
                    with self.subTest(K=replicas, aggregation=aggregation, family=family):
                        architecture = expand_program(base, replicas, family, aggregation, routing_seed=17)
                        program = architecture.embed(base)
                        trace = forward(program, inputs, 8)
                        self.assertEqual(architecture.predict(trace, 8), expected)
                        self.assertEqual(len(architecture.trainable), replicas * len(base.cells))
                        self.assertEqual(architecture.active_trainable, architecture.trainable)
                        for signal in architecture.role_signals[2]:
                            a, _, c = program.cells[signal - base.n_inputs].sources
                            self.assertEqual(a, c)
                        for population, target in zip(architecture.populations, expected, strict=True):
                            self.assertEqual(tuple(trace[index] for index in population), (target,) * replicas)
                        expected_fixed = len(expected) * (replicas - 1) // 2 if aggregation == "tree" else 0
                        self.assertEqual(architecture.fixed_count, expected_fixed)

    def test_paired_initialization_and_genuine_body_interconnection(self):
        base = reconvergent_base()
        independent = expand_program(base, 9, "independent", routing_seed=17)
        interconnected = expand_program(base, 9, "interconnected", routing_seed=17)
        self.assertEqual(independent.body_component_sizes, (3,) * 9)
        self.assertGreater(max(interconnected.body_component_sizes), 3)
        self.assertNotEqual(independent.template.cells, interconnected.template.cells)
        self.assertEqual(interconnected, expand_program(base, 9, "interconnected", routing_seed=17))
        self.assertEqual(
            tuple(cell.table for cell in independent.initialize(982).cells),
            tuple(cell.table for cell in interconnected.initialize(982).cells),
        )
        rng = Random(982)
        tables = tuple(cell.table for cell in independent.initialize(982).cells)
        self.assertEqual(tables[:27], tuple(rng.randrange(256) for _ in range(27)))
        self.assertEqual(tables[27:], (0xE8,) * independent.fixed_count)

    def test_invalid_replication_and_base_topology(self):
        base = reconvergent_base()
        for replicas in (-1, 2, 5):
            with self.subTest(K=replicas), self.assertRaises(ValueError):
                expand_program(base, replicas)
        architecture = expand_program(base, 3)
        with self.assertRaisesRegex(ValueError, "original base topology"):
            architecture.embed(Program(3, base.cells, (5,)))


class AggregationTests(unittest.TestCase):
    def test_exhaustive_ternary_tree_is_distinct_from_flat_majority(self):
        base = Program(1, (Cell(0, (0, 0, 0)),), (1,))
        architecture = expand_program(base, 9)
        assignments = truth_table_inputs(9)
        overrides = dict(zip(architecture.populations[0], assignments, strict=True))
        trace = intervention_forward(architecture.template, (0,), 512, overrides)

        def tree_value(row):
            local_majorities = [
                sum((row >> slot) & 1 for slot in range(start, start + 3)) >= 2
                for start in (0, 3, 6)
            ]
            return sum(local_majorities) >= 2

        expected = pack(tree_value(row) for row in range(512))
        flat = pack(row.bit_count() >= 5 for row in range(512))
        self.assertEqual(architecture.predict(trace, 512), (expected,))
        self.assertNotEqual(expected, flat)

    def test_exhaustive_flat_predictions_and_pivotal_credit(self):
        base = Program(1, (Cell(0, (0, 0, 0)),), (1,))
        for replicas in (1, 3, 5, 9):
            with self.subTest(K=replicas):
                architecture = expand_program(base, replicas, aggregation="flat")
                batch_size = 1 << replicas
                inputs = truth_table_inputs(replicas)
                overrides = dict(zip(architecture.populations[0], inputs, strict=True))
                trace = intervention_forward(architecture.template, (0,), batch_size, overrides)
                counts = population_counts(architecture, trace, batch_size)
                threshold = replicas // 2 + 1
                expected = pack(row.bit_count() >= threshold for row in range(batch_size))
                self.assertEqual(counts, (tuple(row.bit_count() for row in range(batch_size)),))
                self.assertEqual(architecture.predict(trace, batch_size, counts=counts), (expected,))
                observed = pack(row % 3 != 0 for row in range(batch_size))
                target = pack(row % 5 != 0 for row in range(batch_size))
                expanded, masks = architecture.supervision(trace, (target,), batch_size, observed, counts=counts)
                self.assertEqual(expanded, (target,) * replicas)

                def independent_credit(member, row):
                    votes_zero = (row & ~(1 << member)).bit_count()
                    votes_one = (row | (1 << member)).bit_count()
                    return (votes_zero >= threshold) != (votes_one >= threshold)

                for member, mask in enumerate(masks):
                    expected = pack(independent_credit(member, row) for row in range(batch_size)) & observed
                    self.assertEqual(mask, expected)
                credit = consensus_credit(architecture.template, trace, expanded, batch_size, masks)
                for signal, mask in zip(architecture.populations[0], masks, strict=True):
                    self.assertEqual(credit[signal], (mask & ~target, mask & target))

    def test_factor_three_tree_and_flat_match_trainable_credit(self):
        base = reconvergent_base()
        inputs = truth_table_inputs(3)
        targets = (0xAD, 0xF1, 0x47)
        observed = (0xB5, 0x50, 0x6D)
        result = []
        for aggregation in ("tree", "flat"):
            architecture = expand_program(base, 3, "interconnected", aggregation, routing_seed=18)
            program = architecture.initialize(197)
            trace = forward(program, inputs, 8)
            labels, masks = architecture.supervision(trace, targets, 8, observed)
            credit = consensus_credit(program, trace, labels, 8, masks)
            result.append((
                architecture.predict(trace, 8),
                tuple(credit[index] for index in architecture.trainable),
            ))
        self.assertEqual(result[0], result[1])

    def test_population_hamming_and_held_out_label_isolation(self):
        base = reconvergent_base()
        inputs = truth_table_inputs(3)
        labels = (0xAC, 0x13, 0xFC)
        observed = (0x6D, 0x91, 0x7B)
        hidden_label_changes = tuple(label ^ (255 ^ mask) for label, mask in zip(labels, observed, strict=True))
        for aggregation in ("tree", "flat", "population"):
            with self.subTest(aggregation=aggregation):
                architecture = expand_program(base, 3, aggregation=aggregation)
                program = architecture.initialize(812)
                trace = forward(program, inputs, 8)
                desired, masks = architecture.supervision(trace, labels, 8, observed)
                other_labels, other_masks = architecture.supervision(trace, hidden_label_changes, 8, observed)
                self.assertEqual(masks, other_masks)
                self.assertEqual(
                    consensus_credit(program, trace, desired, 8, masks),
                    consensus_credit(program, trace, other_labels, 8, other_masks),
                )
                if aggregation == "population":
                    packed_loss = sum(
                        ((trace[signal] ^ label) & mask).bit_count()
                        for signal, label, mask in zip(program.outputs, desired, masks, strict=True)
                    )
                    scalar_loss = sum(
                        ((trace[signal] >> row) & 1) != ((label >> row) & 1)
                        for population, label, mask in zip(architecture.populations, labels, observed, strict=True)
                        for signal in population
                        for row in range(8)
                        if (mask >> row) & 1
                    )
                    self.assertEqual(packed_loss, scalar_loss)
                    self.assertTrue(all(mask <= batch_mask(8) for mask in masks))
