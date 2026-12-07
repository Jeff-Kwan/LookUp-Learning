import random
import unittest

from lrp import Cell, Program, pack
from lrp.joint import joint_credit, relational_credit


def _scalar(program, inputs, overrides):
    """Run one example without the packed evaluator."""
    signals = list(inputs)
    for signal, cell in enumerate(program.cells, program.n_inputs):
        if signal in overrides:
            signals.append(overrides[signal])
        else:
            a, b, c = (signals[source] for source in cell.sources)
            signals.append((cell.table >> (a + 2 * b + 4 * c)) & 1)
    return signals


def _three_cut_gate(table):
    return Program(
        3,
        (
            Cell(0xAA, (0, 0, 0)),
            Cell(0xAA, (1, 1, 1)),
            Cell(0xAA, (2, 2, 2)),
            Cell(table, (3, 4, 5)),
        ),
        (6,),
    )


class JointCreditTests(unittest.TestCase):
    def test_coordination_diagnostics(self):
        cases = (
            (0x80, (0, 0, 0), 1, 0, 3, 1, (1, 1, 1)),
            (0x96, (0, 0, 0), 1, 0, 1, 3, (1, 0, 0)),
            (0xE8, (0, 0, 0), 1, 0, 2, 3, (1, 1, 0)),
            (0xCA, (0, 1, 0), 1, 0, 1, 2, (1, 1, 0)),
            (0x00, (1, 0, 1), 1, 1, 0, 1, (1, 0, 1)),
        )
        for table, inputs, target, loss, distance, ties, chosen in cases:
            with self.subTest(table=hex(table)):
                result = joint_credit(_three_cut_gate(table), inputs, target, 1, (3, 4, 5))
                self.assertEqual((result.loss, result.distance), (loss, distance))
                self.assertEqual(result.optimal_counts, (ties,))
                self.assertEqual(result.target_signals, chosen)
                self.assertEqual((result.evaluated_assignments, result.packed_lut_evaluations), (8, 12))

    def test_matches_independent_scalar_on_random_dags(self):
        randomizer = random.Random(1412)
        size = 71
        cut = (5, 3, 4)
        for trial in range(12):
            with self.subTest(trial=trial):
                layers = [
                    Cell(randomizer.randrange(256), tuple(randomizer.randrange(3) for _ in range(3)))
                    for _ in cut
                ]
                for index in range(6, 11):
                    sources = tuple(randomizer.randrange(index) for _ in range(3))
                    layers.append(Cell(randomizer.randrange(256), sources))
                program = Program(3, tuple(layers), (10,))
                inputs = tuple(randomizer.getrandbits(size) for _ in range(3))
                target = randomizer.getrandbits(size)
                observed = randomizer.getrandbits(size)
                result = joint_credit(program, inputs, target, size, cut, observed)

                chosen_rows = [[] for _ in cut]
                counts = []
                total_loss = 0
                total_distance = 0
                costs = [0] * (1 << len(cut))
                for row in range(size):
                    input_bits = tuple((signal >> row) & 1 for signal in inputs)
                    originals = _scalar(program, input_bits, {})
                    current = tuple(originals[signal] for signal in cut)
                    if (observed >> row) & 1:
                        objectives = []
                        for code in range(1 << len(cut)):
                            bits = tuple((code >> index) & 1 for index in range(len(cut)))
                            modified = _scalar(program, input_bits, dict(zip(cut, bits, strict=True)))
                            error = modified[10] ^ ((target >> row) & 1)
                            costs[code] |= error << row
                            distance = sum(a != b for a, b in zip(bits, current, strict=True))
                            objectives.append((error, distance))
                        best = min(objectives)
                        total_loss += best[0]
                        total_distance += best[1]
                        counts.append(objectives.count(best))
                        code = objectives.index(best)
                        selected = tuple((code >> index) & 1 for index in range(len(cut)))
                    else:
                        counts.append(0)
                        selected = current
                    for column, bit in zip(chosen_rows, selected, strict=True):
                        column.append(bit)
                targets = tuple(pack(column) for column in chosen_rows)
                self.assertEqual(result.target_signals, targets)
                self.assertEqual(result.wants_zero, tuple(observed & ~col for col in targets))
                self.assertEqual(result.wants_one, tuple(observed & col for col in targets))
                self.assertEqual((result.loss, result.distance), (total_loss, total_distance))
                self.assertEqual(result.optimal_counts, tuple(counts))
                self.assertEqual(result.cost_masks, tuple(costs))

    def test_cut_validation_and_budget(self):
        program = _three_cut_gate(0x96)
        for cut in ((0,), (3, 3), (3, 6), (7,)):
            with self.subTest(cut=cut), self.assertRaises(ValueError):
                joint_credit(program, (0, 0, 0), 1, 1, cut)
        with self.assertRaisesRegex(ValueError, "budget"):
            joint_credit(program, (0, 0, 0), 1, 1, (3, 4, 5), assignment_budget=7)
        result = joint_credit(program, (0, 0, 0), 1, 1, (3, 4, 5), assignment_budget=8)
        self.assertEqual(result.evaluated_assignments, 8)

    def test_empty_cut_and_empty_observations(self):
        program = _three_cut_gate(0x96)
        empty = joint_credit(program, (0, 0, 0), 1, 1, ())
        self.assertEqual((empty.loss, empty.distance, empty.evaluated_assignments), (1, 0, 1))
        self.assertEqual(empty.optimal_counts, (1,))
        unobserved = joint_credit(program, (1, 0, 1), 1, 1, (3, 4, 5), 0)
        self.assertEqual(unobserved.target_signals, (1, 0, 1))
        self.assertEqual(unobserved.wants_zero, (0, 0, 0))
        self.assertEqual(unobserved.wants_one, (0, 0, 0))
        self.assertEqual(unobserved.cost_masks, (0,) * 8)
        self.assertEqual(unobserved.optimal_counts, (0,))


class RelationalCreditTests(unittest.TestCase):
    def assert_matches_joint(self, program, inputs, target, size, cut, observed):
        exact = joint_credit(program, inputs, target, size, cut, observed)
        relational = relational_credit(program, inputs, target, size, cut, observed)
        self.assertEqual((relational.loss, relational.distance), (exact.loss, exact.distance))
        self.assertEqual(relational.optimal_counts, exact.optimal_counts)
        self.assertEqual(relational.evaluated_assignments, 0)
        self.assertEqual(relational.packed_lut_evaluations, len(program.cells))
        self.assertEqual(relational.cost_masks, ())

        # Check that reconstructed bits attain the objectives independently per row.
        for row in range(size):
            bits = tuple((column >> row) & 1 for column in inputs)
            current = _scalar(program, bits, {})
            proposed = {
                signal: (column >> row) & 1
                for signal, column in zip(cut, relational.target_signals, strict=True)
            }
            if not observed & (1 << row):
                self.assertEqual(proposed, {signal: current[signal] for signal in cut})
                continue
            oracle_targets = tuple((column >> row) & 1 for column in exact.target_signals)
            optimal_distance = sum(
                current[signal] != value for signal, value in zip(cut, oracle_targets, strict=True)
            )
            candidate_distance = sum(current[signal] != proposed[signal] for signal in cut)
            output = program.outputs[0]
            oracle_outputs = _scalar(program, bits, dict(zip(cut, oracle_targets, strict=True)))
            candidate_outputs = _scalar(program, bits, proposed)
            self.assertEqual(candidate_outputs[output], oracle_outputs[output])
            self.assertEqual(candidate_distance, optimal_distance)

    def test_all_tables_against_enumeration(self):
        for table in range(256):
            with self.subTest(table=table):
                self.assert_matches_joint(
                    _three_cut_gate(table), (0xAA, 0xCC, 0xF0), 0x69, 8, (4, 3, 5), 0xFF
                )

    def test_random_multilevel_trees_with_fixed_boundaries(self):
        randomizer = random.Random(1413)
        size = 19
        for trial in range(20):
            with self.subTest(trial=trial):
                gates = [
                    Cell(randomizer.randrange(256), sources)
                    for sources in (
                        (0, 1, 2), (1, 1, 2), (0, 0, 0), (2, 0, 1),
                        (3, 4, 0), (5, 6, 6), (7, 8, 2),
                    )
                ]
                program = Program(3, tuple(gates), (9,))
                inputs = tuple(randomizer.getrandbits(size) for _ in range(3))
                target = randomizer.getrandbits(size)
                observed = randomizer.getrandbits(size)
                for cut in ((3, 4, 5, 6), (5, 7), (8,), (), (9,)):
                    self.assert_matches_joint(program, inputs, target, size, cut, observed)

    def test_rejects_cut_dependent_reconvergence(self):
        program = Program(
            1,
            (
                Cell(0xAA, (0, 0, 0)),
                Cell(0xAA, (1, 1, 1)),
                Cell(0xAA, (1, 1, 1)),
                Cell(0x66, (2, 3, 0)),
            ),
            (4,),
        )
        with self.assertRaisesRegex(ValueError, "distinct consumers"):
            relational_credit(program, (1,), 1, 1, (1,))
        self.assert_matches_joint(program, (1,), 1, 1, (2,), 1)

    def test_cut_signal_outside_output_ancestry_stays_fixed(self):
        program = Program(1, (Cell(0xAA, (0, 0, 0)),), (0,))
        self.assert_matches_joint(program, (0b0011,), 0b1100, 4, (1,), 0b1011)
        self.assert_matches_joint(program, (0b0011,), 0b1100, 4, (1,), 0)
