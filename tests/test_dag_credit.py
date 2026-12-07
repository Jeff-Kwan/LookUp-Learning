from random import Random
import unittest

from lrp import Cell, Program, fit_lut, forward, pack, truth_table_inputs
from lrp.credit import individual_credit, reverse_credit
from lrp.dag_credit import CreditWork, consensus_credit, fit_signed_lut, signed_credit


class DAGCreditTests(unittest.TestCase):
    def check_tree(self, program, inputs, target, size, observed):
        trace = forward(program, inputs, size)
        signed = signed_credit(program, trace, (target,), size, observed)
        consensus = consensus_credit(program, trace, (target,), size, observed)
        expected = reverse_credit(program, inputs, target, size, observed)
        for index, cell in enumerate(program.cells, program.n_inputs):
            with self.subTest(index=index):
                reference = expected.get(index)
                zero, one = (reference.wants_zero, reference.wants_one) if reference else (0, 0)
                delta = tuple(((one >> j) & 1) - ((zero >> j) & 1) for j in range(size))
                self.assertEqual(signed[index], delta)
                self.assertEqual(consensus[index], (zero, one))
                routed = tuple(trace[source] for source in cell.sources)
                old_fit, _ = fit_lut(*routed, zero, one, cell.table, (1 << size) - 1)
                new_fit, _ = fit_signed_lut(*routed, signed[index], cell.table, size)
                packed_fit, _ = fit_lut(
                    *routed, *consensus[index], cell.table, (1 << size) - 1
                )
                self.assertEqual(new_fit, old_fit)
                self.assertEqual(packed_fit, old_fit)

    def test_every_table_on_a_tree_with_repeated_slots_and_unused_cell(self):
        inputs = truth_table_inputs(3)
        for table in range(256):
            for sources, observed in (((3, 4, 3), 0xBE), ((3, 4, 2), 0xFF)):
                program = Program(
                    3,
                    (Cell(0x96, (0, 1, 2)), Cell(0xCC, (0, 1, 2)),
                     Cell(table, sources), Cell(0xFF, (0, 1, 2))),
                    (5,),
                )
                with self.subTest(table=table, sources=sources):
                    self.check_tree(program, inputs, 0x6D, 8, observed)

    def test_random_trees_with_skip_routes_and_wider_partial_batches(self):
        rng = Random(3913)
        for size in (7, 65, 129):
            for depth in range(1, 6):
                inputs = tuple(rng.getrandbits(size) for _ in range(3))
                cells = tuple(
                    Cell(rng.randrange(256), (index + 2, 1, 2)) for index in range(depth)
                )
                program = Program(3, cells, (2 + depth,))
                self.check_tree(
                    program, inputs, rng.getrandbits(size), size, rng.getrandbits(size)
                )

    def test_direct_hidden_supervision_and_distinct_fanout(self):
        program = Program(
            1,
            (Cell(0xAA, (0, 0, 0)), Cell(0xAA, (1, 1, 1)), Cell(0xAA, (1, 0, 1))),
            (1, 2, 3),
        )
        trace = forward(program, (0b0010,), 4)
        # Unanimous +++, unequal +--, equal +-, and wholly unobserved.
        targets = (0b0111, 0b0001, 0b1001)
        observed = (0b0111, 0b0111, 0b0011)
        signed = signed_credit(program, trace, targets, 4, observed)
        work = CreditWork()
        consensus = consensus_credit(program, trace, targets, 4, observed, work=work)
        self.assertEqual(signed[1], (3, -1, 0, 0))
        self.assertEqual(consensus[1], (0, 1))
        self.assertEqual(signed[0], signed[1])
        self.assertEqual(consensus[0], consensus[1])
        self.assertEqual(work.cancelled_requests, 2)

        independent_costs = [
            individual_credit(
                Program(program.n_inputs, program.cells, (output,)), (0b0010,),
                target, 4, mask, cells=(1,),
            )[1]
            for output, target, mask in zip(program.outputs, targets, observed, strict=True)
        ]
        self.assertEqual(
            signed[1],
            tuple(
                sum(((cost.error_zero >> j) & 1) - ((cost.error_one >> j) & 1)
                    for cost in independent_costs)
                for j in range(4)
            ),
        )

        changed_held_out = tuple(target ^ (15 ^ mask) for target, mask in zip(targets, observed))
        self.assertEqual(signed_credit(program, trace, changed_held_out, 4, observed), signed)
        self.assertEqual(consensus_credit(program, trace, changed_held_out, 4, observed), consensus)

    def test_conflict_resolution_remains_deferred_with_duplicate_outputs(self):
        program = Program(1, (Cell(0xAA, (0, 0, 0)),), (1, 1, 1))
        trace = forward(program, (0,), 1)
        self.assertEqual(signed_credit(program, trace, (1, 0, 1), 1), ((1,), (1,)))
        self.assertEqual(consensus_credit(program, trace, (1, 0, 1), 1), ((0, 0), (0, 0)))

    def test_reconvergent_xor_and_and_have_spurious_and_missing_credit(self):
        branch = (Cell(0xAA, (0, 0, 0)), Cell(0xAA, (1, 0, 0)), Cell(0xAA, (1, 0, 0)))
        for table, real, approximate in ((0x66, 0, 2), (0x88, 1, 0)):
            program = Program(1, (*branch, Cell(table, (2, 3, 0))), (4,))
            trace = forward(program, (0,), 1)
            reference = individual_credit(program, (0,), 1, 1, cells=(1,))[1]
            self.assertEqual(reference.error_zero - reference.error_one, real)
            self.assertEqual(signed_credit(program, trace, (1,), 1)[1], (approximate,))
            packed = consensus_credit(program, trace, (1,), 1)
            self.assertEqual(packed[1], (0, int(approximate > 0)))

    def test_random_dag_signed_credit_matches_explicit_scalar_paths(self):
        rng = Random(3915)
        size, n_inputs, n_cells = 7, 3, 9
        for _ in range(24):
            cells = tuple(
                Cell(rng.randrange(256), tuple(rng.randrange(index) for _ in range(3)))
                for index in range(n_inputs, n_inputs + n_cells)
            )
            outputs = (5, 9, 11, 11)
            program = Program(n_inputs, cells, outputs)
            inputs = tuple(rng.getrandbits(size) for _ in range(n_inputs))
            targets = tuple(rng.getrandbits(size) for _ in outputs)
            observed = tuple(rng.getrandbits(size) for _ in outputs)
            trace = forward(program, inputs, size)
            reference = []
            for row in range(size):
                bits = [(signal >> row) & 1 for signal in trace]
                sums = [0] * len(trace)
                paths = [
                    (signal, 2 * ((target >> row) & 1) - 1)
                    for signal, target, mask in zip(outputs, targets, observed)
                    if (mask >> row) & 1
                ]
                while paths:
                    signal, contribution = paths.pop()
                    sums[signal] += contribution
                    if signal < n_inputs:
                        continue
                    cell = cells[signal - n_inputs]
                    for source in set(cell.sources):
                        pattern_zero = sum(
                            bits[index] << slot for slot, index in enumerate(cell.sources)
                            if index != source
                        )
                        pattern_one = pattern_zero + sum(
                            1 << slot for slot, index in enumerate(cell.sources) if index == source
                        )
                        zero = (cell.table >> pattern_zero) & 1
                        one = (cell.table >> pattern_one) & 1
                        delta = one - zero
                        if delta:
                            paths.append((source, contribution * delta))
                reference.append(sums)
            actual = signed_credit(program, trace, targets, size, observed)
            self.assertEqual(actual, tuple(zip(*reference)))

    def test_signed_path_counts_exceed_fixed_width_without_overflow(self):
        routes = (0, 1, 2)
        cells = []
        for _ in range(42):
            start = 3 + len(cells)
            cells.extend(Cell(0xFE, routes) for _ in range(3))
            routes = (start, start + 1, start + 2)
        program = Program(3, (*cells, Cell(0xFE, routes)), (3 + len(cells),))
        trace = forward(program, (0, 0, 0), 1)
        magnitude = 3 ** 41
        self.assertGreater(magnitude, 2 ** 64)
        self.assertEqual(signed_credit(program, trace, (1,), 1)[3], (magnitude,))
        self.assertEqual(consensus_credit(program, trace, (1,), 1)[3], (0, 1))

    def test_external_output_and_empty_program(self):
        program = Program(1, (), (0,))
        trace = forward(program, (0b10,), 2)
        self.assertEqual(signed_credit(program, trace, (1,), 2), ((1, -1),))
        self.assertEqual(consensus_credit(program, trace, (1,), 2), ((2, 1),))
        empty = Program(0, (), ())
        self.assertEqual(signed_credit(empty, (), (), 1), ())
        self.assertEqual(consensus_credit(empty, (), (), 1), ())

    def test_validation(self):
        program = Program(1, (Cell(0xAA, (0, 0, 0)),), (1,))
        for credit in (signed_credit, consensus_credit):
            with self.assertRaisesRegex(ValueError, "one packed signal"):
                credit(program, (0, 0), (), 1)
            with self.assertRaisesRegex(ValueError, "complete|all external"):
                credit(program, (0,), (1,), 1)
            with self.assertRaisesRegex(ValueError, "observation masks"):
                credit(program, (0, 0), (1,), 1, (1, 1))
            with self.assertRaisesRegex(ValueError, "observation mask"):
                credit(program, (0, 0), (1,), 1, (2,))


class SignedFittingTests(unittest.TestCase):
    def test_fit_retains_magnitude_and_ties(self):
        # Pattern zero has +7 against two -2 votes. Pattern one ties.
        self.assertEqual(
            fit_signed_lut(0b11000, 0, 0, (7, -2, -2, -4, 4), 0x82, 5),
            (0x83, (3, 0, 0, 0, 0, 0, 0, 0)),
        )

    def test_random_fits_maximize_the_frozen_linear_objective(self):
        rng = Random(3914)
        for _ in range(30):
            size = 31
            patterns = tuple(rng.randrange(8) for _ in range(size))
            inputs = tuple(pack((pattern >> bit) & 1 for pattern in patterns) for bit in range(3))
            credit = tuple(rng.choice((-10, -2, -1, 0, 0, 0, 1, 2, 10, 2 ** 71))
                           for _ in range(size))
            existing = rng.randrange(256)
            actual, evidence = fit_signed_lut(*inputs, credit, existing, size)

            def objective(table):
                return sum(((table >> p) & 1) * g for p, g in zip(patterns, credit))

            self.assertEqual(objective(actual), max(map(objective, range(256))))
            for pattern, total in enumerate(evidence):
                expected = sum(g for p, g in zip(patterns, credit) if p == pattern)
                self.assertEqual(total, expected)
                if not total:
                    self.assertEqual((actual >> pattern) & 1, (existing >> pattern) & 1)

    def test_credit_must_be_integer_and_match_batch_size(self):
        with self.assertRaisesRegex(ValueError, "one signed integer"):
            fit_signed_lut(0, 0, 0, (1,), 0, 2)
        with self.assertRaisesRegex(TypeError, "credit value"):
            fit_signed_lut(0, 0, 0, (0.5,), 0, 1)
