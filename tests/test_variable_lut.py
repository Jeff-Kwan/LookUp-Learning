from random import Random
import unittest

from lrp import (
    Cell, Program, Threshold, batch_mask, eval_lut_scalar_variable, eval_lut_variable, forward,
    truth_table_inputs,
)
from lrp.credit import consensus_credit
from lrp.optimization import entry_evidence, initialize_state, propose_update


def scalar_lookup(table, inputs):
    return (table >> sum(value * (2 ** slot) for slot, value in enumerate(inputs))) & 1


class VariableLUTTests(unittest.TestCase):
    def test_indexing_matches_scalar_on_all_patterns(self):
        rng = Random(60601)
        for arity in range(1, 7):
            table_bits = 1 << arity
            size = table_bits
            packed = truth_table_inputs(arity)
            tables = (0, (1 << table_bits) - 1, *(rng.getrandbits(table_bits) for _ in range(10)))
            for table in tables:
                self.assertEqual(eval_lut_variable(table, packed, batch_mask(size)), table)
                for row in range(size):
                    inputs = tuple((column >> row) & 1 for column in packed)
                    self.assertEqual(eval_lut_scalar_variable(table, inputs), scalar_lookup(table, inputs))

    def test_packed_intervention_with_repeated_slots_and_held_out_rows(self):
        rng = Random(60602)
        size = 71
        mask = batch_mask(size)
        for arity in range(1, 7):
            for trial in range(4):
                # Trials cover both distinct routes and repeated source slots.
                sources = tuple(range(arity)) if trial % 2 == 0 else tuple(
                    rng.randrange(max(1, arity - 1)) for _ in range(arity)
                )
                with self.subTest(arity=arity, sources=sources):
                    table = rng.getrandbits(1 << arity)
                    program = Program(arity, (Cell(table, sources),), (arity,))
                    packed = tuple(rng.getrandbits(size) for _ in range(arity))
                    observed, target = rng.getrandbits(size), rng.getrandbits(size)
                    trace = forward(program, packed, size)
                    credit = consensus_credit(program, trace, (target,), size, observed)
                    hidden = [[0, 0] for _ in range(arity)]
                    for row in range(size):
                        bits = tuple((column >> row) & 1 for column in packed)
                        self.assertEqual(trace[-1] >> row & 1, scalar_lookup(table, [bits[s] for s in sources]))
                        if not (observed >> row & 1):
                            continue
                        want = target >> row & 1
                        for source in set(sources):
                            outcomes = tuple(
                                scalar_lookup(table, [value if s == source else bits[s] for s in sources])
                                for value in (0, 1)
                            )
                            if outcomes[0] != outcomes[1]:
                                hidden[source][outcomes.index(want)] |= 1 << row
                    self.assertEqual(credit[:-1], tuple(map(tuple, hidden)))
                    holdout_relabeled = (target ^ (mask ^ observed),)
                    self.assertEqual(consensus_credit(program, trace, holdout_relabeled, size, observed), credit)

    def test_popcount_evidence_and_h1_on_sparse_patterns(self):
        rng = Random(60603)
        size = 73
        cells = tuple(
            Cell(rng.getrandbits(1 << arity), tuple(slot // 2 for slot in range(arity)))
            for arity in range(1, 7)
        )
        program = Program(3, cells, tuple(range(3, 9)))
        packed = tuple(rng.getrandbits(size) for _ in range(3))
        trace = forward(program, packed, size)
        targets = tuple(rng.getrandbits(size) for _ in cells)
        observed = tuple(rng.getrandbits(size) for _ in cells)
        prefs = consensus_credit(program, trace, targets, size, observed)
        evidence = entry_evidence(program, trace, prefs, program.trainable_signals, size)
        initial = initialize_state(program, program.trainable_signals)
        updated = propose_update(initial, program.trainable_signals, evidence, 1)
        self.assertEqual(initial.pressures, updated.pressures)
        for offset, cell in enumerate(cells):
            want_zero, want_one = prefs[offset + 3]
            counts = [[0, 0] for _ in range(cell.parameter_bits)]
            for row in range(size):
                pattern = sum(((packed[source] >> row) & 1) * 2**slot for slot, source in enumerate(cell.sources))
                counts[pattern][0] += (want_zero >> row) & 1
                counts[pattern][1] += (want_one >> row) & 1

            self.assertEqual(evidence[offset], tuple(one - zero for zero, one in counts))
            expected = 0
            for pattern, (zero, one) in enumerate(counts):
                chosen = (cell.table >> pattern) & 1 if zero == one else int(one > zero)
                expected |= chosen << pattern
            self.assertEqual(updated.program.cells[offset].table, expected)
            if offset > 0:
                self.assertIn([0, 0], counts)

    def test_mixed_realization_updates_only_lut_signals_on_one_trace(self):
        program = Program(
            2,
            (Cell(0, (0,)), Threshold((2,), 1), Cell(0x6, (3, 1))),
            (4,),
        )
        self.assertEqual(program.trainable_signals, (2, 4))
        trace = forward(program, (0b1010, 0b1100), 4)
        wishes = consensus_credit(program, trace, (0b0011,), 4)
        state = initialize_state(program, program.trainable_signals)
        self.assertEqual(state.pressures, ((0, 0), (0, 0, 0, 0)))
        with self.assertRaisesRegex(ValueError, "trainable LUT"):
            initialize_state(program, (3,))
        evidence = entry_evidence(program, trace, wishes, program.trainable_signals, 4)
        # Output wishes reflect the old threshold trace and propagate to the
        # leftmost LUT in that same trace. The fixed threshold is never fitted.
        self.assertEqual(evidence, ((2, 2), (2, 0, -2, 0)))
        updated = propose_update(state, program.trainable_signals, evidence, 1)
        self.assertEqual(updated.program.cells[0].table, 3)
        self.assertIs(updated.program.cells[1], program.cells[1])
        self.assertEqual(updated.program.cells[2].table, 0x3)

    def test_supports_64_bit_tables_and_rejects_oversized_tables(self):
        cell = Cell(1 << 63, (0,) * 6)
        self.assertEqual(cell.parameter_bits, 64)
        self.assertEqual(forward(Program(1, (cell,), (1,)), (1,), 1), (1, 1))
        for arity in range(1, 7):
            table = 1 << (1 << arity)
            with self.assertRaisesRegex(ValueError, "fit"):
                Cell(table, (0,) * arity)
            with self.assertRaisesRegex(ValueError, "fit"):
                eval_lut_variable(table, (0,) * arity, 1)
