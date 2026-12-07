from random import Random
import unittest

from lrp import Cell, Program, eval_lut_scalar, forward
from lrp.credit import consensus_credit
from lrp.optimization import entry_evidence


def scalar_requests(program, row, wanted, observed):
    signals = list(row)
    for cell in program.cells:
        signals.append(eval_lut_scalar(cell.table, *(signals[i] for i in cell.sources)))
    requests = [set() for _ in signals]
    for index, value, keep in zip(program.outputs, wanted, observed, strict=True):
        if keep:
            requests[index].add(value)
    for offset in reversed(range(len(program.cells))):
        wishes = requests[program.n_inputs + offset]
        if len(wishes) != 1:
            continue
        target = next(iter(wishes))
        cell = program.cells[offset]
        for source in set(cell.sources):
            outcomes = [
                eval_lut_scalar(
                    cell.table,
                    *(forced if index == source else signals[index] for index in cell.sources),
                )
                for forced in (0, 1)
            ]
            if outcomes[0] != outcomes[1]:
                requests[source].add(outcomes.index(target))
    return tuple(next(iter(values)) if len(values) == 1 else None for values in requests)


class ConsensusTests(unittest.TestCase):
    def test_random_dag_matches_scalar_rule_with_masked_duplicate_outputs(self):
        rng = Random(5518)
        for size in (7, 65, 129):
            for _ in range(8):
                inputs = tuple(rng.getrandbits(size) for _ in range(3))
                cells = tuple(
                    Cell(rng.randrange(256), tuple(rng.randrange(index) for _ in range(3)))
                    for index in range(3, 13)
                )
                program = Program(3, cells, (0, 8, 12, 12))
                targets = tuple(rng.getrandbits(size) for _ in program.outputs)
                observed = tuple(rng.getrandbits(size) for _ in program.outputs)
                trace = forward(program, inputs, size)
                actual = consensus_credit(program, trace, targets, size, observed)
                for row in range(size):
                    expected = scalar_requests(
                        program, [(v >> row) & 1 for v in inputs],
                        [(v >> row) & 1 for v in targets], [(v >> row) & 1 for v in observed],
                    )
                    self.assertEqual(
                        [(bool(zero & (1 << row)), bool(one & (1 << row))) for zero, one in actual],
                        [(target == 0, target == 1) for target in expected],
                    )
                relabeled = tuple(
                    target ^ (((1 << size) - 1) ^ mask)
                    for target, mask in zip(targets, observed, strict=True)
                )
                self.assertEqual(actual, consensus_credit(program, trace, relabeled, size, observed))

    def test_all_repeated_slots_respond_as_one_signal(self):
        program = Program(1, (Cell(0x66, (0, 0, 0)),), (1,))
        trace = forward(program, (0b0101,), 4)
        self.assertEqual(consensus_credit(program, trace, (15,), 4), ((0, 0), (0, 15)))

    def test_duplicate_outputs_resolve_conflicts_after_aggregation(self):
        program = Program(1, (Cell(0xAA, (0, 0, 0)),), (1, 1, 1))
        self.assertEqual(consensus_credit(program, forward(program, (0,), 1), (1, 0, 1), 1),
                         ((0, 0), (0, 0)))

    def test_popcount_evidence_matches_scalar_count_per_pattern(self):
        program = Program(3, (Cell(0, (0, 1, 2)), Cell(0, (3, 1, 1))), (3, 4))
        size = 73
        rng = Random(5519)
        inputs = tuple(rng.getrandbits(size) for _ in range(3))
        trace = forward(program, inputs, size)
        preferences = consensus_credit(program, trace, (rng.getrandbits(size), rng.getrandbits(size)), size)
        expected = [[0] * 8 for _ in program.cells]
        for j, cell in enumerate(program.cells):
            zero, one = preferences[j + program.n_inputs]
            for row in range(size):
                pattern = sum(((trace[source] >> row) & 1) << slot for slot, source in enumerate(cell.sources))
                expected[j][pattern] += ((one >> row) & 1) - ((zero >> row) & 1)
        self.assertEqual(entry_evidence(program, trace, preferences, (3, 4), size),
                         tuple(tuple(values) for values in expected))
