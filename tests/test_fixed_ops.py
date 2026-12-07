"""Independent scalar checks for packed count and parity communication."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from lrp import Cell, CountBit, Program, Threshold, Xor, forward, pack, unpack
from lrp.aggregation import count_planes
from lrp.architecture import Model, architecture_summary, load_model, save_model
from lrp.credit import consensus_credit
from lrp.optimization import entry_evidence, initialize_state, propose_update


def _encode(score, encoding):
    return score ^ (score >> 1) if encoding == "gray" else score


def _scalar_node(node, values):
    if isinstance(node, Cell):
        address = sum(value << slot for slot, value in enumerate(values))
        return (node.table >> address) & 1
    score = sum(values)
    if isinstance(node, Xor):
        return score % 2
    if isinstance(node, CountBit):
        return (_encode(score, node.encoding) >> node.bit) & 1
    return int(score >= node.threshold)


class FixedOperationTests(unittest.TestCase):
    def test_binary_and_gray_encode_every_count_without_loss(self):
        for size in (1, 2, 7, 8, 16, 259):
            for encoding in ("binary", "gray"):
                with self.subTest(size=size, encoding=encoding):
                    program = Program(size, tuple(
                        CountBit(tuple(range(size)), bit, encoding) for bit in range(size.bit_length())
                    ), tuple(range(size, size + size.bit_length())))
                    # Row r has exactly r one votes, independent of the engine's count code.
                    votes = tuple(pack(i < row for row in range(size + 1)) for i in range(size))
                    signals = forward(program, votes, size + 1)
                    planes = [unpack(signals[index], size + 1) for index in program.outputs]
                    encoded = [sum(value << bit for bit, value in enumerate(row)) for row in zip(*planes)]
                    self.assertEqual(encoded, [_encode(score, encoding) for score in range(size + 1)])
                    self.assertEqual(len(set(encoded)), size + 1)
                    if encoding == "gray":
                        self.assertTrue(all((a ^ b).bit_count() == 1 for a, b in zip(encoded, encoded[1:])))

    def test_count_bit_credit_matches_every_single_vote_intervention(self):
        for size in (1, 2, 3, 4, 7, 8):
            rows = range(1 << size)
            sources = tuple(range(size))
            votes = tuple(pack((row >> source) & 1 for row in rows) for source in sources)
            desired = tuple(row.bit_count() % 2 for row in rows)
            observed = tuple(row % 3 != 1 for row in rows)
            for encoding in ("binary", "gray"):
                for bit in range(size.bit_length()):
                    with self.subTest(population=size, encoding=encoding, bit=bit):
                        node = CountBit(sources, bit, encoding)
                        program = Program(size, (node,), (size,))
                        trace = forward(program, votes, len(rows))
                        requests = consensus_credit(program, trace, (pack(desired),), len(rows), pack(observed))
                        for source in sources:
                            wants = [0, 0]
                            for row, label, see in zip(rows, desired, observed, strict=True):
                                others = (row & ~(1 << source)).bit_count()
                                output_zero = (_encode(others, encoding) >> bit) & 1
                                output_one = (_encode(others + 1, encoding) >> bit) & 1
                                if see and output_zero != output_one:
                                    wants[int(output_one == label)] |= 1 << row
                            self.assertEqual(requests[source], tuple(wants))

    def test_mixed_scalar_credit_and_conflicts_with_masked_outputs(self):
        nodes = (
            Xor(()), Cell(0x6, (0, 0)), Cell(0x96, (0, 1, 2)),
            CountBit((0, 1, 2), 0), CountBit((0, 1, 2), 1, "gray"),
            Threshold((0, 1, 2), 2), Xor((3, 4, 5, 6)), Xor((7, 8, 9)),
        )
        outputs = (10, 7, 7, 5)
        program = Program(3, nodes, outputs)
        rows = range(8)
        inputs = tuple(pack((row >> index) & 1 for row in rows) for index in range(3))
        desired = (0x52, 0xCC, 0xAA, 0x70)
        observed = (0xB6, 0xAC, 0xC6, 0x52)
        cache = {}
        conflicts = [123]
        with patch("lrp.program.count_planes", wraps=count_planes) as count:
            trace = forward(program, inputs, len(rows), aggregation_cache=cache)
            actual = consensus_credit(
                program, trace, desired, len(rows), observed, aggregation_cache=cache, conflicts=conflicts,
            )
            self.assertEqual(count.call_count, 1)

        expected = [[0, 0] for _ in trace]
        expected_conflict = [0] * len(trace)
        for row in rows:
            scalar_trace = [(row >> index) & 1 for index in range(3)]
            for node in nodes:
                scalar_trace.append(_scalar_node(node, [scalar_trace[index] for index in node.sources]))
            self.assertEqual([signal >> row & 1 for signal in trace], scalar_trace)
            requests = [set() for _ in trace]
            for output, target, mask in zip(outputs, desired, observed, strict=True):
                if mask >> row & 1:
                    requests[output].add(target >> row & 1)
            for index in reversed(range(len(scalar_trace))):
                if len(requests[index]) > 1:
                    expected_conflict[index] |= 1 << row
                    continue
                if not requests[index]:
                    continue
                label = next(iter(requests[index]))
                expected[index][label] |= 1 << row
                if index < program.n_inputs:
                    continue
                node = nodes[index - program.n_inputs]
                for source in set(node.sources):
                    alternatives = tuple(_scalar_node(node, [
                        force if position == source else scalar_trace[position] for position in node.sources
                    ]) for force in (0, 1))
                    if alternatives[0] != alternatives[1]:
                        requests[source].add(alternatives.index(label))
        self.assertEqual(actual, tuple(map(tuple, expected)))
        self.assertEqual(conflicts, expected_conflict)
        self.assertTrue(any(conflicts))

    def test_fixed_nodes_are_never_trainable_and_preserve_metadata(self):
        program = Program(2, (
            Xor(()), Xor((0, 1)), CountBit((0, 1), 1, "gray"), Cell(2, (3,)),
        ), (4, 5))
        model = Model(program, 2, 1, hidden_widths=(2,),
                      metadata={"state_signals": [(0, 1), (4, 5)], "retained": True})
        trainable = program.trainable_signals
        self.assertEqual(trainable, (5,))
        inputs = (0xA, 0xC)
        trace = forward(program, inputs, 4)
        wishes = consensus_credit(program, trace, (0xA, 0xC), 4)
        evidence = entry_evidence(program, trace, wishes, trainable, 4)
        state = propose_update(initialize_state(program, trainable), trainable, evidence, 1)
        self.assertEqual(state.program.cells[:3], program.cells[:3])
        self.assertEqual(len(state.pressures), 1)
        with self.assertRaises(ValueError):
            initialize_state(program, (2,))

        with TemporaryDirectory() as directory:
            path = Path(directory) / "mixed.json"
            save_model(model, path)
            self.assertEqual(json.loads(path.read_text())["format"], "lrp-classifier-v3")
            loaded = load_model(path)
        self.assertEqual(loaded, model)
        self.assertEqual(forward(loaded.program, inputs, 4), trace)
        summary = architecture_summary(loaded)
        self.assertEqual(summary["fixed_operations"], 3)
        self.assertEqual(summary["fixed_count_bits"], 1)
        self.assertEqual(summary["communication_states"][1]["receptive_fields"]["min"], 2)

    def test_fixed_populations_validate_shape(self):
        for sources, coordinate, encoding in (
            ((), 0, "binary"), ((0, 0), 0, "binary"), ((0,), -1, "gray"),
            ((0,), 1, "gray"), ((0,), 0, "illegal"),
        ):
            with self.assertRaises(ValueError):
                CountBit(sources, coordinate, encoding)
        with self.assertRaises(ValueError):
            Xor((0, 0))
        with self.assertRaises(ValueError):
            Program(2, (Xor((2,)),), (2,))
