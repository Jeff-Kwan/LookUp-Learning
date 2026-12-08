"""Independent scalar and global intervention checks for packed majority."""

from random import Random
import unittest

from lrp.architecture import Model
from lrp.bitvectors import pack
from lrp.credit import CreditMetrics, consensus_credit, majority_masks
from lrp.interventions import compare_intervention_credit, exact_intervention_deltas
from lrp.program import Cell, CountBit, Program, Threshold, Xor, forward


def _scalar_node(node, inputs):
    if isinstance(node, Cell):
        pattern = sum(value << index for index, value in enumerate(inputs))
        return (node.table >> pattern) & 1
    votes = sum(inputs)
    if isinstance(node, Xor):
        return votes % 2
    if isinstance(node, Threshold):
        return int(votes >= node.threshold)
    code = votes ^ (votes >> 1) if node.encoding == "gray" else votes
    return (code >> node.bit) & 1


def _reference(program, row, goals, observed, rule):
    values = list(row)
    for node in program.cells:
        values.append(_scalar_node(node, [values[source] for source in node.sources]))
    votes = [[0, 0] for _ in values]
    preference = [None] * len(values)
    for signal, target, keep in zip(program.outputs, goals, observed, strict=True):
        if keep:
            votes[signal][target] += 1
    for signal in range(len(values) - 1, -1, -1):
        zero, one = votes[signal]
        if zero == one or (rule == "consensus" and zero and one):
            continue
        if rule == "supermajority" and max(zero, one) < 2 * min(zero, one):
            continue
        target = int(one > zero)
        preference[signal] = target
        if signal < program.n_inputs:
            continue
        node = program.cells[signal - program.n_inputs]
        for source in set(node.sources):
            alternatives = [_scalar_node(node, [
                forced if slot == source else values[slot] for slot in node.sources
            ]) for forced in (0, 1)]
            if alternatives[0] != alternatives[1]:
                votes[source][alternatives.index(target)] += 1
    return preference, votes


class PackedMajorityTests(unittest.TestCase):
    def test_packed_counts_keep_multiplicity_until_final_comparison(self):
        self.assertEqual(majority_masks(((1, 0), (1, 0), (0, 1), (0, 1))), (0, 0))
        self.assertEqual(majority_masks(((0, 1),) * 7 + ((1, 0),)), (0, 1))
        self.assertEqual(majority_masks(((1, 0),) * 5 + ((0, 1),) * 2), (1, 0))
        self.assertEqual(majority_masks(()), (0, 0))
        rng = Random(8817)
        size = 129
        pairs = []
        for _ in range(257):
            zero = rng.getrandbits(size)
            pairs.append((zero, rng.getrandbits(size) & ~zero))
        weights = [sum(((one >> row) & 1) - ((zero >> row) & 1) for zero, one in pairs)
                   for row in range(size)]
        reference = pack(v < 0 for v in weights), pack(v > 0 for v in weights)
        self.assertEqual(majority_masks(pairs), reference)

    def test_supermajority_at_inclusive_ratio_boundaries_and_wide_carries(self):
        pairs = (
            (0, 0), (1, 0), (0, 1), (1, 2), (2, 1), (2, 3), (3, 2), (3, 3),
            (128, 256), (256, 128), (256, 256), (257, 512), (512, 257), (256, 511), (511, 256),
        )
        n_messages = max(sum(pair) for pair in pairs)
        program = Program(1, (), (0,) * n_messages)
        masks = tuple(pack(index < a + b for a, b in pairs) for index in range(n_messages))
        targets = tuple(pack(a <= index < a + b for a, b in pairs) for index in range(n_messages))
        metrics = CreditMetrics()
        conflicts = []
        result = consensus_credit(
            program, (0,), targets, len(pairs), masks,
            merge="supermajority", metrics=metrics, conflicts=conflicts,
        )
        self.assertEqual(result, ((pack(a > 0 and a >= 2 * b for a, b in pairs),
                                  pack(b > 0 and b >= 2 * a for a, b in pairs)),))
        self.assertEqual(conflicts, [pack(a > 0 and b > 0 for a, b in pairs)])
        self.assertEqual(metrics.ties, [2])  # A positive 3:3 and 256:256 only.
        self.assertEqual(metrics.recovered, [4])
        self.assertEqual(metrics.abstained_conflicts, [8])
        self.assertGreaterEqual(metrics.peak_count_planes, 20)

    def test_scalar_reference_for_mixed_dag_with_masked_and_duplicate_supervision(self):
        program = Program(3, (
            Cell(0x6, (0, 0)), Cell(0x96, (0, 1, 2)), Cell(0xA8, (4, 3, 1)),
            Xor((4, 5)), Threshold((0, 4, 6), 2), CountBit((1, 4, 5), 1),
            CountBit((1, 4, 5), 0, "gray"), Xor((5, 7, 8, 9)),
            Cell(0x96, (0, 0, 10)), Cell(2, (4,)), Xor(()),
        ), (0, 5, 6, 6, 8, 9, 10, 11, 12, 13))
        rng = Random(8961)
        for size in (1, 7, 65, 129):
            inputs = tuple(rng.getrandbits(size) for _ in range(program.n_inputs))
            targets = tuple(rng.getrandbits(size) for _ in program.outputs)
            observed = tuple(rng.getrandbits(size) for _ in program.outputs)
            trace = forward(program, inputs, size)
            for rule in ("consensus", "majority", "supermajority"):
                metrics = CreditMetrics()
                conflicts = []
                actual = consensus_credit(
                    program, trace, targets, size, observed, merge=rule, conflicts=conflicts, metrics=metrics,
                )
                self.assertEqual(actual, consensus_credit(program, trace, targets, size, observed, merge=rule))
                zero_counts = [0] * len(trace)
                one_counts = [0] * len(trace)
                ties = [0] * len(trace)
                recovered = [0] * len(trace)
                for index in range(size):
                    expected, votes = _reference(
                        program, [(signal >> index) & 1 for signal in inputs],
                        [(target >> index) & 1 for target in targets],
                        [(mask >> index) & 1 for mask in observed], rule,
                    )
                    bits = [(bool(zero & (1 << index)), bool(one & (1 << index))) for zero, one in actual]
                    self.assertEqual(bits, [(v == 0, v == 1) for v in expected])
                    for signal, (zero, one) in enumerate(votes):
                        both = bool(zero and one)
                        self.assertEqual(bool(conflicts[signal] & (1 << index)), both)
                        zero_counts[signal] += zero
                        one_counts[signal] += one
                        ties[signal] += both and zero == one
                        recovered[signal] += both and expected[signal] is not None
                self.assertEqual(metrics.incoming_zero, zero_counts)
                self.assertEqual(metrics.incoming_one, one_counts)
                self.assertEqual(metrics.ties, ties)
                self.assertEqual(metrics.recovered, recovered)

    def test_consensus_agrees_without_conflicts_and_profile_can_be_reused(self):
        program = Program(1, (Cell(2, (0,)), Cell(2, (1,)), Cell(2, (1,))), (2, 3))
        trace = forward(program, (3,), 4)
        metrics = CreditMetrics()
        usual = consensus_credit(program, trace, (15, 15), 4)
        self.assertEqual(consensus_credit(program, trace, (15, 15), 4, merge="majority", metrics=metrics), usual)
        self.assertEqual(metrics.incoming_one, [4, 8, 4, 4])
        self.assertEqual(metrics.multiplicity_signals, 0)
        self.assertEqual(metrics.consumer_requests, 3)
        self.assertEqual(metrics.direct_requests, 2)
        consensus_credit(program, trace, (15, 15), 4, 0, merge="majority", metrics=metrics)
        self.assertEqual(metrics.incoming_one, [0] * 4)
        self.assertEqual(metrics.consumer_requests, 0)
        self.assertEqual(metrics.direct_requests, 0)
        with self.assertRaisesRegex(ValueError, "credit merge"):
            consensus_credit(program, trace, (15, 15), 4, merge="invalid")

    def test_majority_recovers_correct_direction_when_many_votes_support_it(self):
        # Correct class gets three dependent votes. The rival gets one dependent and two constant votes.
        body = Cell(2, (0,))
        dependent = Cell(2, (1,))
        constant = Cell(0, (1,))
        model = Model(Program(1, (body, dependent, dependent, dependent, dependent, constant, constant),
                              (2, 3, 4, 5, 6, 7)), 2, 3, hidden_widths=(1,))
        self.assertEqual(exact_intervention_deltas(model, (0,), [0], 1), (1,))
        self.assertEqual(exact_intervention_deltas(model, (0,), [0], 1, margin=3), (2,))
        self.assertEqual(exact_intervention_deltas(model, (0,), [0], 1, observation_mask=0), (0,))
        report = compare_intervention_credit(model, (0,), [0])
        self.assertEqual(report["all"]["consensus"]["missing_credit"], 1)
        self.assertEqual(report["all"]["majority"]["agree"], 1)
        self.assertEqual(report["all"]["majority"]["precision"], 1.0)
        self.assertEqual(report["per_signal"][0]["changed_output_vote_positions"], 4)
        self.assertEqual(report["profiles"]["majority"]["recovered_positions"], 1)
        with_super = compare_intervention_credit(model, (0,), [0], rules=("consensus", "supermajority"))
        self.assertEqual(tuple(with_super["all"]), ("consensus", "supermajority"))
        self.assertEqual(with_super["all"]["supermajority"], report["all"]["majority"])

    def test_reconvergent_majority_can_point_in_the_wrong_direction(self):
        # The two copies respond to the same intervention, so the XOR at each output stays zero.
        # The right-class votes do not change, while the competing class gains one vote.
        identity = Cell(2, (1,))
        nodes = (Cell(2, (0,)), identity, identity, Xor((2, 3)), Xor((2, 3)), identity, Cell(0, (0,)))
        model = Model(Program(1, nodes, (4, 5, 6, 7)), 2, 2, hidden_widths=(1, 2))
        self.assertEqual(exact_intervention_deltas(model, (0,), [0], 1), (-1,))
        report = compare_intervention_credit(model, (0,), [0], sample_per_stage=3)
        source = next(s for s in report["per_signal"] if s["signal"] == 1)
        self.assertEqual(source["consensus"]["missing_credit"], 1)
        self.assertEqual(source["majority"]["incorrect_direction"], 1)
        self.assertEqual(source["changed_output_vote_positions"], 1)
