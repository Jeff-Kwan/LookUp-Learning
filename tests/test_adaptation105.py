"""Independent local objectives and frozen-state optimizer invariants."""

from random import Random
import unittest

from lrp.adaptation105 import AdaptationMetrics, _from_planes, _shift_count, propose_dense_update
from lrp.aggregation import count_planes, decode_counts
from lrp.dense import DenseReceiver, dense_trace
from lrp.graded_credit import PackedWeight, unit_weight, weight_at, weight_difference, weighted_entry_evidence
from lrp.optimization import OptimizerState, initialize_state, propose_update
from lrp.program import Cell, Program, forward


def _fit(program, inputs, size, weights, threshold, *, state=None, **kwargs):
    trace = forward(program, inputs, size)
    evidence = weighted_entry_evidence(program, trace, weights, program.trainable_signals, size)
    if state is None:
        state = initialize_state(program, program.trainable_signals)
    return propose_dense_update(state, trace, evidence, size, threshold, weights=weights, **kwargs)


class DenseAdaptationTests(unittest.TestCase):
    def test_top_one_ranks_evidence_pressure_index_and_caps_deferred(self):
        receiver = DenseReceiver((0, 1, 2), 0, 0b1110, True, False)
        program = Program(3, (receiver, Cell(0, (3,))), (4,))
        state = OptimizerState(program, ((4, 1, 4, 4, 0, 3), (0, 0)))
        trace = forward(program, (0, 0, 0), 1)
        evidence = ((3, 4, 4, 4, 4, 0), (7, 7))
        weights = tuple(PackedWeight() for _ in trace)
        profile = AdaptationMetrics()
        after = propose_dense_update(state, trace, evidence, 1, 5, weights=weights, profile=profile)
        self.assertEqual(after.program.cells[0].mixer, 1 << 2)
        self.assertEqual(after.program.cells[1].table, 3)
        self.assertEqual(after.pressures, ((4, 4, 0, 4, 4, 3), (0, 0)))
        self.assertEqual((profile.mixer.eligible, profile.mixer.committed, profile.mixer.deferred, profile.mixer.clipped), (4, 1, 3, 3))
        self.assertEqual((profile.head.eligible, profile.head.committed), (2, 2))
        self.assertEqual(profile.evidence, evidence)
        self.assertEqual(state.pressures[0], (4, 1, 4, 4, 0, 3))
        again = propose_dense_update(after, trace, ((0,) * 6, (0, 0)), 1, 5, weights=weights)
        self.assertEqual(again, after)

    def test_independent_with_profile_matches_existing_optimizer(self):
        receiver = DenseReceiver((0, 1), 0b0110, 0b110, True, True)
        program = Program(2, (receiver, Cell(0, (2,))), (3,))
        trace = forward(program, (0b1001, 0b1100), 4)
        weights = (PackedWeight(), PackedWeight(), unit_weight(0b0010, 0b1101), unit_weight(0b0010, 0b0101))
        evidence = weighted_entry_evidence(program, trace, weights, program.trainable_signals, 4)
        pressures = ((2, 1, 2, 1, 2, 1, 1), (2, 1))
        state = OptimizerState(program, pressures)
        expected = propose_update(state, program.trainable_signals, evidence, 3)
        profile = AdaptationMetrics()
        actual = propose_dense_update(state, trace, evidence, 4, 3, weights=weights, mode="independent", profile=profile)
        self.assertEqual(actual, expected)
        self.assertEqual(profile.evidence, evidence)

    def test_greedy_accepts_disjoint_locally_useful_edits(self):
        receiver = DenseReceiver((0, 1), 0, 0b110, True, False)
        program = Program(2, (receiver,), (2,))
        inputs = (0b0001, 0b0010)
        weights = (PackedWeight(), PackedWeight(), PackedWeight((0, 0, 0b1100), (0, 0, 0b0011)))
        profile = AdaptationMetrics()
        after = _fit(program, inputs, 4, weights, 3, mode="greedy", profile=profile)
        self.assertEqual(after.program.cells[0].mixer, 0b1010)
        self.assertEqual(forward(after.program, inputs, 4)[-1], 0b0011)
        self.assertEqual((profile.mixer.eligible, profile.mixer.committed, profile.marginal_evaluations), (2, 2, 3))
        before = forward(program, inputs, 4)[-1]
        first = dense_trace(receiver.with_table(0b0010), inputs, 0b1111).output
        joint = forward(after.program, inputs, 4)[-1]
        penalties = (0, 3, 6)
        progress = tuple(weight_difference(before, output, weights[-1], 0b1111) - penalty
                         for output, penalty in zip((before, first, joint), penalties, strict=True))
        self.assertEqual(progress, (0, 1, 2))

    def test_greedy_matches_scalar_reconsideration_with_existing_pressures(self):
        rng = Random(105)
        size, fan_in = 9, 4
        for _ in range(64):
            cell = DenseReceiver(tuple(range(fan_in)), rng.getrandbits(2 * fan_in),
                                 rng.getrandbits(fan_in + 1), True, False)
            program = Program(fan_in, (cell,), (fan_in,))
            inputs = tuple(rng.getrandbits(size) for _ in cell.sources)
            target = tuple(rng.randrange(-6, 7) for _ in range(size))
            weight = PackedWeight(*(
                tuple(sum(1 << row for row, value in enumerate(target) if sign * value > 0 and abs(value) >> place & 1)
                      for place in range(3))
                for sign in (-1, 1)
            ))
            self.assertEqual(tuple(weight_at(weight, row) for row in range(size)), target)
            threshold = rng.randrange(2, 9)
            old_pressure = tuple(rng.randrange(threshold) for _ in range(cell.mixer_bits))

            def cost(word):
                total = 0
                for row, preference in enumerate(target):
                    count = sum((word >> (2 * index + (bits >> row & 1))) & 1 for index, bits in enumerate(inputs))
                    output = cell.activation >> count & 1
                    if bool(output) != (preference > 0):
                        total += abs(preference)
                return total

            baseline = cost(cell.mixer)
            pressure = [max(0, old + baseline - cost(cell.mixer ^ (1 << i))) for i, old in enumerate(old_pressure)]
            remaining = {i for i, value in enumerate(pressure) if value >= threshold}
            for i in remaining:
                pressure[i] = threshold - 1
            current = cell.mixer
            while remaining:
                current_cost = cost(current)
                gain, neg_i = max(
                    (current_cost - cost(current ^ (1 << i)) - (threshold - old_pressure[i]), -i) for i in remaining
                )
                if gain <= 0:
                    break
                i = -neg_i
                current ^= 1 << i
                remaining.remove(i)
                pressure[i] = 0

            result = _fit(program, inputs, size, (PackedWeight(),) * fan_in + (weight,), threshold,
                          mode="greedy", state=OptimizerState(program, (old_pressure,)))
            self.assertEqual(result.program.cells[0].mixer, current)
            self.assertEqual(result.pressures, (tuple(pressure),))

    def test_top_one_and_greedy_avoid_redundant_collective_overshoot(self):
        receiver = DenseReceiver((0, 1, 2), 0, 0b0010, True, False)
        program = Program(3, (receiver,), (3,))
        inputs = (0b11,) * 3
        weights = (PackedWeight(),) * 3 + (PackedWeight((), (0, 0, 0b11)),)
        expected = {"independent": (0b101010, 0), "top-one": (0b10, 0b11), "greedy": (0b10, 0b11)}
        for mode, (mixer, output) in expected.items():
            with self.subTest(mode=mode):
                after = _fit(program, inputs, 2, weights, 3, mode=mode)
                self.assertEqual(after.program.cells[0].mixer, mixer)
                self.assertEqual(forward(after.program, inputs, 2)[-1], output)
        equal = _fit(program, inputs, 2, weights, 8, mode="greedy")
        self.assertEqual(equal.program, program)
        self.assertEqual(equal.pressures[0], (0, 7, 0, 7, 0, 7))

    def test_conditional_activation_uses_new_counts_and_old_pressure_once(self):
        receiver = DenseReceiver((0, 1), 0, 0b010, True, True)
        program = Program(2, (receiver,), (2,))
        inputs = (0b01, 0b01)
        weights = (PackedWeight(), PackedWeight(), PackedWeight((0, 0, 0b10), (0, 0, 0, 0b01)))
        state = OptimizerState(program, ((0, 0, 0, 0, 1, 2, 1),))
        ordinary = _fit(program, inputs, 2, weights, 3, mode="independent", state=state)
        profile = AdaptationMetrics()
        coherent = _fit(program, inputs, 2, weights, 3, mode="independent", state=state, conditional=True, profile=profile)
        self.assertEqual(ordinary.program.cells[0].mixer, 0b1010)
        self.assertEqual(coherent.program.cells[0].mixer, 0b1010)
        self.assertEqual(ordinary.program.cells[0].activation, 0b011)
        self.assertEqual(coherent.program.cells[0].activation, 0b110)
        self.assertEqual(forward(ordinary.program, inputs, 2)[-1], 0b10)
        self.assertEqual(forward(coherent.program, inputs, 2)[-1], 0b01)
        self.assertEqual(profile.evidence[0][-3:], (-4, 0, 8))
        self.assertEqual(coherent.pressures[0][-3:], (0, 2, 0))
        self.assertEqual(profile.conditional_receivers, 1)

    def test_dense_proposals_commit_together_from_frozen_upstream_values(self):
        first = DenseReceiver((0,), 0, 0b10, True, False)
        second = DenseReceiver((1,), 0, 0b10, True, False)
        program = Program(1, (first, second), (2,))
        weights = (PackedWeight(), PackedWeight((), (0, 1)), PackedWeight((), (0, 1)))
        result = _fit(program, (1,), 1, weights, 2)
        self.assertEqual(tuple(cell.mixer for cell in result.program.cells), (0b10, 0b01))
        self.assertEqual(forward(result.program, (1,), 1), (1, 1, 0))

    def test_packed_count_shift_matches_fresh_receiver_trace(self):
        inputs = (0b1101, 0b0111, 0b1000)
        receiver = DenseReceiver((0, 1, 2), 0b001110, 0b1100)
        frozen = dense_trace(receiver, inputs, 0b1111)
        planes = frozen.planes
        for entry in (0, 3, 2, 5):
            rows = inputs[entry // 2] ^ (0 if entry % 2 else 0b1111)
            rising = not receiver.mixer & (1 << entry)
            planes = _shift_count(planes, rows, rising)
            receiver = receiver.with_table(receiver.table ^ (1 << entry))
            actual = _from_planes(planes, receiver.activation, len(inputs), 0b1111)
            expected = dense_trace(receiver, inputs, 0b1111)
            self.assertEqual(decode_counts(planes, 4), decode_counts(expected.planes, 4))
            self.assertEqual((actual.occupied, actual.output), (expected.occupied, expected.output))
        self.assertEqual(_shift_count(count_planes((0b11,) * 7), 0b01, True), (0b10, 0b10, 0b10, 0b01))
