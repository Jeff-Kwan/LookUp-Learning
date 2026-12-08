from random import Random
import unittest

from lrp import Cell, CountBit, Program, Threshold, Xor, forward
from lrp.graded_credit import (
    AGREEMENT_SCALE,
    GRADED_MODES,
    GradedCreditMetrics,
    graded_credit,
    mass_at,
    weight_at,
    weight_difference,
    weighted_entry_evidence,
)
from lrp.optimization import initialize_state, propose_update


def scalar_pattern(operands):
    return sum(value << slot for slot, value in enumerate(operands))


def scalar_node(cell, operands):
    if isinstance(cell, Cell):
        return (cell.table >> scalar_pattern(operands)) & 1
    score = sum(operands)
    if isinstance(cell, Threshold):
        return int(score >= cell.threshold)
    if isinstance(cell, Xor):
        return score % 2
    if cell.encoding == "gray":
        score ^= score >> 1
    return (score >> cell.bit) & 1


def scalar_paths(program, inputs, wanted, observed, *, local=False):
    signals = list(inputs)
    for cell in program.cells:
        signals.append(scalar_node(cell, [signals[i] for i in cell.sources]))
    paths = [[0, 0] for _ in signals]
    for signal, target, keep in zip(program.outputs, wanted, observed, strict=True):
        paths[signal][target] += keep

    for offset in reversed(range(len(program.cells))):
        signal = program.n_inputs + offset
        cell = program.cells[offset]
        negative, positive = paths[signal]
        if local:
            negative, positive = int(negative > positive), int(positive > negative)
        for source in set(cell.sources):
            low, high = (
                scalar_node(cell, [forced if i == source else signals[i] for i in cell.sources])
                for forced in (0, 1)
            )
            if low < high:
                paths[source][0] += negative
                paths[source][1] += positive
            if high < low:
                paths[source][0] += positive
                paths[source][1] += negative
    return paths


def scalar_weight(negative, positive, mode):
    signed = positive - negative
    if mode == "signed-raw" or not signed:
        return signed
    sign = 1 if signed > 0 else -1
    if mode == "signed-sign":
        return sign
    mass = negative + positive
    quotient, remainder = divmod(AGREEMENT_SCALE * abs(signed), mass)
    return sign * (quotient + (2 * remainder >= mass))


def broadcast_row(words, row):
    return [(word >> row) & 1 for word in words]


def mixed_program(rng):
    return Program(3, (
        Cell(0x96, (0, 0, 1)),
        Cell(rng.randrange(256), (0, 3, 3)),
        Threshold((0, 1, 2, 3), 2),
        CountBit((1, 2, 4, 5), 1, "gray"),
        CountBit((0, 3, 5, 6), 2),
        Xor((3, 5, 6, 7)),
        Cell(rng.randrange(256), (1, 4, 8)),
    ), (0, 5, 6, 7, 8, 9, 3, 9))


class GradedCreditTests(unittest.TestCase):
    def test_matches_scalar_joint_interventions_with_mixed_nodes_and_masks(self):
        rng = Random(90911)
        for batch in (7, 65, 131):
            program = mixed_program(rng)
            inputs = tuple(rng.getrandbits(batch) for _ in range(program.n_inputs))
            targets = tuple(rng.getrandbits(batch) for _ in program.outputs)
            observed = tuple(rng.getrandbits(batch) for _ in program.outputs)
            trace = forward(program, inputs, batch)
            for mode in GRADED_MODES:
                metrics = GradedCreditMetrics(capture_paths=True)
                conflicts = []
                result = graded_credit(
                    program, trace, targets, batch, observed, mode=mode, metrics=metrics,
                    conflicts=conflicts,
                )
                self.assertEqual(result.unit_scale, 16 if mode.endswith("normalized") else 1)
                peak_mass = peak_credit = conflict_count = cancellations = rounded = 0
                expected_evidence = {
                    signal: [0] * program.cells[signal - program.n_inputs].parameter_bits
                    for signal in program.trainable_signals
                }
                for row in range(batch):
                    expected = scalar_paths(
                        program, broadcast_row(inputs, row), broadcast_row(targets, row),
                        broadcast_row(observed, row), local=mode == "local-normalized",
                    )
                    for signal, (negative, positive) in enumerate(expected):
                        signed = positive - negative
                        mass = negative + positive
                        weight = scalar_weight(negative, positive, mode)
                        paths = metrics.path_counts[signal]
                        self.assertEqual(weight_at(paths, row), signed)
                        self.assertEqual(mass_at(paths, row), mass)
                        self.assertLessEqual(abs(signed), mass)
                        self.assertEqual(weight_at(result.weights[signal], row), weight)
                        self.assertEqual(broadcast_row(result.preferences[signal], row),
                                         [int(weight < 0), int(weight > 0)])
                        conflict = bool(negative and positive)
                        self.assertEqual(bool(conflicts[signal] & (1 << row)), conflict)
                        peak_mass = max(peak_mass, mass)
                        peak_credit = max(peak_credit, abs(signed))
                        conflict_count += conflict
                        cancellations += conflict and not signed
                        rounded += bool(signed and not weight)
                        if signal in expected_evidence:
                            cell = program.cells[signal - program.n_inputs]
                            pattern = scalar_pattern([((trace[i] >> row) & 1) for i in cell.sources])
                            expected_evidence[signal][pattern] += weight
                self.assertEqual((metrics.peak_path_mass, metrics.peak_abs_credit), (peak_mass, peak_credit))
                self.assertEqual((metrics.conflicting_positions, metrics.cancelling_positions,
                                  metrics.rounded_to_zero), (conflict_count, cancellations, rounded))
                self.assertEqual(
                    weighted_entry_evidence(program, trace, result.weights, program.trainable_signals, batch),
                    tuple(tuple(values) for values in expected_evidence.values()),
                )

    def test_half_away_quantization_and_empty_positions(self):
        counts = ((31, 33), (33, 31), (63, 65), (0, 0), (64, 64), (0, 8), (8, 0))
        batch = len(counts)
        negative = tuple(sum((i < n) << row for row, (n, _) in enumerate(counts)) for i in range(64))
        positive = tuple(sum((i < p) << row for row, (_, p) in enumerate(counts)) for i in range(65))
        observed = negative + positive
        program = Program(1, (), (0,) * len(observed))
        targets = (0,) * len(negative) + positive
        result = graded_credit(program, (0,), targets, batch, observed, mode="signed-normalized")
        self.assertEqual([weight_at(result.weights[0], row) for row in range(batch)],
                         [1, -1, 0, 0, 0, 16, -16])

    def test_large_reconvergent_integer_never_overflows(self):
        cells = [Cell(2, (0,)) for _ in range(3)]
        sources = (1, 2, 3)
        for _ in range(42):
            cells.extend(Cell(0x96, sources) for _ in range(3))
            start = len(cells) - 2
            sources = tuple(range(start, start + 3))
        program = Program(1, tuple(cells), (sources[-1],))
        trace = forward(program, (0b010,), 3)
        full = 0b111
        expected = 3 ** 42
        self.assertGreater(expected, 1 << 64)
        for mode, weight in (("signed-raw", expected), ("signed-normalized", 16)):
            metrics = GradedCreditMetrics(capture_paths=True)
            result = graded_credit(program, trace, (0b011,), 3, full, mode=mode, metrics=metrics)
            self.assertEqual(metrics.peak_path_mass, expected)
            self.assertEqual(metrics.peak_abs_credit, expected)
            self.assertEqual(metrics.peak_count_planes, expected.bit_length() * 2)
            for row in range(3):
                self.assertEqual(mass_at(metrics.path_counts[0], row), expected)
                self.assertEqual(weight_at(result.weights[0], row), weight if row < 2 else -weight)

    def test_local_agreement_propagates_ternary_and_full_mass_keeps_cancellation(self):
        program = Program(1, (Cell(2, (0,)), Cell(2, (0,))), (1, 1, 2))
        trace = forward(program, (0,), 1)
        normalized_metrics = GradedCreditMetrics(capture_paths=True)
        local_metrics = GradedCreditMetrics(capture_paths=True)
        both = (program, trace, (1, 0, 1), 1)
        normalized = graded_credit(*both, mode="signed-normalized", metrics=normalized_metrics)
        local = graded_credit(*both, mode="local-normalized", metrics=local_metrics)
        self.assertEqual(mass_at(normalized_metrics.path_counts[0], 0), 3)
        self.assertEqual(mass_at(local_metrics.path_counts[0], 0), 1)
        self.assertEqual(weight_at(normalized.weights[0], 0), 5)
        self.assertEqual(weight_at(local.weights[0], 0), 16)
        self.assertEqual(weight_at(normalized.weights[1], 0), 0)
        self.assertEqual(weight_at(local.weights[1], 0), 0)

    def test_reconvergence_can_falsely_amplify_a_direction(self):
        program = Program(1, (Cell(2, (0,)), Cell(2, (0,)), Xor((1, 2))), (3,))
        trace = forward(program, (0,), 1)
        raw = graded_credit(program, trace, (1,), 1, mode="signed-raw")
        normalized = graded_credit(program, trace, (1,), 1, mode="signed-normalized")
        self.assertEqual(forward(program, (1,), 1)[3], trace[3])
        self.assertEqual(weight_at(raw.weights[0], 0), 2)
        self.assertEqual(weight_at(normalized.weights[0], 0), 16)

    def test_weighted_route_delta_matches_scalar_cost(self):
        rng = Random(90912)
        batch = 135
        program = mixed_program(rng)
        inputs = tuple(rng.getrandbits(batch) for _ in range(program.n_inputs))
        targets = tuple(rng.getrandbits(batch) for _ in program.outputs)
        trace = forward(program, inputs, batch)
        result = graded_credit(program, trace, targets, batch, mode="signed-normalized")
        current, alternate = rng.getrandbits(batch), rng.getrandbits(batch)
        for weight in result.weights:
            current_cost = alternate_cost = 0
            for row in range(batch):
                signed = weight_at(weight, row)
                if not signed:
                    continue
                current_bit, alternate_bit = broadcast_row((current, alternate), row)
                current_cost += abs(signed) * (current_bit != (signed > 0))
                alternate_cost += abs(signed) * (alternate_bit != (signed > 0))
            self.assertEqual(weight_difference(current, alternate, weight, (1 << batch) - 1),
                             current_cost - alternate_cost)

    def test_fixed_point_unit_rescaling_preserves_inertia(self):
        rng = Random(90913)
        program = Program(1, (Cell(2, (0,)),), (1,))
        threshold = 7
        ordinary = scaled = initialize_state(program, (1,))
        for _ in range(30):
            values = tuple(rng.randrange(-6, 7) for _ in range(2))
            ordinary = propose_update(ordinary, (1,), (values,), threshold)
            scaled = propose_update(scaled, (1,), (tuple(16 * value for value in values),), 16 * threshold)
            self.assertEqual(ordinary.program, scaled.program)
            self.assertEqual(tuple(16 * value for value in ordinary.pressures[0]), scaled.pressures[0])
