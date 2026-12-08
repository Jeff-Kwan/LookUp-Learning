"""Independent scalar checks for both Step 10.5 packed credit algebras."""

from fractions import Fraction
from random import Random
import unittest

from lrp.bitvectors import pack
from lrp.credit105 import PropagationMetrics, propagate_graded
from lrp.dense import DenseReceiver
from lrp.graded_credit import PackedWeight, graded_credit, weight_at
from lrp.program import Cell, CountBit, Program, Threshold, Xor, forward


def _weight(values):
    return PackedWeight(*(
        tuple(pack((sign * value) >> place & 1 if sign * value > 0 else 0 for value in values) for place in range(5))
        for sign in (-1, 1)
    ))


def _rounded(numerator, denominator):
    if not denominator or not numerator:
        return 0
    rounded = (2 * abs(numerator) + denominator) // (2 * denominator)
    return rounded if numerator > 0 else -rounded


def _scalar_cell(cell, signals):
    values = [signals[source] for source in cell.sources]
    if isinstance(cell, Cell):
        address = sum(value << place for place, value in enumerate(values))
        return cell.table >> address & 1
    if isinstance(cell, DenseReceiver):
        count = sum(cell.mixer >> (2 * place + bit) & 1 for place, bit in enumerate(values))
        return cell.activation >> count & 1
    count = sum(values)
    if isinstance(cell, Threshold):
        return int(count >= cell.threshold)
    if isinstance(cell, Xor):
        return count & 1
    if cell.encoding == "gray":
        count ^= count >> 1
    return count >> cell.bit & 1


def _reference(program, trace, direct, observed, batch_size, *, mode, propagate_inputs=True):
    rows = []
    for row in range(batch_size):
        signals = [bits >> row & 1 for bits in trace]
        mass, credit, weights = ([0] * len(signals) for _ in range(3))
        first = 0 if propagate_inputs else program.n_inputs
        for signal, values, mask in zip(program.outputs, direct, observed, strict=True):
            if mask >> row & 1:
                credit[signal] += values[row]
                mass[signal] += 1
        for index in range(len(signals) - 1, -1, -1):
            weights[index] = _rounded(credit[index], mass[index])
            if index < program.n_inputs:
                continue
            cell = program.cells[index - program.n_inputs]
            for source in dict.fromkeys(cell.sources):
                if source < first:
                    continue
                low, high = signals.copy(), signals.copy()
                low[source] = 0
                high[source] = 1
                sensitivity = _scalar_cell(cell, high) - _scalar_cell(cell, low)
                if mode == "full":
                    credit[source] += sensitivity * credit[index]
                    mass[source] += abs(sensitivity) * mass[index]
                else:
                    credit[source] += sensitivity * weights[index]
                    mass[source] += abs(sensitivity)
        rows.append(weights)
    return tuple(zip(*rows))


class GradedPropagationTests(unittest.TestCase):
    def test_packed_matches_independent_scalar_for_mixed_graphs_and_multiple_supervision(self):
        program = Program(3, (
            Cell(0b10100110, (0, 0, 1)),
            CountBit((0, 1, 2, 3), 1, "gray"),
            Xor((0, 3, 4)),
            DenseReceiver((1, 2, 4, 5), 0b10100110, 0b00101),
            Threshold((0, 1, 4, 5, 6), 3),
            Cell(0b1000, (3, 3)),
        ), (1, 3, 5, 6, 6, 8))
        rng = Random(105)
        for size in (1, 17, 137):
            trace = forward(program, tuple(rng.getrandbits(size) for _ in range(3)), size)
            observed = tuple(rng.getrandbits(size) for _ in program.outputs)
            direct = [
                [rng.randrange(-16, 17) if mask >> row & 1 else 0 for row in range(size)]
                for mask in observed
            ]
            for mode in ("full", "bounded"):
                for propagate_inputs in (False, True):
                    with self.subTest(size=size, mode=mode, propagate_inputs=propagate_inputs):
                        result = propagate_graded(
                            program, trace, tuple(map(_weight, direct)), observed, size,
                            mode=mode, propagate_inputs=propagate_inputs,
                        )
                        actual = tuple(tuple(weight_at(weight, row) for row in range(size)) for weight in result.weights)
                        expected = _reference(program, trace, direct, observed, size, mode=mode,
                                              propagate_inputs=propagate_inputs)
                        self.assertEqual(actual, expected)
                        self.assertTrue(all(-16 <= value <= 16 for row in actual for value in row))
                        self.assertEqual(result.unit_scale, 16)

    def test_quantized_zero_still_counts_as_supervision(self):
        program = Program(1, (Cell(2, (0,)), Cell(2, (0,)), Cell(2, (0,))), (1, 2))
        trace = forward(program, (0,), 3)
        weights = (_weight((4, -1, 3)), _weight((0, 0, 0)))
        observed = (7, 3)
        for mode, expected in (("full", (2, -1, 3)), ("bounded", (1, 0, 1))):
            metrics = PropagationMetrics(capture_planes=True)
            result = propagate_graded(program, trace, weights, observed, 3, mode=mode, metrics=metrics)
            self.assertEqual(tuple(weight_at(result.weights[0], row) for row in range(3)), expected)
            self.assertEqual(result.weights[1].positive, (4, 4, 1))
            self.assertEqual(metrics.planes[2].supported_rows, 3)
            if mode == "bounded":
                self.assertEqual(metrics.planes[0].mass, (7, 7))  # Three sensitive consumers.
                self.assertEqual(metrics.unsupported_consumer_positions, 4)
                self.assertEqual(metrics.rounded_to_zero_positions, 1)

    def test_full_projection_retains_existing_ternary_semantics(self):
        rng = Random(715)
        program = Program(3, (
            Cell(0b10010101, (0, 1, 2)),
            Cell(0b0111, (0, 3)),
            Xor((0, 2, 4)),
            Cell(0b0110, (3, 5)),
        ), (3, 5, 6, 5))
        size = 97
        trace = forward(program, tuple(rng.getrandbits(size) for _ in range(3)), size)
        observed = tuple(rng.getrandbits(size) for _ in program.outputs)
        targets = tuple(rng.getrandbits(size) for _ in observed)
        direct = tuple(
            PackedWeight(
                (0, 0, 0, 0, mask & ~target) if mask & ~target else (),
                (0, 0, 0, 0, mask & target) if mask & target else (),
            )
            for mask, target in zip(observed, targets, strict=True)
        )
        full = propagate_graded(program, trace, direct, observed, size)
        self.assertEqual(full, graded_credit(program, trace, targets, size, observed, mode="signed-normalized"))

    def test_full_path_weight_and_immediate_consumer_weight_give_different_answers(self):
        program = Program(1, (
            Cell(2, (0,)), Cell(2, (0,)),
            Cell(2, (1,)), Cell(2, (1,)), Cell(2, (1,)), Cell(2, (2,)),
        ), (3, 4, 5, 6))
        trace = forward(program, (0,), 1)
        values = tuple(_weight((weight,)) for weight in (16, 16, 16, -16))
        full = propagate_graded(program, trace, values, (1,) * 4, 1, mode="full")
        bounded = propagate_graded(program, trace, values, (1,) * 4, 1, mode="bounded")
        self.assertEqual(weight_at(full.weights[0], 0), 8)
        self.assertEqual(weight_at(bounded.weights[0], 0), 0)

    def test_repeated_averaging_counts_unsupervised_edges_and_attenuates(self):
        cells = []
        previous = 0
        path = [previous]
        for _ in range(4):
            cells.extend((Cell(2, (previous,)),) * 3)
            previous = len(cells) - 2
            path.append(previous)
        program = Program(1, tuple(cells), (previous,))
        trace = forward(program, (0,), 1)
        full = propagate_graded(program, trace, (_weight((16,)),), (1,), 1)
        bounded = propagate_graded(program, trace, (_weight((16,)),), (1,), 1, mode="bounded")
        self.assertEqual([weight_at(full.weights[signal], 0) for signal in path], [16] * 5)
        self.assertEqual([weight_at(bounded.weights[signal], 0) for signal in path], [0, 1, 2, 5, 16])
        self.assertGreater(Fraction(16, 3**4), 0)  # Exact bounded averages still attenuate.

    def test_path_accumulators_grow_past_machine_width_without_overflow(self):
        cells = []
        sources = (0, 1, 2, 3)
        for _ in range(35):
            cells.extend((Cell((1 << 16) - 2, sources),) * 4)
            sources = tuple(range(len(cells), len(cells) + 4))
        program = Program(4, tuple(cells), sources)
        trace = forward(program, (0, 0, 0, 0), 1)
        metrics = PropagationMetrics()
        full = propagate_graded(program, trace, (_weight((5,)),) * 4, (1,) * 4, 1, metrics=metrics)
        self.assertEqual(weight_at(full.weights[0], 0), 5)
        self.assertEqual(metrics.peak_mass, 4**35)
        self.assertEqual(metrics.peak_numerator_magnitude, 5 * 4**35)
        self.assertGreater(metrics.peak_transmitted_magnitude_planes, 64)
        bounded = propagate_graded(program, trace, (_weight((5,)),) * 4, (1,) * 4, 1,
                                   mode="bounded", metrics=metrics)
        self.assertEqual(weight_at(bounded.weights[0], 0), 5)
        self.assertEqual(metrics.peak_mass, 4)
        self.assertLessEqual(metrics.peak_transmitted_magnitude_planes, 5)

    def test_large_bounded_fanout_requires_wide_temporary_accumulators(self):
        program = Program(1, (Cell(2, (0,)),) * 768, tuple(range(1, 769)))
        trace = forward(program, (0,), 3)
        weights = (_weight((16, -16, 0)),) * 768
        metrics = PropagationMetrics()
        result = propagate_graded(program, trace, weights, (7,) * 768, 3, mode="bounded", metrics=metrics)
        self.assertEqual(tuple(weight_at(result.weights[0], row) for row in range(3)), (16, -16, 0))
        self.assertGreater(metrics.peak_numerator_planes, 8)
        self.assertEqual(metrics.peak_mass, 768)
        self.assertLessEqual(metrics.peak_transmitted_magnitude_planes, 5)

    def test_zero_denominator_and_invalid_direct_planes(self):
        program = Program(2, (Cell(2, (1,)),), (2,))
        trace = forward(program, (0, 0), 4)
        result = propagate_graded(program, trace, (_weight((0, 0, 0, 0)),), (0,), 4, mode="bounded")
        self.assertTrue(all(weight == PackedWeight() for weight in result.weights))
        for value, observed in [
            (PackedWeight((), (1,)), 8),
            (PackedWeight((1,), (1,)), 15),
            (_weight((17, 0, 0, 0)), 15),
        ]:
            with self.subTest(value=value, observed=observed), self.assertRaises(ValueError):
                propagate_graded(program, trace, (value,), (observed,), 4)
