"""Scalar and packed equivalence for array finite-intervention credit."""

from math import exp, log
from random import Random
import unittest

try:
    import numpy as np
except ModuleNotFoundError as error:
    if error.name != "numpy":
        raise
    raise unittest.SkipTest("array credit requires NumPy") from error

from lrp.architecture import Model
from lrp.credit105 import propagate_graded
from lrp.credit106 import ArrayHead, ce_cases, dense_backward, direct_ce, fit_credit
from lrp.dense import DenseReceiver
from lrp.dense_architecture import build_dense_classifier
from lrp.graded_credit import weight_at, weighted_entry_evidence
from lrp.kernels106 import dense_bank, pack_columns
from lrp.objectives import classification_scores
from lrp.objectives105 import BETA, direct_supervision, quantize_credit, vote_credit_cases
from lrp.program import Cell, Program, forward


def _weights(weights, size):
    return np.array([[weight_at(weight, row) for row in range(size)] for weight in weights]).T


def _scaled_objective(scores, label):
    peak = max(scores)
    return peak - scores[label] + log(sum(exp((value - peak) * BETA) for value in scores)) / BETA


def _scalar_backprop(model, input_values, *, bounded):
    """Follow one isolated source intervention per distinct source and row."""
    program = model.program
    n_inputs = program.n_inputs
    cells = program.cells
    result = []
    for example in input_values:
        values = list(map(int, example))

        def evaluate(cell, bits):
            if isinstance(cell, DenseReceiver):
                count = sum((cell.mixer >> (2 * i + bits[s])) & 1 for i, s in enumerate(cell.sources))
                return (cell.activation >> count) & 1
            address = sum(bits[source] << i for i, source in enumerate(cell.sources))
            return (cell.table >> address) & 1

        for cell in cells:
            values.append(evaluate(cell, values))
        votes = [values[signal] for signal in program.outputs]
        k = model.votes_per_class
        scores = [sum(votes[i:i + k]) for i in range(0, len(votes), k)]
        label = sum(example) % model.classes
        mass = [0] * len(values)
        raw = [0.0] * len(values)
        fitted = [0.0] * len(values)
        for i, (signal, current) in enumerate(zip(program.outputs, votes, strict=True)):
            population = i // k
            without, with_vote = scores.copy(), scores.copy()
            without[population] -= current
            with_vote[population] += 1 - current
            raw[signal] = _scaled_objective(without, label) - _scaled_objective(with_vote, label)
            mass[signal] = 1
        for signal in reversed(range(len(values))):
            fitted[signal] = raw[signal] / mass[signal] if mass[signal] else 0.0
            if signal < n_inputs:
                continue
            cell = cells[signal - n_inputs]
            for source in dict.fromkeys(cell.sources):
                zero, one = values.copy(), values.copy()
                zero[source], one[source] = 0, 1
                sensitivity = evaluate(cell, one) - evaluate(cell, zero)
                raw[source] += sensitivity * (fitted[signal] if bounded else raw[signal])
                mass[source] += abs(sensitivity) * (1 if bounded else mass[signal])
        result.append(fitted)
    return np.array(result)


class ArrayCreditTests(unittest.TestCase):
    def test_ce_cases_are_exact_q16_and_match_forced_losses_in_float(self):
        rng = np.random.default_rng(10)
        scores = rng.integers(0, 129, size=(161, 10), dtype=np.int32)
        scores[0], scores[1] = 64, 0
        labels = rng.integers(0, 10, size=len(scores))
        expected_fixed, expected_float = [], []
        for row, label in zip(scores, labels, strict=True):
            reference = vote_credit_cases(tuple(map(int, row)), int(label), objective="cross_entropy")
            expected_fixed.append([[quantize_credit(q) for q in pair] for pair in reference])
            expected = []
            for k in range(len(row)):
                forced = []
                for current in (0, 1):
                    without, with_vote = list(row), list(row)
                    without[k] -= current
                    with_vote[k] += 1 - current
                    forced.append(_scaled_objective(without, label) - _scaled_objective(with_vote, label))
                expected.append(forced)
            expected_float.append(expected)
        np.testing.assert_array_equal(np.stack(ce_cases(scores, labels, fixed=True), axis=2), expected_fixed)
        np.testing.assert_allclose(
            np.stack(ce_cases(scores, labels, fixed=False), axis=2), expected_float,
            atol=6e-14, rtol=0,
        )

    def test_repeated_head_sources_are_joint_interventions(self):
        cells = (Cell(0b11001100, (0, 0, 1)), Cell(0b00110110, (0, 1, 0)),
                 Cell(0b01101000, (2, 2, 2)), Cell(0b01110101, (2, 1, 0)))
        model = Model(Program(4, cells, tuple(range(4, 8))), 2, 2)
        inputs = np.array([[row >> i & 1 for i in range(4)] for row in range(16)], dtype=np.uint8)
        targets = np.sum(inputs, axis=1) % 2
        head = ArrayHead(cells, (0, 1, 2, 3), 2, 2)
        traced = head.trace(inputs, [cell.table for cell in cells])
        reference = forward(model.program, pack_columns(inputs), len(inputs))
        self.assertEqual(tuple(reference[4:]), pack_columns(traced.votes))
        np.testing.assert_array_equal(traced.scores, np.asarray(classification_scores(model, reference, 16)).T)
        direct = direct_ce(traced.scores, bytes(map(int, targets)), traced.votes, fixed=True)
        pressure = head.evidence(traced, direct)
        reference_direct, mask = direct_supervision(
            model, reference, tuple(map(int, targets)), len(inputs), objective="cross_entropy",
        )
        expected = propagate_graded(model.program, reference, reference_direct, mask, len(inputs))
        numerator, mass = head.backward(traced, direct)
        np.testing.assert_array_equal(
            fit_credit(numerator, mass, fixed=True), _weights(expected.weights[:4], len(inputs)),
        )
        np.testing.assert_array_equal(
            pressure, weighted_entry_evidence(model.program, reference, expected.weights, model.program.outputs, 16),
        )
        zeros, still_sensitive = head.backward(traced, np.zeros_like(direct))
        np.testing.assert_array_equal(zeros, 0)
        np.testing.assert_array_equal(still_sensitive, mass)
        np.testing.assert_array_equal(mass[:, -1], 0)

    def test_two_dense_stages_compare_to_packed_and_scalar(self):
        widths = (4, 5)
        model = build_dense_classifier(6, widths, 3, 8, 106, activation="random")
        rng = Random(10)
        inputs = np.array([[rng.randrange(2) for _ in range(6)] for _ in range(41)], dtype=np.uint8)
        labels = tuple(map(int, inputs.sum(axis=1) % model.classes))
        active = model.program.cells
        first = dense_bank(active[:4], inputs)
        second = dense_bank(active[4:9], first.outputs)
        head = ArrayHead(active[9:], tuple(range(10, 15)), model.classes, model.votes_per_class)
        traced = head.trace(second.outputs, [cell.table for cell in active[9:]])
        packed = forward(model.program, pack_columns(inputs), len(inputs))
        self.assertEqual(pack_columns(np.column_stack((inputs, first.outputs, second.outputs, traced.votes))), packed)
        direct, support = direct_supervision(model, packed, labels, len(inputs), objective="cross_entropy")
        for fixed in (True, False):
            head_credit = direct_ce(traced.scores, labels, traced.votes, fixed=fixed)
            last, last_mass = head.backward(traced, head_credit)
            last_fitted = fit_credit(last, last_mass, fixed=fixed)
            for bounded in (False, True):
                with self.subTest(fixed=fixed, bounded=bounded):
                    previous, previous_mass = dense_backward(second, last_fitted if bounded else last,
                                                             None if bounded else last_mass)
                    previous_fitted = fit_credit(previous, previous_mass, fixed=fixed)
                    raw_inputs, input_mass = dense_backward(first, previous_fitted if bounded else previous,
                                                           None if bounded else previous_mass)
                    all_credit = np.column_stack((fit_credit(raw_inputs, input_mass, fixed=fixed),
                                                  previous_fitted, last_fitted, head_credit))
                    if fixed:
                        reference = propagate_graded(
                            model.program, packed, direct, support, len(inputs), mode="bounded" if bounded else "full",
                        )
                        np.testing.assert_array_equal(all_credit, _weights(reference.weights, len(inputs)))
                    else:
                        np.testing.assert_allclose(
                            all_credit, _scalar_backprop(model, inputs, bounded=bounded), rtol=0, atol=5e-14,
                        )

    def test_rounding_does_not_double_large_exact_accumulators(self):
        near_limit = np.iinfo(np.int64).max
        masses = np.array([0, 2, 2, 3, 3, near_limit, near_limit], dtype=np.int64)
        numerator = np.array([0, 1, -1, 1, -2, (near_limit + 1) // 2, -(near_limit - 1) // 2])
        np.testing.assert_array_equal(fit_credit(numerator, masses, fixed=True), (0, 1, -1, 0, -1, 1, 0))

    def test_large_full_path_accumulators_fall_back_to_exact_integers(self):
        cell = DenseReceiver((0,), 0b10, 0b10)
        bank = dense_bank((cell, cell), np.array([[0], [1]], dtype=np.uint8))
        limit = np.iinfo(np.int64).max
        numerators = np.array([[-limit - 1, limit], [limit, limit]], dtype=np.int64)
        masses = np.full((2, 2), limit, dtype=np.int64)
        raw, total_mass = dense_backward(bank, numerators, masses)
        self.assertEqual(raw.tolist(), [[-1], [2 * limit]])
        self.assertEqual(total_mass.tolist(), [[2 * limit], [2 * limit]])
        np.testing.assert_array_equal(fit_credit(raw, total_mass, fixed=True), ((0,), (1,)))


if __name__ == "__main__":
    unittest.main()
