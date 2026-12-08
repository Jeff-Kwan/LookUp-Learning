"""Independent scalar checks for the dense receiver execution and local evidence."""

import random
import unittest

from lrp.aggregation import decode_counts
from lrp.bitvectors import batch_mask, pack
from lrp.dense import DenseMetrics, DenseReceiver, dense_evidence, dense_sensitivities, dense_trace, masked_hamming
from lrp.credit import consensus_credit
from lrp.graded_credit import PackedWeight, graded_credit, weighted_entry_evidence
from lrp.optimization import entry_evidence, initialize_state, propose_update
from lrp.program import Cell, Program, forward


def scalar_count(cell, row, mixer=None):
    word = cell.mixer if mixer is None else mixer
    return sum((word >> (2 * slot + row[source])) & 1 for slot, source in enumerate(cell.sources))


def scalar_output(cell, row, mixer=None, activation=None):
    table = cell.activation if activation is None else activation
    return (table >> scalar_count(cell, row, mixer)) & 1


def as_columns(rows):
    return tuple(pack(column) for column in zip(*rows, strict=True))


def encode_weights(weights):
    places = range(max(map(abs, weights), default=0).bit_length())
    return PackedWeight(
        tuple(pack(w < 0 and ((-w >> k) & 1) for w in weights) for k in places),
        tuple(pack(w > 0 and ((w >> k) & 1) for w in weights) for k in places),
    )


def scalar_evidence(cell, rows, weights):
    votes = []
    if cell.train_mixer:
        for bit in range(cell.mixer_bits):
            zero = cell.mixer & ~(1 << bit)
            one = cell.mixer | (1 << bit)
            votes.append(sum(
                weight * (scalar_output(cell, row, one) - scalar_output(cell, row, zero))
                for row, weight in zip(rows, weights, strict=True)
            ))
    if cell.train_activation:
        for count in range(cell.activation_bits):
            votes.append(sum(weight for row, weight in zip(rows, weights, strict=True) if scalar_count(cell, row) == count))
    return tuple(votes)


class DenseKernelTests(unittest.TestCase):
    def test_unary_functions_match_affine_formula(self):
        rows = ((0,), (1,))
        for code in range(4):
            cell = DenseReceiver((0,), code, 0b10)
            frozen = dense_trace(cell, as_columns(rows), 3)
            lower, higher = code & 1, code >> 1
            expected = tuple(lower + (higher - lower) * row[0] for row in rows)
            self.assertEqual(decode_counts(frozen.planes, len(rows)), expected)
            self.assertEqual(frozen.output, pack(expected))
            self.assertEqual(frozen.addresses, tuple(
                (k, pack(row == k for row in expected)) for k in sorted(set(expected))
            ))

    def test_packed_rectangular_counts_and_hamming_execution(self):
        rng = random.Random(1002)
        rows = tuple(tuple(rng.randrange(2) for _ in range(17)) for _ in range(129))
        inputs = as_columns(rows)
        full = batch_mask(len(rows))
        receivers = [
            DenseReceiver(tuple(rng.sample(range(17), n)), rng.getrandbits(2 * n), rng.getrandbits(n + 1))
            for n in (1, 2, 3, 4, 11, 17)
        ]
        for cell in receivers:
            frozen = dense_trace(cell, inputs, full)
            expected_counts = tuple(scalar_count(cell, row) for row in rows)
            expected_out = tuple(scalar_output(cell, row) for row in rows)
            self.assertEqual(decode_counts(frozen.planes, len(rows)), expected_counts)
            self.assertEqual(frozen.output, pack(expected_out))
            self.assertEqual(tuple(masked_hamming(cell, pack(row)) for row in rows), expected_out)
            self.assertEqual(sum(mask for _, mask in frozen.occupied), full)
            self.assertTrue(all(0 <= count <= len(cell.sources) and mask for count, mask in frozen.occupied))

    def test_shared_sensitivities_match_isolated_scalar_votes_and_sources(self):
        rng = random.Random(1003)
        rows = tuple(tuple(rng.randrange(2) for _ in range(8)) for _ in range(70))
        inputs = as_columns(rows)
        full = batch_mask(len(rows))
        for _ in range(12):
            cell = DenseReceiver(tuple(rng.sample(range(8), 7)), rng.getrandbits(14), rng.getrandbits(8))
            frozen = dense_trace(cell, inputs, full)
            got = {source: (negative, positive) for source, negative, positive in
                   dense_sensitivities(cell, inputs, frozen, full)}
            for slot, source in enumerate(cell.sources):
                code = (cell.mixer >> (2 * slot)) & 3
                differences = []
                isolated_votes = []
                for row in rows:
                    changed_zero = row[:source] + (0,) + row[source + 1:]
                    changed_one = row[:source] + (1,) + row[source + 1:]
                    differences.append(scalar_output(cell, changed_one) - scalar_output(cell, changed_zero))
                    vote = (code >> row[source]) & 1
                    without = scalar_count(cell, row) - vote
                    isolated_votes.append(((cell.activation >> (without + 1)) & 1) - ((cell.activation >> without) & 1))
                expected = (pack(d < 0 for d in differences), pack(d > 0 for d in differences))
                self.assertEqual(got.get(source, (0, 0)), expected)
                if code in (0, 3):
                    self.assertNotIn(source, got)
                for i, row in enumerate(rows):
                    current_vote = (code >> row[source]) & 1
                    n, p = frozen.adjacent[current_vote]
                    self.assertEqual(((p >> i) & 1) - ((n >> i) & 1), isolated_votes[i])

    def test_endpoint_masks_do_not_wrap_and_threshold_flat_regions_are_pivotal_free(self):
        inputs = (0b10, 0b10, 0b10)
        parity = DenseReceiver((0, 1, 2), 0b10_10_10, 0b1010)
        frozen = dense_trace(parity, inputs, 3)
        self.assertEqual(frozen.occupied, ((0, 1), (3, 2)))
        self.assertEqual(frozen.adjacent, ((0, 1), (0, 2)))
        threshold = DenseReceiver((0, 1, 2), 0b00_00_10, 0b1000)
        frozen = dense_trace(threshold, inputs, 3)
        self.assertFalse(any(any(pair) for pair in frozen.adjacent))
        self.assertEqual(tuple(dense_sensitivities(threshold, inputs, frozen, 3)), ())
        self.assertEqual(dense_evidence(threshold, inputs, frozen, 3, preferences=(0, 3))[:6], (0,) * 6)

    def test_fitting_exact_weighted_and_ternary_scalar_counterfactuals(self):
        rng = random.Random(1004)
        rows = tuple(tuple(rng.randrange(2) for _ in range(8)) for _ in range(77))
        columns = as_columns(rows)
        full = batch_mask(len(rows))
        weights = tuple(rng.randrange(-16, 17) for _ in rows)
        ternary = tuple((w > 0) - (w < 0) for w in weights)
        wishes = (pack(w < 0 for w in weights), pack(w > 0 for w in weights))
        for flags in ((True, True), (True, False), (False, True), (False, False)):
            cell = DenseReceiver((7, 4, 2, 5, 0, 6, 1), 0b11_10_01_00_11_10_01, 0b00101100, *flags)
            frozen = dense_trace(cell, columns, full)
            self.assertEqual(dense_evidence(cell, columns, frozen, full, preferences=wishes), scalar_evidence(cell, rows, ternary))
            self.assertEqual(dense_evidence(cell, columns, frozen, full, weight=encode_weights(weights)),
                             scalar_evidence(cell, rows, weights))
            self.assertEqual(dense_evidence(cell, columns, frozen, full, weight=PackedWeight()), (0,) * cell.adjustable_bits)

    def test_optimizer_word_keeps_frozen_parameters_and_rejects_invalid_count_addresses(self):
        for flags in ((True, True), (True, False), (False, True), (False, False)):
            cell = DenseReceiver((0, 1), 0b1010, 0b101, *flags)
            actual = cell.with_table(0)
            self.assertEqual(cell.stored_bits, 7)
            self.assertEqual(cell.adjustable_bits, 4 * flags[0] + 3 * flags[1])
            self.assertIs(cell.with_table(cell.table), cell)
            self.assertEqual(actual.mixer, 0 if flags[0] else cell.mixer)
            self.assertEqual(actual.activation, 0 if flags[1] else cell.activation)
            with self.assertRaises(ValueError):
                cell.with_table(1 << cell.adjustable_bits)
        for args in (((0, 0), 1, 1), ((0,), 4, 0), ((0,), 0, 4), ((), 0, 0), ((-1,), 0, 0)):
            with self.assertRaises(ValueError):
                DenseReceiver(*args)

    def test_constant_can_become_identity_without_initial_upstream_credit(self):
        cell = DenseReceiver((0,), 0, 0b10, True, False)
        trace = dense_trace(cell, (0b10,), 3)
        self.assertEqual(tuple(dense_sensitivities(cell, (0b10,), trace, 3)), ())
        self.assertEqual(dense_evidence(cell, (0b10,), trace, 3, preferences=(0b01, 0b10)), (-1, 1))
        after = cell.with_table(0b10)
        self.assertEqual(dense_trace(after, (0b10,), 3).output, 0b10)

    def test_parity_can_cancel_individually_beneficial_contribution_edits(self):
        cell = DenseReceiver((0, 1), 0, 0b010, True, False)
        full = 1
        signal = (1, 1)
        frozen = dense_trace(cell, signal, full)
        self.assertEqual(dense_evidence(cell, signal, frozen, full, preferences=(0, 1)), (0, 1, 0, 1))
        self.assertEqual(dense_trace(cell.with_table(0b0010), signal, full).output, 1)
        self.assertEqual(dense_trace(cell.with_table(0b1000), signal, full).output, 1)
        self.assertEqual(dense_trace(cell.with_table(0b1010), signal, full).output, 0)

    def test_many_changes_can_cancel_without_count_displacement(self):
        cell = DenseReceiver((0, 1, 2, 3), 0b11_11_00_00, 0b00100, True, False)
        opposite = cell.with_table(0b00_00_11_11)
        rows = ((0, 0, 0, 0), (1, 0, 1, 0), (1, 1, 1, 1))
        first = [scalar_count(cell, row) for row in rows]
        second = [scalar_count(opposite, row) for row in rows]
        self.assertEqual(first, [2, 2, 2])
        self.assertEqual(first, second)
        self.assertEqual(cell.mixer ^ opposite.mixer, 255)

    def test_simultaneous_mixer_and_activation_fits_can_interfere(self):
        cell = DenseReceiver((0, 1), 0b0101, 0b001)
        program = Program(2, (cell,), (2,))
        current = initialize_state(program, program.trainable_signals)
        signal = as_columns(((0, 0), (0, 1), (1, 0), (1, 1)))
        target = 1
        frozen = dense_trace(cell, signal, 15)
        votes = dense_evidence(cell, signal, frozen, 15, preferences=(target ^ 15, target))
        vote_sets = ((0,) * 7, (*votes[:4], 0, 0, 0), (0, 0, 0, 0, *votes[4:]), votes)
        costs = []
        for evidence in vote_sets:
            new = propose_update(current, program.trainable_signals, (evidence,), 1)
            costs.append((forward(new.program, signal, 4)[2] ^ target).bit_count())
        self.assertEqual(costs, [2, 1, 0, 3])
        self.assertEqual(current.program.cells, (cell,))
        self.assertEqual(current.pressures, ((0,) * 7,))

    def test_weighted_unit_equivalence_uses_same_inertia_across_families(self):
        cell = DenseReceiver((0,), 0, 0b10)
        program = Program(1, (cell,), (1,))
        state = initialize_state(program, program.trainable_signals)
        full = batch_mask(64)
        columns = (full,)
        frozen = dense_trace(cell, columns, full)
        unit = dense_evidence(cell, columns, frozen, full, preferences=(0, full))
        scaled = dense_evidence(cell, columns, frozen, full, weight=encode_weights((16,) * 64))
        ordinary = propose_update(state, program.trainable_signals, (unit,), 32)
        normalized = propose_update(state, program.trainable_signals, (scaled,), 512)
        self.assertEqual(ordinary, normalized)
        self.assertEqual(ordinary.program.cells, (DenseReceiver((0,), 0b10, 0b11),))

    def test_analytic_fitting_discovers_nonmonotonic_response_and_count_alias(self):
        rows = ((0, 0), (1, 0), (0, 1), (1, 1))
        columns = as_columns(rows)
        cell = DenseReceiver((0, 1), 0b10_10, 0b100, False, True)
        frozen = dense_trace(cell, columns, 15)
        evidence = dense_evidence(cell, columns, frozen, 15, preferences=(0b1001, 0b0110))
        self.assertEqual(evidence, (-1, 2, -1))
        fitted = cell.with_table(sum((v > 0) << count for count, v in enumerate(evidence)))
        self.assertEqual(dense_trace(fitted, columns, 15).output, 0b0110)
        self.assertEqual(scalar_count(fitted, rows[1]), scalar_count(fitted, rows[2]))
        other = DenseReceiver((0, 1), 0b00_10, 0b110, False, False)
        self.assertNotEqual(scalar_output(other, rows[1]), scalar_output(other, rows[2]))

    def test_macro_credit_matches_explicit_unary_count_lut_graph(self):
        cell = DenseReceiver((2, 0, 1), 0b00_01_10, 0b0101)
        receiving = sum(((cell.activation >> pattern.bit_count()) & 1) << pattern for pattern in range(8))
        macro = Program(3, (cell, Cell(0b0110, (3, 1))), (4,))
        explicit = Program(3, (
            *(Cell(code, (source,)) for source, code in zip(cell.sources, cell.mixer_codes, strict=True)),
            Cell(receiving, (3, 4, 5)),
            Cell(0b0110, (6, 1)),
        ), (7,))
        rng = random.Random(1005)
        size = 67
        inputs = tuple(rng.getrandbits(size) for _ in range(3))
        targets = (rng.getrandbits(size),)
        observed = rng.getrandbits(size)
        a_cache, b_cache = {}, {}
        a = forward(macro, inputs, size, aggregation_cache=a_cache)
        b = forward(explicit, inputs, size, aggregation_cache=b_cache)
        common = (0, 1, 2, 6, 7)
        self.assertEqual(a, tuple(b[signal] for signal in common))

        for mode in ("consensus", "signed-raw", "signed-normalized"):
            if mode == "consensus":
                ap = consensus_credit(macro, a, targets, size, observed, aggregation_cache=a_cache)
                bp = consensus_credit(explicit, b, targets, size, observed, aggregation_cache=b_cache)
                av = entry_evidence(macro, a, ap, macro.trainable_signals, size, aggregation_cache=a_cache)
                bv = entry_evidence(explicit, b, bp, explicit.trainable_signals, size, aggregation_cache=b_cache)
            else:
                aw = graded_credit(macro, a, targets, size, observed, mode=mode, aggregation_cache=a_cache)
                bw = graded_credit(explicit, b, targets, size, observed, mode=mode, aggregation_cache=b_cache)
                ap, bp = aw.preferences, bw.preferences
                self.assertEqual(aw.weights, tuple(bw.weights[signal] for signal in common))
                av = weighted_entry_evidence(
                    macro, a, aw.weights, macro.trainable_signals, size, aggregation_cache=a_cache,
                )
                bv = weighted_entry_evidence(
                    explicit, b, bw.weights, explicit.trainable_signals, size, aggregation_cache=b_cache,
                )
            self.assertEqual(ap, tuple(bp[signal] for signal in common))
            count_votes = tuple(sum(v for p, v in enumerate(bv[3]) if p.bit_count() == k) for k in range(4))
            self.assertEqual(av[0], (*bv[0], *bv[1], *bv[2], *count_votes))
            self.assertEqual(av[1], bv[4])

    def test_shared_pair_constructed_once_across_backward_and_fitting(self):
        cell = DenseReceiver((0, 1, 2), 0b10_10_10, 0b1010)
        metrics = DenseMetrics()
        columns = (7, 5, 3)
        frozen = dense_trace(cell, columns, 7, metrics=metrics)
        self.assertEqual(metrics.shared_sensitivities, 0)
        self.assertEqual(len(tuple(dense_sensitivities(cell, columns, frozen, 7, metrics=metrics))), 3)
        self.assertEqual(len(dense_evidence(cell, columns, frozen, 7, preferences=(0, 7), metrics=metrics)), 10)
        self.assertEqual(metrics.shared_sensitivities, 1)
        self.assertEqual(metrics.sensitivity_requests, 2)
        self.assertEqual(metrics.source_connections, 3)
        self.assertEqual(metrics.contribution_entries, 6)


if __name__ == "__main__":
    unittest.main()
