"""Fixed-offset centered unary controls and forced-bit evidence."""

from collections import Counter
from itertools import product
from unittest import TestCase

from lrp.adaptation105 import propose_dense_update
from lrp.aggregation import decode_counts
from lrp.architecture import architecture_summary, model_from_payload, model_to_payload
from lrp.centered105 import center_threshold_body, centered_threshold
from lrp.dense import DenseReceiver, dense_evidence, dense_sensitivities, dense_trace, masked_hamming
from lrp.dense_architecture import build_dense_classifier
from lrp.dense_diagnostics import _count_displacement
from lrp.diagnostics105 import offset_displacement
from lrp.graded_credit import PackedWeight, unit_weight, weighted_entry_evidence, weight_at
from lrp.optimization import initialize_state
from lrp.program import Program, forward


def _inputs(fan_in):
    return tuple(sum(1 << word for word in range(1 << fan_in) if word >> source & 1) for source in range(fan_in))


def _threshold(fan_in, address):
    return ((1 << (fan_in + 1)) - 1) ^ ((1 << address) - 1)


def _affine(cell, word):
    slope = [(code >> 1) - (code & 1) for code in cell.mixer_codes]
    return cell.centered_offset + sum(
        weight * (2 * ((word >> source) & 1) - 1)
        for weight, source in zip(slope, cell.sources, strict=True)
    )


def _scalar_cost(output, weight, size):
    return sum(
        abs(value) for row in range(size)
        if (value := weight_at(weight, row)) and bool(output >> row & 1) != (value > 0)
    )


class CenteredDenseTests(TestCase):
    def test_exhaustive_matched_initial_threshold_and_affine_identity(self):
        fan = 3
        size = 1 << fan
        full = (1 << size) - 1
        inputs = _inputs(fan)
        for mixer, address in product(range(1 << (2 * fan)), range(fan + 2)):
            ordinary = DenseReceiver(tuple(range(fan)), mixer, _threshold(fan, address), True, False)
            centered = centered_threshold(ordinary)
            traced = dense_trace(centered, inputs, full)
            depths = decode_counts(traced.planes, size)
            self.assertEqual(traced.output, dense_trace(ordinary, inputs, full).output)
            self.assertEqual(centered.mixer, ordinary.mixer)
            self.assertEqual(centered.centered_offset, mixer.bit_count() - fan)
            for row, count in enumerate(depths):
                self.assertEqual(_affine(centered, row), count - fan + centered.centered_offset)
                self.assertEqual(masked_hamming(centered, row), (traced.output >> row) & 1)
            edited = centered.with_table(centered.table ^ 0b101010)
            for row in range(size):
                self.assertEqual(masked_hamming(edited, row), int(_affine(edited, row) >= 2 * address - fan))

    def test_centered_shared_source_sensitivity_uses_two_count_steps(self):
        size = 16
        full = (1 << size) - 1
        inputs = _inputs(4)
        centered = centered_threshold(DenseReceiver((0, 1, 2, 3), 0b11100100, _threshold(4, 2), True, False))
        # Reconsider after a real mixer edit so matching initialization does not
        # conceal mistakes in the centered contribution geometry.
        centered = centered.with_table(centered.table ^ 0b00010001)
        frozen = dense_trace(centered, inputs, full)
        masks = {index: (negative, positive) for index, negative, positive in
                 dense_sensitivities(centered, inputs, frozen, full)}
        self.assertEqual(set(masks), {j for j, code in enumerate(centered.mixer_codes) if code in (1, 2)})
        for j, (negative, positive) in masks.items():
            source0 = inputs[:j] + (0,) + inputs[j + 1:]
            source1 = inputs[:j] + (full,) + inputs[j + 1:]
            zero = dense_trace(centered, source0, full).output
            one = dense_trace(centered, source1, full).output
            self.assertEqual((negative, positive), (zero & ~one, one & ~zero))

    def test_dense_centered_mixer_evidence_matches_independent_forced_bits(self):
        size = 16
        full = (1 << size) - 1
        inputs = _inputs(4)
        centered = centered_threshold(DenseReceiver((0, 1, 2, 3), 0b11100100, _threshold(4, 2), True, False))
        wishes = (0b1010001000100101, 0b0101000111011010)
        weighted = PackedWeight((0b1000000000000100, wishes[0], wishes[0] & 0xF0F0),
                                (0b0100000000010000, wishes[1], wishes[1] & 0x0F0F))
        unit = unit_weight(*wishes)
        for changes in (0, 0b00000010, 0b10100101):
            changed = centered.with_table(centered.table ^ changes)
            frozen = dense_trace(changed, inputs, full)
            for weights, kwargs in ((unit, {"preferences": wishes}), (weighted, {"weight": weighted})):
                got = dense_evidence(changed, inputs, frozen, full, **kwargs)
                expected = []
                for p in range(changed.mixer_bits):
                    bit = 1 << p
                    zero = dense_trace(changed.with_table(changed.table & ~bit), inputs, full).output
                    one = dense_trace(changed.with_table(changed.table | bit), inputs, full).output
                    expected.append(_scalar_cost(zero, weights, size) - _scalar_cost(one, weights, size))
                self.assertEqual(got, tuple(expected))

    def test_centered_model_roundtrip_preserves_offset_and_frozen_activation(self):
        model = build_dense_classifier(4, (7,), 2, 2, 42, activation="threshold", train_mixer=True, train_activation=False)
        centered = center_threshold_body(model)
        inputs, size = _inputs(4), 16
        trace = forward(centered.program, inputs, size)
        self.assertEqual(trace, forward(model.program, inputs, size))
        packed = model_to_payload(centered)
        self.assertEqual(packed["cells"][0][0], "dense_centered")
        self.assertEqual(model_to_payload(model)["cells"][0][0], "dense")
        restored = model_from_payload(packed)
        self.assertEqual(centered, restored)
        self.assertEqual(forward(restored.program, inputs, size), trace)
        report = architecture_summary(restored)
        self.assertEqual((report["dense_activation_bits"], report["centered_dense_receivers"]), (63, 7))
        state = initialize_state(centered.program, centered.program.trainable_signals)
        weights = (PackedWeight(),) * 4 + (unit_weight((1 << size) - 1, 0),) * (len(trace) - 4)
        evidence = weighted_entry_evidence(centered.program, trace, weights, centered.program.trainable_signals, size)
        after = propose_dense_update(state, trace, evidence, size, 1, weights=weights, mode="independent")
        self.assertNotEqual(after.program, state.program)
        self.assertTrue(any(old.mixer != new.mixer for old, new in
                            zip(state.program.cells[:7], after.program.cells[:7], strict=True)))
        for old, new in zip(state.program.cells[:7], after.program.cells[:7], strict=True):
            self.assertEqual((old.centered_offset, old.activation), (new.centered_offset, new.activation))

    def test_matched_threshold_parity_allows_only_initial_downward_crossings(self):
        inputs, size = _inputs(3), 8
        full = (1 << size) - 1
        for mixer in range(64):
            ordinary = DenseReceiver((0, 1, 2), mixer, _threshold(3, 2), True, False)
            centered = centered_threshold(ordinary)
            frozen = dense_trace(centered, inputs, full)
            for p in range(centered.mixer_bits):
                alternate = dense_trace(centered.with_table(centered.table ^ (1 << p)), inputs, full)
                self.assertEqual(alternate.output & ~frozen.output, 0)

    def test_mixer_displacement_decomposes_flipped_slopes_and_neutral_constants(self):
        inputs, size = _inputs(3), 8
        full = (1 << size) - 1
        original = centered_threshold(DenseReceiver((0, 1, 2), 0b000010, _threshold(3, 2), True, False))
        # The first unary identity becomes a negation and a constant zero becomes constant one.
        edited = original.with_table(0b001101)
        old_counts = decode_counts(dense_trace(original, inputs, full).planes, size)
        new_counts = decode_counts(dense_trace(edited, inputs, full).planes, size)
        deltas = tuple(after - before for before, after in zip(old_counts, new_counts, strict=True))
        displacement = _count_displacement(original, edited, inputs, full, size, old_counts)
        self.assertEqual(displacement["signed_displacement_histogram"], Counter(deltas))
        self.assertEqual(displacement["changed_contribution_vectors"], 1)
        offset = offset_displacement(original, edited, old_counts, new_counts)
        self.assertEqual(offset["bipolar_offset"], 0)
        self.assertEqual(offset["mean_squared_input_dependent_shift"], 4)

    def test_centered_control_rejects_arbitrary_activation_and_adjustable_activation(self):
        for cell in (DenseReceiver((0, 1), 0, 0b010, True, False), DenseReceiver((0,), 0, 0b10, True, True)):
            with self.subTest(cell=cell), self.assertRaises(ValueError):
                centered_threshold(cell)
