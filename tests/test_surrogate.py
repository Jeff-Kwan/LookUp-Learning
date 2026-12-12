"""Raw-count surrogate geometry and locally additive mixer evidence."""

from dataclasses import replace
from itertools import product
import unittest

import numpy as np

from lcl.constructive import CompiledBank, initialize
from lcl.constructive_scale import develop_with_inertia, frozen_credit
from lcl.plasticity import PlasticityConfig
from lcl.surrogate import adaptive_count_slopes, narrow_count_slopes


class AdaptiveSurrogateTests(unittest.TestCase):
    def test_midpoint_geometry_and_normalized_threshold_equivalence(self):
        expected = [0., 0., 1 / 4, 1 / 4, 1 / 5, 1 / 5, 0., 0., 0.]
        threshold = (1 << 9) - (1 << 4)
        for word, entries in ((threshold, 9), (0b10, 2), (0xff00, 16)):
            with self.subTest(entries=entries):
                slopes = adaptive_count_slopes(word, 8, entries)
                np.testing.assert_allclose(slopes, expected)
                self.assertIs(slopes, adaptive_count_slopes(word, 8, entries))
                self.assertFalse(slopes.flags.writeable)

    def test_nonmonotone_regions_constant_tables_and_unreachable_addresses(self):
        np.testing.assert_allclose(adaptive_count_slopes(0b00000011100, 10, 11),
                                   [0., 1 / 2, 1 / 3, 0., -1 / 3, -1 / 6, -1 / 6, -1 / 6, 0., 0., 0.])
        np.testing.assert_allclose(adaptive_count_slopes(0b0001, 3, 4), [0., -1 / 3, 0., 0.])
        np.testing.assert_array_equal(adaptive_count_slopes(0, 6, 7), 0.)
        np.testing.assert_array_equal(adaptive_count_slopes(0xff, 2, 8), 0.)
        # Counts 0, 1, 2 visit addresses 0, 4, and 7. Other bits may differ.
        np.testing.assert_allclose(adaptive_count_slopes(0b10010000, 2, 8), [0., .5, 0.])
        np.testing.assert_array_equal(adaptive_count_slopes(0b11111110, 2, 8),
                                      adaptive_count_slopes(0b10010000, 2, 8))

    def test_narrow_rule_uses_the_four_raw_counts_around_the_switch(self):
        threshold = (1 << 785) - (1 << 392)
        expected = np.zeros(785, dtype=np.float32)
        expected[390:394] = .25
        np.testing.assert_array_equal(narrow_count_slopes(threshold, 784, 785), expected)
        np.testing.assert_array_equal(narrow_count_slopes(0b10, 784, 2), expected)
        np.testing.assert_array_equal(narrow_count_slopes(0b1110, 3, 4), [.25, .25, .25, 0.])
        np.testing.assert_array_equal(narrow_count_slopes(0, 3, 4), 0.)

    def test_narrow_radius_extends_the_same_slope_on_either_side(self):
        threshold = (1 << 785) - (1 << 392)
        for radius in (1, 2, 4):
            with self.subTest(radius=radius):
                expected = np.zeros(785, dtype=np.float32)
                expected[392 - radius:392 + radius] = .25
                np.testing.assert_array_equal(narrow_count_slopes(threshold, 784, 785, radius), expected)
                np.testing.assert_array_equal(narrow_count_slopes(0b10, 784, 2, radius), expected)
        np.testing.assert_array_equal(narrow_count_slopes(0b0100, 8, 4, radius=1),
                                      [0., 0., 0., .25, .25, -.25, -.25, 0., 0.])
        np.testing.assert_array_equal(narrow_count_slopes(0b0100, 8, 4, radius=4),
                                      [.25, .25, 0., 0., 0., 0., 0., 0., -.25])
        with self.assertRaisesRegex(ValueError, "positive integer"):
            narrow_count_slopes(threshold, 784, 785, radius=0)

    def test_narrow_rising_and_falling_bands_cancel_in_their_overlap(self):
        np.testing.assert_array_equal(narrow_count_slopes(0b0000100, 6, 7),
                                      [.25, 0., 0., 0., -.25, 0., 0.])
        np.testing.assert_array_equal(narrow_count_slopes(0b00011, 4, 5),
                                      [-.25, -.25, -.25, -.25, 0.])
        np.testing.assert_array_equal(narrow_count_slopes(0b0100, 8, 4),
                                      [0., 0., .25, .25, 0., 0., -.25, -.25, 0.])

    def test_checkpoint_accepts_the_previous_boolean_adaptive_setting(self):
        adaptive = PlasticityConfig(surrogate_mixer_credit="adaptive")
        saved = adaptive.checkpoint_settings()
        self.assertEqual(PlasticityConfig.from_checkpoint({**saved, "surrogate_mixer_credit": True}), adaptive)
        exact = PlasticityConfig()
        self.assertEqual(PlasticityConfig.from_checkpoint({**exact.checkpoint_settings(),
                                                           "surrogate_mixer_credit": False}), exact)
        narrow = PlasticityConfig(surrogate_mixer_credit="narrow")
        old_narrow = narrow.checkpoint_settings()
        del old_narrow["surrogate_radius"]
        self.assertEqual(PlasticityConfig.from_checkpoint(old_narrow), narrow)

    def test_visit_normalized_mixer_evidence_uses_the_actual_squared_surrogate(self):
        x = np.asarray(list(product((0, 1), repeat=6)), dtype=np.uint8)
        program = initialize(6, 2, 1, 42, receiving_entries=7)
        first, = program.modules
        receiver = replace(first.receiver, mixer=sum(2 << (2 * i) for i in range(6)), activation=0b0011100)
        bank = CompiledBank(replace(program, modules=(replace(first, receiver=receiver, outputs=(2, 1)),)))
        active = np.stack((x[:, 0] + 1, x[:, 1] + 2), axis=1).astype(np.int64)
        labels = x[:, 2].astype(np.intp)
        trace, _, wish, _, _ = frozen_credit(bank, x, active, labels, True, "count")
        slopes = np.array([0., .5, 1 / 3, 0., -1 / 3, -.5, 0.])
        expected_examples = wish[:, 0] * slopes[trace.counts[:, 0]]
        surrogate, exact = {}, {}
        for mode, history in (("adaptive", surrogate), (None, exact)):
            updated, edits = develop_with_inertia(
                bank, x, active, labels, np.ones(1, dtype=bool), history, decay_factor=1.,
                threshold=2., surrogate_mixer_credit=mode)
            self.assertEqual(edits, (0, 0, 0))
            self.assertEqual(updated.program, bank.program)
        for j, address in np.ndindex(6, 2):
            signed = (1 - 2 * int(bank.mixer[0, j, address])) * expected_examples[x[:, j] == address]
            norm = np.sqrt(len(signed) * np.dot(signed, signed))
            expected = signed.sum() / norm if norm else 0.
            np.testing.assert_allclose(surrogate["mixer"][0, j, address], expected, rtol=0, atol=1e-6)
        self.assertFalse(np.array_equal(surrogate["mixer"], exact["mixer"]))
        for name in ("receiving", "head"):
            np.testing.assert_array_equal(exact[name], surrogate[name])
