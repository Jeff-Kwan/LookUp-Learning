"""Small independent checks for continuous computational presence."""

from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    from experiments.step12d_learning import update_scores
    from lcl.constructive import CompiledBank, ShallowProgram, initialize
    from lcl.constructive_scale import (
        _count_hidden_rechecks, contributions, decide, develop, develop_with_inertia, frozen_credit,
    )
    from lcl.plasticity import Established, Plasticity, PlasticityConfig, reflected_probability, transition_gains


@unittest.skipIf(np is None, "NumPy is optional")
class PlasticityTests(unittest.TestCase):
    def test_softmax_presence_uses_loss_of_actual_vote_changes(self):
        x = np.random.default_rng(32).integers(0, 2, (30, 6), dtype=np.uint8)
        y = x[:, 0]
        cfg = PlasticityConfig(objective="softmax", population=8, receiving_entries=16)
        learner = Plasticity(6, 2, cfg)

        def loss(scores):
            return np.logaddexp.reduce(scores, axis=1) - scores[np.arange(len(x)), y]

        changes = np.broadcast_to(np.array([[1, 0], [0, 1], [1, 1]]), (len(x), 3, 2))
        scores = np.tile([1, 3], (len(x), 1))
        np.testing.assert_allclose(transition_gains(scores, changes, y, "softmax"),
                                   np.column_stack([loss(scores) - loss(scores + delta)
                                                    for delta in changes.transpose(1, 0, 2)]), atol=1e-14)
        event_count = 0
        for _ in range(12):
            before = CompiledBank(learner.program()).scores(x)
            event = learner.step(x, before, y)
            after = CompiledBank(learner.program()).scores(x)
            np.testing.assert_array_equal(before + event.delta, after)
            self.assertAlmostEqual(event.joint_gain, (loss(before) - loss(after)).mean())
            event_count += len(event.added) + len(event.refinements)
        self.assertGreater(event_count, 0)
        self.assertEqual(Plasticity(6, 2, cfg, learner.payload()).payload(), learner.payload())

    def test_fixed_threshold_keeps_receiving_bits_unchanged(self):
        x = np.random.default_rng(42).integers(0, 2, (32, 16), dtype=np.uint8)
        for reference in (False, True):
            with self.subTest(linked_background=reference):
                cfg = PlasticityConfig(population=3, fixed_threshold=True)
                learner = Plasticity(16, 2, cfg)
                bank = learner.prospective
                reference_votes = contributions(bank, x, True) if reference else None
                scores = reference_votes.sum(axis=1) if reference else np.zeros((len(x), 2), dtype=int)
                np.testing.assert_array_equal(np.count_nonzero(bank.receiving == 0, axis=1), [8, 8, 8])
                changed, edits = develop_with_inertia(
                    bank, x, scores, x[:, 0], np.ones(3, dtype=bool), learner.bit_readiness,
                    decay_factor=1., threshold=.5, fixed_threshold=True, reference_votes=reference_votes)
                self.assertEqual(edits[1], 0)
                self.assertGreater(edits[0] + edits[2], 0)
                np.testing.assert_array_equal(changed.receiving, bank.receiving)

    def test_transition_gains_match_scalar_interventions_and_do_not_erase_small_gains(self):
        rng = np.random.default_rng(120401)
        scores = rng.integers(5, 16, (12, 3))
        votes = rng.integers(0, 2, (12, 4, 3))
        labels = rng.integers(0, 3, len(scores))
        row = np.arange(len(scores))

        def ce(s):
            return -np.log((s[row, labels] + 1) / (s.sum(axis=1) + 3))

        for direction in (-1, 1):
            gains = transition_gains(scores, direction * votes, labels)
            for j in range(votes.shape[1]):
                np.testing.assert_allclose(gains[:, j], ce(scores) - ce(scores + direction * votes[:, j]),
                                           atol=1e-15, rtol=0)
        large = np.array([[1_000_000, 1_000_000]], dtype=np.int64)
        correction = np.array([[[1, 0], [0, 1]]], dtype=np.int8)
        on, = transition_gains(large, correction, np.array([0]))
        off, = transition_gains(large, -correction, np.array([0]))
        self.assertTrue(on[0] > 0 > on[1])
        self.assertTrue(off[0] < 0 < off[1])

    def test_reference_transition_and_bit_credit_use_the_same_background(self):
        rng = np.random.default_rng(120412)
        x = rng.integers(0, 2, (20, 4), dtype=np.uint8)
        labels = rng.integers(0, 3, len(x))
        reference = initialize(4, 3, 3, 13, zero=False)
        candidate = replace(reference, modules=reference.modules[:1] + initialize(4, 3, 2, 42, zero=False).modules)
        old_votes = contributions(CompiledBank(reference), x, True)
        bank = CompiledBank(candidate)
        new_votes = contributions(bank, x, True)
        scores = old_votes.sum(axis=1)
        delta = new_votes - old_votes
        trace = frozen_credit(bank, x, scores, labels, True, "count", reference_votes=old_votes)
        hard_targets = np.eye(3)[labels]
        soft_targets = hard_targets * .8 + .2 / 3
        for targets, weights in ((labels, hard_targets), (soft_targets, soft_targets)):
            def loss(s):
                masses = s + 1
                return -(weights[:, None, :] * np.log(masses / masses.sum(axis=-1, keepdims=True))).sum(axis=-1)

            gain = transition_gains(scores, delta, targets)
            np.testing.assert_array_equal(gain[:, 0], 0.)
            np.testing.assert_allclose(gain, loss(scores[:, None, :]) - loss(scores[:, None, :] + delta),
                                       atol=1e-15)
        self.assertTrue(np.any(trace[2][:, 0]))
        for slot, module in enumerate(candidate.modules):
            single = CompiledBank(replace(candidate, modules=(module,)))
            separate = frozen_credit(single, x, scores - old_votes[:, slot], labels, True, "count")
            for actual, expected in zip(trace[1:], separate[1:], strict=True):
                np.testing.assert_array_equal(actual[:, slot:slot + 1], expected)

    def test_reference_commit_retains_history_and_resolves_retirement_conflict(self):
        config = PlasticityConfig(population=2, retire=True, restart=0.,
                                  reflected_replacement=False, retirement_budget_bits=14,
                                  budget_admission_offset=True, module_decay_factor=1.)
        learner = Plasticity(3, 2, config)
        basis = learner.prospective.program.modules[0]
        original = replace(basis, outputs=(3, 0))
        better = replace(basis, outputs=(0, 3))
        silent = replace(basis, outputs=(0, 0))
        learner.prospective = CompiledBank(replace(learner.interface, modules=(original, silent)))
        learner.bit_readiness["mixer"] = np.full((2, 3, 2), .375, dtype=np.float32)
        x = np.array([[0, 1, 0], [1, 1, 1]], dtype=np.uint8)
        y = np.zeros(len(x), dtype=np.intp)

        acquired = learner.step(x, np.zeros((len(x), 2), dtype=np.int64), y)
        self.assertEqual(acquired.added, (original,))
        self.assertEqual(learner.prospective.program.modules[0], original)
        self.assertEqual(learner.references.tolist(), [0, -1])
        np.testing.assert_array_equal(learner.bit_readiness["mixer"][0], .375)
        self.assertEqual(learner.readiness[0], 0.)
        learner.prospective = CompiledBank(replace(learner.interface, modules=(better, better)))
        before = CompiledBank(learner.program())
        data = SimpleNamespace(train=x.astype(np.float32), validation=x[::-1].astype(np.float32))
        cached = [before.scores(inputs.astype(np.uint8)) for inputs in (data.train, data.validation)]
        refined = learner.step(x, cached[0], 1 - y)
        self.assertEqual((refined.added, refined.removed, refined.refinements), ((), (), ((original, better),)))
        self.assertEqual(learner.active[0].identity, 0)
        self.assertEqual(learner.active[0].readiness, 0.)
        self.assertEqual(learner.active[0].birth, 1)
        self.assertEqual(learner.program().modules, (better,))
        self.assertEqual(learner.prospective.program.modules[0], better)
        np.testing.assert_array_equal(learner.bit_readiness["mixer"][0], .375)
        self.assertEqual(learner.readiness[0], 0.)
        update_scores(cached, data, refined, learner, np.arange(len(x)))
        np.testing.assert_array_equal(cached[0], [[0, 1], [0, 1]])
        np.testing.assert_array_equal(cached[1], cached[0])

        linked = replace(better, receiver=replace(better.receiver, activation=better.receiver.activation ^ 1))
        learner.prospective = CompiledBank(replace(learner.interface, modules=(linked, silent)))
        retired = learner.step(x, cached[0], y)
        self.assertEqual(retired.removed, (better,))
        self.assertEqual(retired.refinements, ())
        self.assertEqual(retired.recycled, 1)
        self.assertEqual(learner.prospective.program.modules, (linked, better))
        self.assertEqual(learner.references.tolist(), [-1, -1])
        np.testing.assert_array_equal(learner.bit_readiness["mixer"][0], .375)
        self.assertEqual(learner.readiness[0], 0.)
        reacquired = learner.step(x, np.zeros_like(cached[0]), 1 - y)
        self.assertIn(better, reacquired.added)
        self.assertEqual(learner.retirement_fates()["readmitted"], 1)
        self.assertIn(1, learner.references)

    def test_fresh_and_fork_choices_keep_at_most_one_candidate_per_active_reference(self):
        config = PlasticityConfig(population=4)
        learner = Plasticity(3, 2, config)
        modules = list(learner.prospective.program.modules)
        learner.active = [Established(module, 0, 0., identity) for identity, module in enumerate(modules[:2])]
        learner.references[0] = 0

        class ForkDraws:
            choices = iter((.75, .25))

            def random(self):
                return next(self.choices)

            def integers(self, size):
                if size != 1:
                    raise AssertionError("the already linked reference should be ineligible")
                return 0

        learner.fork_rng = ForkDraws()
        learner._initialize(np.array([1, 2, 3]), modules)
        self.assertEqual(learner.references.tolist(), [0, -1, 1, -1])
        self.assertIs(modules[2], learner.active[1].module)

    def test_additive_readiness_uses_retained_fraction_by_default(self):
        config = PlasticityConfig()
        self.assertEqual(config.module_decay_factor, .99)
        self.assertEqual(config.bit_decay_factor, 1.)
        gains = np.array([[2., -2., 0.], [2., -2., 0.]])
        signal = config.observe_readiness(np.array([0., -10., -2.]), gains)
        np.testing.assert_allclose(signal, [1., -10.9, -1.98])
        np.testing.assert_array_equal(signal >= config.module_threshold, [True, False, False])
        np.testing.assert_allclose(reflected_probability(np.array([-11., -10., -5.25, -.5, 0.])),
                                   [1., 1., .5, 0., 0.])

    def test_module_decay_override_preserves_bit_history(self):
        cfg = PlasticityConfig(population=1, retire=True, restart=0., reflected_replacement=False,
                               bit_decay_factor=1., module_decay_factor=.99)
        learner = Plasticity(3, 2, cfg)
        silent = replace(learner.prospective.program.modules[0], outputs=(0, 0))
        learner.prospective = CompiledBank(replace(learner.interface, modules=(silent,)))
        learner.active = [Established(silent, 0, -2., 0)]
        learner.readiness[:] = [-1.]
        learner.bit_readiness["mixer"] = np.full((1, 3, 2), -2.)
        x = np.zeros((2, 3), dtype=np.uint8)
        learner.step(x, np.zeros((2, 2), dtype=int), np.zeros(2, dtype=int))
        np.testing.assert_allclose(learner.readiness, [-.99])
        self.assertAlmostEqual(learner.active[0].readiness, -1.98)
        np.testing.assert_array_equal(learner.bit_readiness["mixer"], -2.)

    def test_tanh_accumulation_uses_the_same_scale_for_modules_and_bits(self):
        scale = .1
        cfg = PlasticityConfig(tanh_scale=scale)
        gains = np.array([[2., -2.], [2., -2.]])
        prior = np.array([.05, -1.])
        updated = cfg.observe_readiness(prior, gains)
        np.testing.assert_allclose(updated, np.tanh(prior + scale * np.array([1., -1.])))
        self.assertTrue(np.all(np.abs(updated) <= 1.))
        self.assertEqual(cfg.module_decay_factor, 1.)
        self.assertEqual((cfg.bit_threshold, cfg.module_threshold), (.05, .1))
        cfg_other_scale = PlasticityConfig(tanh_scale=.25)
        self.assertEqual((cfg_other_scale.bit_threshold, cfg_other_scale.module_threshold), (.125, .25))
        with self.assertRaisesRegex(ValueError, "decay factors of 1"):
            PlasticityConfig(bit_decay_factor=.99, tanh_scale=scale)

        bank = CompiledBank(initialize(4, 2, 2, 42, zero=False))
        x = np.random.default_rng(42).integers(0, 2, (16, 4), dtype=np.uint8)
        additive = {name: np.full(getattr(bank, name).shape, -9.)
                    for name in ("mixer", "receiving", "head")}
        bounded = {name: scale * values for name, values in additive.items()}
        for state, setting, threshold in ((additive, None, .5), (bounded, scale, .05)):
            _, edits = develop_with_inertia(
                bank, x, np.zeros((len(x), 2), dtype=int), x[:, 0], np.ones(2, dtype=bool),
                state, decay_factor=1., threshold=threshold, tanh_scale=setting)
            self.assertEqual(edits, (0, 0, 0))
        for name in bounded:
            np.testing.assert_allclose(bounded[name], np.tanh(additive[name] * scale))
            self.assertTrue(np.all(np.abs(bounded[name]) <= 1.))

    def test_native_reflected_replacement_preserves_curve(self):
        scores = np.array([-11., -10., -5.25, -.5, 0., .5])
        for scale in (.1, .25):
            np.testing.assert_allclose(reflected_probability(scale * scores, scale), reflected_probability(scores))
        self.assertEqual(reflected_probability(np.array([-1.]), .1)[0], 1.)
        self.assertEqual(reflected_probability(np.array([-.05]), .1)[0], 0.)

    def test_native_tanh_budget_saturates_admission_and_retirement_but_allows_refinement(self):
        x = np.zeros((2, 3), dtype=np.uint8)
        labels = np.zeros(len(x), dtype=np.intp)
        for budget, admission_offset, added, removed in ((84, True, 2, 1), (42, True, 0, 2),
                                                          (21, True, 0, 2), (42, False, 3, 2)):
            with self.subTest(budget=budget, admission_offset=admission_offset):
                cfg = PlasticityConfig(population=4, retire=True, restart=0.,
                                       reflected_replacement=False, tanh_scale=.1, retirement_budget_bits=budget,
                                       budget_admission_offset=admission_offset)
                learner = Plasticity(3, 2, cfg)
                module = learner.prospective.program.modules[0]
                published = replace(module, outputs=(0, 3))
                candidate = replace(module, outputs=(3, 0))
                learner.active = [Established(published, 0, 0., i) for i in range(3)]
                learner.references[0] = 0
                learner.next_identity = 3
                learner.prospective = CompiledBank(replace(learner.interface, modules=(candidate,) * 4))
                learner.retirement = SimpleNamespace(choice=lambda *args, **kwargs: np.arange(3))
                self.assertEqual(learner.committed_lut_bits, 42)
                scores = CompiledBank(learner.program()).scores(x)
                # Inject post-update signals to exercise exact floating-point saturation.
                cutoff = cfg.module_threshold - .5 * (1. + cfg.module_threshold)
                off = [-1., cutoff, np.nextafter(cutoff, np.inf)] if budget == 84 else [-1., -1., -1.]
                with patch.object(PlasticityConfig, "observe_readiness",
                                  side_effect=(np.array([.11, .54, .55, 1.]), np.array(off))):
                    event = learner.step(x, scores, labels)
                self.assertEqual(event.refinements, ((published, candidate),))
                self.assertEqual(len(event.added), added)
                self.assertEqual(len(event.removed), removed)
                if budget == 84:
                    np.testing.assert_array_equal(event.activated, [True, False, True, True])
                    np.testing.assert_array_equal(event.retired, [False, False, True])
                np.testing.assert_array_equal(scores + event.delta, CompiledBank(learner.program()).scores(x))

    def test_reflected_replacement_closes_only_overwritten_retirement_episodes(self):
        config = PlasticityConfig(population=4, restart=0., module_decay_factor=1.)
        learner = Plasticity(3, 2, config)
        neutral = replace(learner.prospective.program.modules[0], outputs=(0, 0))
        learner.prospective = CompiledBank(replace(learner.interface, modules=(neutral,) * 4))
        learner.readiness[:] = [-1.2, -.4, -1.4, 0.]
        learner.recycled_slots[:] = [True, True, False, False]
        rng = learner.post_rng

        class FixedDraws:
            def random(self, size):
                return np.array([.01, 0., .01, 0.])

            def integers(self, *args, **kwargs):
                return rng.integers(*args, **kwargs)

        learner.post_rng = FixedDraws()
        x = np.array([[0, 1, 0], [1, 0, 1]], dtype=np.uint8)
        event = learner.step(x, np.zeros((2, 2), dtype=np.int32), np.zeros(2, dtype=np.intp))
        self.assertEqual(event.reflected_replacements, 2)
        self.assertEqual(learner.retirement_fates(),
                         {"start_update": 0, "retired": 2, "readmitted": 0, "discarded": 1, "pending": 1})
        np.testing.assert_array_equal(learner.ages, [0, 1, 0, 1])
        np.testing.assert_allclose(learner.readiness, [0., -.4, 0., 0.])

    def test_bit_inertia_uses_decay_masks_and_reset(self):
        bank = CompiledBank(initialize(4, 2, 2, 42, zero=False))
        x = np.zeros((8, 4), dtype=np.uint8)
        history = {name: np.full(getattr(bank, name).shape, 3.)
                   for name in ("mixer", "receiving", "head")}
        changed, edits = develop_with_inertia(
            bank, x, np.zeros((len(x), 2), dtype=int), x[:, 0], np.array([True, False]),
            history, decay_factor=.99, threshold=.5)
        for name, count in zip(history, edits, strict=True):
            selected = [0, 2] if name == "head" else [0]
            untouched = [1, 3] if name == "head" else [1]
            bits, output = getattr(bank, name), getattr(changed, name)
            self.assertEqual(count, bits[selected].size)
            np.testing.assert_array_equal(output[selected], bits[selected] ^ 1)
            np.testing.assert_array_equal(output[untouched], bits[untouched])
            np.testing.assert_array_equal(history[name][selected], 0.)
        np.testing.assert_allclose(history["mixer"][1, :, 1], 2.97)

    def test_retirement_budget_uses_unclamped_committed_lut_size(self):
        # Six three-input, two-class modules occupy 84 bits in the LUT encoding.
        x = np.zeros((2, 3), dtype=np.uint8)
        labels = np.zeros(len(x), dtype=np.intp)
        readiness = [-.1, 0., .25, .5, .75, 1.]
        for budget, expected in [(None, 1), (168, 2), (84, 4), (42, 6)]:
            with self.subTest(budget=budget):
                config = PlasticityConfig(population=6, restart=0., retire=True,
                                          reflected_replacement=False, retirement_budget_bits=budget,
                                          module_decay_factor=1.)
                learner = Plasticity(3, 2, config)
                silent = replace(learner.prospective.program.modules[0], outputs=(0, 0))
                learner.active = [Established(silent, 0, score, i) for i, score in enumerate(readiness)]
                learner.next_identity = len(readiness)
                learner.prospective = CompiledBank(replace(learner.interface, modules=(silent,) * 6))
                self.assertEqual(learner.committed_lut_bits, 84)
                restored = Plasticity(3, 2, config, learner.payload())
                result = restored.step(x, np.zeros((len(x), 2), dtype=int), labels)
                self.assertEqual(len(result.removed), expected)
                self.assertEqual(restored.committed_lut_bits, (6 - expected) * 14)
                self.assertEqual(result.added, ())

    def test_retirement_budget_offset_is_independent_of_the_module_threshold(self):
        # Two three-input, two-class modules occupy 28 bits, giving an offset of .5.
        config = PlasticityConfig(population=2, retire=True, restart=0., module_threshold=2.,
                                  retirement_budget_bits=56, reflected_replacement=False, module_decay_factor=1.)
        learner = Plasticity(3, 2, config)
        silent = replace(learner.prospective.program.modules[0], outputs=(0, 0))
        learner.active = [Established(silent, 0, 1.5, 0), Established(silent, 0, 1.75, 1)]
        learner.next_identity = 2
        learner.prospective = CompiledBank(replace(learner.interface, modules=(silent,) * 2))
        saved = learner.payload()
        self.assertEqual(saved["config"]["retirement_budget_rule"], "offset")
        learner = Plasticity(3, 2, config, saved)
        x = np.zeros((2, 3), dtype=np.uint8)
        result = learner.step(x, np.zeros((2, 2), dtype=int), np.zeros(2, dtype=int))
        self.assertEqual(result.removed, (silent,))
        self.assertEqual(learner.active[0].readiness, 1.5)
        self.assertEqual(result.added, ())

        saved["config"].pop("retirement_budget_rule")
        with self.assertRaisesRegex(ValueError, "historical budget multiplier"):
            PlasticityConfig.from_checkpoint(saved["config"])
        saved["config"]["module_threshold"] = 1.
        self.assertEqual(PlasticityConfig.from_checkpoint(saved["config"]).module_threshold, 1.)

    def test_budget_admission_offset_uses_the_same_frozen_size_as_retirement(self):
        config = PlasticityConfig(population=3, retire=True, restart=0., reflected_replacement=False,
                                  retirement_budget_bits=56, budget_admission_offset=True, module_decay_factor=1.)
        learner = Plasticity(3, 2, config)
        silent = replace(learner.prospective.program.modules[0], outputs=(0, 0))
        learner.active = [Established(silent, 0, .5, 0), Established(silent, 0, .75, 1)]
        learner.next_identity = 2
        learner.prospective = CompiledBank(replace(learner.interface, modules=(silent,) * 3))
        learner.readiness[:] = [-2., 1.25, 1.5]
        x = np.zeros((2, 3), dtype=np.uint8)
        result = learner.step(x, np.zeros((2, 2), dtype=int), np.zeros(2, dtype=int))
        self.assertEqual(learner.committed_lut_bits, 28)
        self.assertEqual(result.added, (silent,))
        self.assertEqual(result.removed, (silent,))
        self.assertEqual(learner.active[0].readiness, .5)
        np.testing.assert_array_equal(learner.readiness, [0., 1.25, 0.])
        self.assertEqual(learner.retirement_fates()["pending"], 1)

    def test_retirement_and_admission_update_the_same_frozen_scores(self):
        config = PlasticityConfig(population=3, retirement_sample=2, restart=0., retire=True,
                                  reflected_replacement=False)
        learner = Plasticity(4, 2, config)
        modules = learner.prospective.program.modules
        good = [replace(m, outputs=(3, 0)) for m in modules]
        bad = [replace(m, outputs=(0, 3)) for m in modules]
        learner.prospective = CompiledBank(replace(learner.interface, modules=tuple(good)))
        learner.active = [Established(m, -i, 0., i) for i, m in enumerate(bad)]
        learner.next_identity = len(bad)
        untouched = learner.active[1]
        learner.ages[:] = [2, 7, 10]
        learner.readiness[:] = [1., -1., 1.]

        class SelectRetirees:
            def choice(self, *args, **kwargs):
                return np.array([0, 2])

        learner.retirement = SelectRetirees()
        x = np.array([[0, 1, 1, 0], [1, 0, 1, 1], [0, 1, 0, 1]], dtype=np.uint8)
        y = np.zeros(len(x), dtype=np.intp)
        before = CompiledBank(learner.program())
        scores = before.scores(x)
        train = np.vstack((x, 1-x)).astype(np.float32)
        validation = np.roll(x, 1, axis=1).astype(np.float32)
        caches = [before.scores(z.astype(np.uint8)) for z in (train, validation)]
        event = learner.step(x, scores, y)
        self.assertEqual(event.added, (good[0], good[2]))
        self.assertEqual(event.removed, (bad[0], bad[2]))
        self.assertEqual(event.activated_ages.tolist(), [3, 11])
        self.assertEqual(event.retired_ages.tolist(), [1, 3])
        self.assertIs(learner.active[0], untouched)
        self.assertEqual(untouched.readiness, 0.)
        self.assertEqual(event.recycled, 1)
        self.assertEqual(learner.retirement_fates()["pending"], 1)
        self.assertEqual(learner.retirement_fates()["discarded"], 1)
        after = CompiledBank(learner.program())
        np.testing.assert_array_equal(scores + event.delta, after.scores(x))
        update_scores(caches, SimpleNamespace(train=train, validation=validation), event, learner, np.arange(len(x)))
        for z, cached in zip((train, validation), caches, strict=True):
            np.testing.assert_array_equal(cached, after.scores(z.astype(np.uint8)))

    def test_threshold_seeds_and_ordinary_learning_can_leave_thresholds(self):
        p = initialize(6, 3, 48, 120403, zero=False)
        start = CompiledBank(p)
        self.assertTrue(np.all(np.diff(start.receiving.astype(int), axis=1) >= 0))
        rng = np.random.default_rng(120403)
        x = rng.integers(0, 2, (63, 6), dtype=np.uint8)
        y = rng.integers(0, 3, len(x))
        new, _, _ = develop(start, x, np.zeros((len(x), 3), dtype=np.int64), y,
                            independent=True, objective="count")
        self.assertTrue(np.any(np.diff(new.receiving.astype(int), axis=1) < 0))

    def test_shared_exact_odds_rechecks_match_independent_interventions(self):
        rng = np.random.default_rng(120406)
        p = initialize(5, 3, 3, 91, zero=False)
        bank = CompiledBank(p)
        x = rng.integers(0, 2, (24, 5), dtype=np.uint8)
        y = rng.integers(0, 3, len(x))
        for scores in (np.zeros((len(x), 3), dtype=np.int64), rng.integers(0, 30, (len(x), 3))):
            trace, votes, *_ = frozen_credit(bank, x, scores, y, True, "count")
            for name in ("mixer", "receiving"):
                tables = getattr(bank, name)
                actual = np.empty(tables.shape, dtype=bool)
                _count_hidden_rechecks(name, bank, trace, scores, y, votes, np.ones_like(actual), actual)
                for key in np.ndindex(tables.shape):
                    i = key[0]
                    change = tables.copy()
                    change[key] ^= 1
                    changed = CompiledBank(bank.revised(**{
                        family: change if family == name else getattr(bank, family)
                        for family in ("mixer", "receiving", "head")}))
                    after = scores + contributions(changed, x, True)[:, i]
                    self.assertEqual(actual[key], decide(scores + votes[:, i], after, y, "count")[1] > 0)

    def test_reference_checkpoint_migrates_the_old_mode_flags(self):
        config = PlasticityConfig(tanh_scale=.1)
        settings = config.checkpoint_settings()
        self.assertEqual(PlasticityConfig.from_checkpoint({**settings, "stochastic_presence": False}), config)
        stochastic = PlasticityConfig(tanh_scale=.1, stochastic_presence=True)
        self.assertEqual(PlasticityConfig.from_checkpoint(stochastic.checkpoint_settings()), stochastic)
        with self.assertRaisesRegex(ValueError, "historical learner"):
            PlasticityConfig.from_checkpoint({**settings, "stochastic_tanh": True})

    def test_serialized_state_continues_exactly(self):
        configs = (
            PlasticityConfig(population=10, retirement_sample=4, retire=True,
                             bit_decay_factor=.99, module_decay_factor=.99),
            PlasticityConfig(population=10, retirement_sample=4, retire=True,
                             restart=.3, retirement_budget_bits=500, budget_admission_offset=True),
            PlasticityConfig(population=10, retirement_sample=4, retire=True,
                             tanh_scale=.1, restart=.3, retirement_budget_bits=500, budget_admission_offset=True),
            PlasticityConfig(population=10, retirement_sample=4, receiving_entries=4, surrogate_mixer_credit="adaptive"),
            PlasticityConfig(population=10, retirement_sample=4, fixed_threshold=True,
                             surrogate_mixer_credit="narrow", surrogate_radius=1),
            PlasticityConfig(population=10, retirement_sample=4, receiving_entries=4,
                             surrogate_mixer_credit="narrow", surrogate_radius=4),
        )
        for config in configs:
            with self.subTest(config=config):
                learner = Plasticity(5, 3, config)
                rng = np.random.default_rng(120404)
                for i in range(20):
                    x = rng.integers(0, 2, (24, 5), dtype=np.uint8)
                    y = (x[:, 0] + x[:, 1]) % 3
                    scores = CompiledBank(learner.program()).scores(x)
                    event = learner.step(x, scores, y)
                    np.testing.assert_array_equal(CompiledBank(learner.program()).scores(x), scores + event.delta)
                    if i == 9:
                        resumed = Plasticity(5, 3, config, learner.payload())
                    elif i > 9:
                        resumed.step(x, scores, y)
                        self.assertEqual(learner.payload(), resumed.payload())

    def test_forgotten_fraction_checkpoint_migration_preserves_both_factors(self):
        cfg = PlasticityConfig(retire=True, retirement_budget_bits=50_000)
        saved = Plasticity(3, 2, cfg).payload()
        settings = saved["config"]
        del settings["bit_decay_factor"], settings["module_decay_factor"]
        settings.update(decay=0., module_decay=.01)
        migrated = Plasticity(3, 2, cfg, saved).payload()["config"]
        self.assertEqual(migrated["bit_decay_factor"], 1.)
        self.assertEqual(migrated["module_decay_factor"], .99)
        settings["module_decay"] = None
        self.assertEqual(PlasticityConfig.from_checkpoint(settings).module_decay_factor, 1.)
        settings["decay"] = .02
        migrated_cfg = PlasticityConfig.from_checkpoint(settings)
        self.assertEqual(migrated_cfg.bit_decay_factor, .98)
        self.assertEqual(migrated_cfg.module_decay_factor, .98)

    def test_normalized_tanh_checkpoint_migrates_state_and_custom_thresholds_once(self):
        cfg = PlasticityConfig(population=2, retire=True, tanh_scale=.25, bit_threshold=.1875,
                               module_threshold=.3125, retirement_budget_bits=50,
                               budget_admission_offset=True)
        learner = Plasticity(3, 2, cfg)
        learner.active = [Established(learner.prospective.program.modules[0], 0, -.75, 0)]
        learner.references[0] = 0
        learner.next_identity = 1
        learner.readiness[:] = [.125, 1.]
        for family in ("mixer", "receiving", "head"):
            learner.bit_readiness[family] = np.full(getattr(learner.prospective, family).shape, .0625,
                                                   dtype=np.float32)
        expected = learner.payload()
        legacy = learner.payload()
        legacy["config"].pop("tanh_readiness_units")
        legacy["config"].update(retirement_budget_rule="offset", bit_threshold=.75, module_threshold=1.25)
        legacy["readiness"] = [.5, 4.]
        legacy["off_readiness"] = [-3.]
        legacy["bit_readiness"] = {name: (values * 4.).tolist() for name, values in learner.bit_readiness.items()}

        self.assertEqual(PlasticityConfig.from_checkpoint(legacy["config"]), cfg)
        migrated = Plasticity(3, 2, cfg, legacy).payload()
        self.assertEqual(migrated["config"]["tanh_readiness_units"], "native")
        self.assertEqual(migrated["config"]["retirement_budget_rule"], "tanh_endpoint_offset")
        self.assertEqual(migrated, expected)
        self.assertEqual(Plasticity(3, 2, cfg, migrated).payload(), expected)

    def test_original_turnover_checkpoint_is_readable_as_an_executable(self):
        config = PlasticityConfig(population=2)
        saved = Plasticity(3, 2, config).payload()
        saved["config"]["reference_candidates"] = False
        self.assertEqual(CompiledBank(ShallowProgram.from_payload(saved["active"])).program.width, 0)
        with self.assertRaisesRegex(ValueError, "historical learner"):
            Plasticity(3, 2, config, saved)
        del saved["config"]["reference_candidates"]
        with self.assertRaisesRegex(ValueError, "historical learner"):
            Plasticity(3, 2, config, saved)

    def test_recycled_candidate_keeps_lineage_through_admission(self):
        cfg = PlasticityConfig(population=3, restart=0., retire=True, reflected_replacement=False)
        learner = Plasticity(4, 2, cfg)
        old = replace(learner.prospective.program.modules[0], outputs=(0, 3))
        learner.active = [Established(old, 0, 1., 0)]
        learner.next_identity = 1
        learner.prospective = CompiledBank(replace(learner.interface, modules=(old,) * 3))
        learner.readiness[:] = [-.1, -.7, -.3]
        x = np.array([[0, 1, 0, 1], [1, 0, 1, 0]], dtype=np.uint8)
        scores = CompiledBank(learner.program()).scores(x)
        event = learner.step(x, scores, np.zeros(len(x), dtype=np.intp))
        self.assertEqual(event.removed, (old,))
        self.assertEqual(learner.prospective.program.modules[1], old)
        self.assertEqual(learner.readiness[1], 0.)
        self.assertEqual(learner.ages[1], 0)
        self.assertEqual(learner.retirement_fates()["pending"], 1)
        restored = Plasticity(4, 2, cfg, learner.payload())
        restored.readiness[1] = 1.
        restored.step(x, np.zeros_like(scores), np.ones(len(x), dtype=np.intp))
        self.assertEqual(restored.retirement_fates(),
                         {"start_update": 0, "retired": 1, "readmitted": 1, "discarded": 0, "pending": 0})

    def test_soft_targets_match_weighted_count_loss(self):
        rng = np.random.default_rng(120411)
        x = rng.integers(0, 2, (32, 4), dtype=np.uint8)
        scores = rng.integers(2, 8, (len(x), 2))
        values = rng.uniform(0., 1., len(x))
        labels = np.column_stack((1 - values, values))
        program = initialize(4, 2, 3, 13, zero=False)
        bank = CompiledBank(program)
        votes = contributions(bank, x, True)

        def loss(s):
            masses = s + 1
            return -(labels[:, None, :] * np.log(masses / masses.sum(axis=-1, keepdims=True))).sum(axis=-1)

        for direction in (-1, 1):
            baseline = scores[:, None, :]
            np.testing.assert_allclose(transition_gains(scores, direction * votes, labels),
                                       loss(baseline) - loss(baseline + direction * votes), atol=1e-14)


if __name__ == "__main__":
    unittest.main()
