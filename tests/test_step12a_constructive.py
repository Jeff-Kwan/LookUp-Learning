"""Independent execution checks for additive learning and score consolidation."""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    from experiments.step126_geometry import flip_model, packed_scores
    from experiments.step126_learning import losses
    from experiments.step126_tasks import tasks
    from experiments.step12a_learning import Case, ROOT, partitions, run
    from lcl.consolidation import consolidate, count_signature
    from lcl.constructive import (
        CompiledBank, Module, Prospective, ShallowProgram, gain_decision, initialize, mixture,
    )
    from lcl.dense import DenseReceiver


@unittest.skipIf(np is None, "NumPy is optional")
class ConstructiveTests(unittest.TestCase):
    def test_empty_append_and_uniform(self):
        task = tasks()["majority"]
        empty = ShallowProgram(6, 2)
        self.assertEqual(ShallowProgram.from_payload(empty.to_payload()), empty)
        zeros = CompiledBank(empty).scores(task.inputs)
        np.testing.assert_array_equal(zeros, np.zeros((64, 2), dtype=np.int64))
        np.testing.assert_allclose(losses(zeros, task.targets), np.log(2))
        left = initialize(6, 2, 3, 12, zero=False)
        right = initialize(6, 2, 2, 13, zero=False)
        joined = left.append(right)
        np.testing.assert_array_equal(CompiledBank(joined).scores(task.inputs),
                                      packed_scores(joined.to_model(), task.inputs)[1])
        np.testing.assert_array_equal(CompiledBank(joined).scores(task.inputs),
                                      packed_scores(left.to_model(), task.inputs)[1] + packed_scores(right.to_model(), task.inputs)[1])
        self.assertEqual(ShallowProgram.from_model(joined.to_model()), joined)
        self.assertEqual(joined.modules[:left.width], left.modules)
        with self.assertRaises(ValueError):
            left.append(ShallowProgram(5, 2))
        with self.assertRaises(OverflowError):
            CompiledBank(right).trace(task.inputs, np.full((64, 2), 2**62, dtype=np.int64))

    def test_hard_and_soft_prospective_evidence_against_every_flip(self):
        names = {"mixer": "bank0.mixer", "receiving": "bank0.receiving", "head": "head"}
        for name in ("teacher", "triangle"):
            with self.subTest(task=name):
                task = tasks()[name]
                n = task.inputs.shape[1]
                origin = initialize(n, 2, 5, 201, zero=False)
                prospective = initialize(n, 2, 3, 315, zero=False)
                active = CompiledBank(origin).scores(task.inputs)
                active.setflags(write=False)
                trainer = Prospective(prospective, "statistical")
                before = packed_scores(origin.append(prospective).to_model(), task.inputs)[1]
                families, trace, head, _ = trainer.evidence(task.inputs, active, task.targets)
                np.testing.assert_array_equal(head.scores, before)
                initial_loss = losses(before, task.targets)
                original_state = trainer.optimizer_payload()
                for short, (bits, moments) in families.items():
                    signed = np.ldexp(moments.signed.astype(float), moments.exponent)
                    squared = np.ldexp(moments.squared.astype(float), 2 * moments.exponent)
                    for i in range(bits.size):
                        model = flip_model(prospective.to_model(), [(names[short], i)])
                        revised = packed_scores(origin.append(ShallowProgram.from_model(model)).to_model(), task.inputs)[1]
                        improvement = initial_loss - losses(revised, task.targets)
                        expected = improvement.sum() * (1 - 2 * int(bits.flat[i]))
                        self.assertAlmostEqual(signed.flat[i], expected, delta=4e-6)
                        self.assertAlmostEqual(squared.flat[i], np.square(improvement).sum(), delta=4e-6)
                self.assertEqual(trainer.optimizer_payload(), original_state)
                self.assertEqual(trainer.bank.program, prospective)
                self.assertFalse(active.flags.writeable)
                trainer.step(task.inputs, active, task.targets)
                np.testing.assert_array_equal(CompiledBank(origin).scores(task.inputs), active)
                self.assertEqual(trace.outputs.shape[1], prospective.width)

    def test_zero_initialization_activates_receiving_evidence(self):
        task = tasks()["triangle"]
        program = initialize(15, 2, 3, 42)
        np.testing.assert_array_equal(CompiledBank(program).scores(task.inputs), 0)
        self.assertEqual(program, initialize(15, 2, 3, 42))
        self.assertTrue(all(any(module.outputs) for module in program.modules))
        trend, _, _, _ = Prospective(program, "sign").evidence(
            task.inputs, np.zeros((64, 2), dtype=np.int64), task.targets)
        self.assertFalse(trend["mixer"][1].squared.any())
        self.assertTrue(trend["receiving"][1].squared.any())

    def test_collective_gain_and_tv_mixture_independently(self):
        rng = np.random.default_rng(445)
        before = rng.integers(0, 60, size=(36, 4), dtype=np.int64)
        after = rng.integers(0, 5, size=before.shape, dtype=np.int64)
        after[::4] = 0
        for targets in (rng.integers(4, size=36), rng.dirichlet(np.ones(4), size=36)):
            gain, sign = gain_decision(before, before + after, targets)
            difference = float((losses(before, targets) - losses(before + after, targets)).mean())
            self.assertAlmostEqual(gain, difference, delta=1e-14)
            self.assertEqual(sign, np.sign(difference))
        n, m, weight, variation, separation = mixture(before, after)
        for b, r, a, votes, lam, measured, gap in zip(before, after, n, m, weight, variation, separation, strict=True):
            p = (b + 1) / a
            direct = (b + r + 1) / (a + votes)
            if votes:
                np.testing.assert_allclose(direct, (1 - lam) * p + lam * (r / votes))
            self.assertAlmostEqual(measured, np.abs(p - direct).sum() / 2)
            self.assertAlmostEqual(measured, lam * gap)
            self.assertLessEqual(measured, 16 / (a + 16))

    def test_soft_targets_can_require_a_coordinated_addition(self):
        start = np.array([[0, 0]], dtype=np.int64)
        targets = np.array([[0.56, 0.44]])
        for single in ((0, 1), (1, 0), (1, 1), (0, 0)):
            self.assertLessEqual(gain_decision(start, start + single, targets)[1], 0)
        self.assertGreater(gain_decision(start, start + (2, 1), targets)[1], 0)
        # Balanced odds cancel exactly despite the two distinct score arrays.
        a = np.array([[0, 1], [1, 0]], dtype=np.int64)
        b = a[:, ::-1].copy()
        self.assertEqual(gain_decision(a, b, np.tile(targets, (2, 1))), (0, 0))

    def test_compression_matches_scores_for_all_patterns(self):
        def module(mixer, receiving, *votes):
            return Module(DenseReceiver((0, 1, 2), mixer, receiving), votes)

        # Different locations of a constant-one mixer give the same count.
        mix_left = 2 | 3 << 2
        mix_right = 2 | 3 << 4
        self.assertEqual(count_signature(module(mix_left, 0, 0, 0, 0).receiver),
                         count_signature(module(mix_right, 0, 0, 0, 0).receiver))
        program = ShallowProgram(3, 3, (
            module(mix_left, 4, 2, 0, 0), module(mix_right, 4, 0, 1, 0),
            module(mix_left, 4, 2, 0, 0),  # Class 0 needs two copies at its highest level.
            module(0, 0, 3, 0, 3), module(0, 0, 0, 3, 0),
            module(0, 0, 0, 0, 0), module(0, 8, 2, 0, 0),  # Receiving address is unreachable.
        ))
        result, stats = consolidate(program)
        self.assertEqual(stats, {"zero_removed": 2, "constant_savings": 1, "shared_savings": 1})
        self.assertEqual(result.width, 3)
        inputs = ((np.arange(8)[:, None] >> np.arange(3)) & 1).astype(np.uint8)
        original = packed_scores(program.to_model(), inputs)[1]
        np.testing.assert_array_equal(packed_scores(result.to_model(), inputs)[1], original)
        self.assertEqual(result.width, original.max())

    def test_best_snapshot_and_mid_attempt_resume_reproduce(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            case = Case("triangle", bank=4, policy="statistical")
            partial, checkpoint = run(case, 11, ROOT, directory / "split")
            self.assertIsNotNone(partial["pending"])
            self.assertIsNotNone(partial["prospective_optimizer"])
            resumed, _ = run(case, 40, ROOT, directory / "split", resume=checkpoint)
            whole, _ = run(case, 40, ROOT, directory / "whole")
            for key in ("active", "pending", "rng", "prospective_optimizer", "final"):
                self.assertEqual(resumed[key], whole[key])
            for left, right in zip(resumed["attempts"], whole["attempts"], strict=True):
                self.assertEqual({k: v for k, v in left.items() if k != "clock"},
                                 {k: v for k, v in right.items() if k != "clock"})
            previous = whole["initial"]["full"]["count_ce"]
            program = ShallowProgram(15, 2)
            for attempt in whole["attempts"]:
                gain = max(row["gain"] for row in attempt["trajectory"])
                self.assertAlmostEqual(attempt["best_development_gain"], gain, places=13)
                self.assertEqual(attempt["accepted"], gain > 0)
                if attempt["accepted"]:
                    chosen = attempt["trajectory"][attempt["best"]]["modules"]
                    end = len(program.modules) + attempt["width"]
                    program = ShallowProgram.from_payload(whole["active"] | {
                        "modules": whole["active"]["modules"][:end], "trainable": whole["active"]["trainable"][:end]})
                    self.assertEqual(program.to_payload()["modules"][-attempt["width"]:], chosen)
                    current = attempt["published"]["full"]["count_ce"]
                    self.assertLess(current, previous)
                    self.assertAlmostEqual(previous - current, attempt["incorporation_gain"], places=13)
                    previous = current

    def test_observation_partitions_never_share_codes(self):
        for name in ("teacher", "triangle"):
            for regime in ("stochastic", "incomplete"):
                task = tasks()[name]
                cohorts = partitions(task, regime)
                self.assertEqual(sorted(np.concatenate(list(cohorts.values()))), list(range(64)))
                codes = [{tuple(row) for row in task.inputs[ix]} for ix in cohorts.values()]
                self.assertEqual(sum(map(len, codes)), len(set.union(*codes)))


if __name__ == "__main__":
    unittest.main()
