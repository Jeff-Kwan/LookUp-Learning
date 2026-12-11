"""Independent packed and scalar checks for MNIST-scale constructive operators."""

from dataclasses import replace
from decimal import Decimal, localcontext
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    from experiments.step126_geometry import flip_model, packed_scores
    from experiments.step12b_learning import Case, Discovery, gauge, run
    from lcl.constructive import CompiledBank, Module, ShallowProgram, initialize
    from lcl.constructive_scale import (
        decide, develop, frozen_credit, grouped_evidence, metrics, packed_cache_scores, raw_gain_rows,
    )
    from lcl.dense import DenseReceiver
    from lcl.semantic_consolidation import IncrementalConsolidator


@unittest.skipIf(np is None, "NumPy is optional")
class ConstructiveScaleTests(unittest.TestCase):
    @staticmethod
    def _loss(scores, labels, objective):
        if objective == "count":
            return -np.log((scores[np.arange(len(labels)), labels] + 1) / (scores.sum(axis=1) + scores.shape[1]))
        relatives = scores - scores[np.arange(len(labels)), labels, None]
        return np.logaddexp.reduce(relatives, axis=1)

    def test_all_prospective_family_evidence_against_packed_execution(self):
        rng = np.random.default_rng(42)
        x = rng.integers(2, size=(16, 3), dtype=np.uint8)
        y = rng.integers(3, size=len(x))
        active = initialize(3, 3, 4, 93, zero=False)
        prospect = initialize(3, 3, 2, 94, zero=False)
        baseline = packed_scores(active.to_model(), x)[1]
        for objective in ("count", "raw"):
            for independent in (False, True):
                with self.subTest(objective=objective, independent=independent):
                    bank = CompiledBank(prospect)
                    trace, _, wish, plus, minus = frozen_credit(bank, x, baseline, y, independent, objective)
                    evidence = grouped_evidence(bank, trace, wish, plus, minus)
                    forced = {name: (bits.shape, np.zeros(bits.shape)) for name, bits in
                              (("mixer", bank.mixer), ("receiving", bank.receiving), ("head", bank.head))}
                    working = [active.append(replace(prospect, modules=(m,))) for m in prospect.modules]
                    if not independent:
                        working = [active.append(prospect)] * 2
                    losses = [self._loss(packed_scores(w.to_model(), x)[1], y, objective) for w in working]
                    for name, (shape, expected) in forced.items():
                        family = f"bank0.{name}" if name != "head" else name
                        for key in np.ndindex(shape):
                            unit = key[0] % 2 if name == "head" else key[0]
                            changed = ShallowProgram.from_model(flip_model(
                                prospect.to_model(), [(family, int(np.ravel_multi_index(key, shape)))]))
                            if independent:
                                changed = replace(changed, modules=(changed.modules[unit],))
                            revised = packed_scores(active.append(changed).to_model(), x)[1]
                            expected[key] = (losses[unit] - self._loss(revised, y, objective)).sum()
                        np.testing.assert_allclose(evidence[name][0], expected, atol=1e-13, rtol=0)
                    changed = develop(bank, x, baseline, y, independent=independent, objective=objective)[0]
                    for name, (_, expected) in forced.items():
                        mask = np.asarray(getattr(changed, name) ^ getattr(bank, name), dtype=bool)
                        resolved = np.abs(expected) > 1e-13
                        np.testing.assert_array_equal(mask[resolved], expected[resolved] > 0)

    def test_independent_vectorization_matches_separate_updates(self):
        rng = np.random.default_rng(829)
        x = rng.integers(2, size=(80, 7), dtype=np.uint8)
        y = rng.integers(4, size=len(x))
        active = rng.integers(0, 8, size=(len(x), 4))
        original = initialize(7, 4, 4, 182, zero=False)
        for objective in ("count", "raw"):
            frozen = baseline = active.copy()
            frozen.setflags(write=False)
            joint = develop(CompiledBank(original), x, frozen, y, independent=True, objective=objective)[0]
            singles = tuple(develop(CompiledBank(replace(original, modules=(m,))), x, frozen, y, independent=False,
                                    objective=objective)[0].program.modules[0] for m in original.modules)
            self.assertEqual(joint.program.modules, singles)
            np.testing.assert_array_equal(active, baseline)

    def test_raw_gain_resolves_tiny_relative_votes_and_large_logit_shifts(self):
        old = np.array([[1000, 7, 7, 1], [0, 1500, 1, 0], [0, 0, 0, 0]])
        new = np.array([[1000, 7, 7, 2], [0, 100, 1, 0], [1200, 0, 0, 0]])
        y = np.zeros(len(old), dtype=np.intp)
        actual = raw_gain_rows(old, new, y)
        with localcontext() as ctx:
            ctx.prec = 510
            expected = []
            for a,b in zip(old, new, strict=True):
                left, right = (sum(Decimal(int(v-row[0])).exp() for v in row) for row in (a,b))
                expected.append(np.longdouble(str((left/right).ln())))
        np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=0)
        gain, sign = decide(old[:1], new[:1], y[:1], "raw")
        self.assertEqual(sign, -1)
        self.assertNotEqual(gain, 0)
        np.testing.assert_array_equal(raw_gain_rows(old, old+129, y), 0)
        self.assertEqual(decide(np.r_[old[:1],new[:1]], np.r_[new[:1],old[:1]], y[:2], "raw"), (0., 0))

    def test_softmax_consolidation_preserves_margins_and_future_gain(self):
        x = ((np.arange(16)[:, None] >> np.arange(4)) & 1).astype(np.uint8)
        y = np.arange(len(x)) % 3
        base, candidate = (initialize(4, 3, k, 42+k, zero=False) for k in (3, 2))
        sources = (0, 1, 2, 3)
        mix1, mix2 = 2 | 2 << 2 | 3 << 4, 2 | 2 << 2 | 3 << 6
        module = Module(DenseReceiver(sources, mix1, 1 << 2), (2, 0, 1))
        # Same count function, complemented hidden output and then complemented votes.
        opposite = Module(DenseReceiver(sources, mix2, (1 << 1) | (1 << 3)),
                          tuple(((w & 1) << 1 | (w >> 1)) ^ 3 for w in module.outputs))
        common = Module(DenseReceiver(sources, mix1, 1 << 3), (1, 1, 3))
        initial = replace(base, modules=(*base.modules, module))
        retract = replace(base, modules=(*base.modules, module, opposite, *candidate.modules))
        expected = packed_scores(base.append(candidate).to_model(), x)[1]
        speculative = packed_scores(retract.to_model(), x)[1]
        np.testing.assert_array_equal(gauge(speculative, "raw"), gauge(expected, "raw"))
        original = replace(initial, modules=(*initial.modules, opposite, common))
        raw = IncrementalConsolidator(initial, "raw")
        changes = raw.add((opposite, common))
        self.assertEqual(changes["opposing_pairs"], 1)
        self.assertEqual(changes["class_common_addresses"], 1)
        consolidated = raw.program()
        raw_scores = packed_scores(original.to_model(), x)[1]
        compact_scores = packed_scores(consolidated.to_model(), x)[1]
        np.testing.assert_array_equal(gauge(raw_scores, "raw"), gauge(compact_scores, "raw"))
        votes = packed_scores(candidate.to_model(), x)[1]
        np.testing.assert_array_equal(raw_gain_rows(raw_scores, raw_scores+votes, y),
                                      raw_gain_rows(compact_scores, compact_scores+votes, y))
        count = IncrementalConsolidator(original, "count").program()
        np.testing.assert_array_equal(packed_scores(count.to_model(), x)[1], raw_scores)
        restored = IncrementalConsolidator(consolidated, "raw", layout=raw.layout())
        self.assertEqual(restored.program(), consolidated)
        np.testing.assert_array_equal((packed_cache_scores(CompiledBank(consolidated), x.astype(np.float32))),
                                      compact_scores)

    def test_shared_count_level_sets_and_constant_packing(self):
        source = (0, 1, 2)
        mixer = 2 | 2 << 2 | 2 << 4
        def module(table, words):
            return Module(DenseReceiver(source, mixer, table), words)
        p = ShallowProgram(3, 3, (module(2, (2,0,0)), module(2, (0,2,0)), module(4, (0,0,2)),
                                  module(0, (3,0,0)), module(0, (0,3,3))))
        x = ((np.arange(8)[:,None] >> np.arange(3))&1).astype(np.uint8)
        origin = packed_scores(p.to_model(), x)[1]
        manager = IncrementalConsolidator(p, "raw")
        self.assertEqual(manager.history["shared_count_savings"], 1)
        self.assertEqual(manager.history["constant_common_votes"], 1)
        final = manager.program()
        np.testing.assert_array_equal(gauge(packed_scores(final.to_model(), x)[1], "raw"), gauge(origin, "raw"))
        basic = IncrementalConsolidator(p, "raw", semantic=False)
        self.assertNotIn("shared_count_savings", basic.history)
        np.testing.assert_array_equal(packed_scores(basic.program().to_model(), x)[1], origin)

    def test_empty_dynamic_and_current_gain_after_publication(self):
        data = Fixture()
        data.targets.fill(0)
        active = ShallowProgram(784,10)
        case = Case("fixture", 4, True)
        state = Discovery(case, active)
        indices = np.arange(16)
        x = data.train
        zeros = packed_cache_scores(CompiledBank(active), x)
        self.assertEqual(metrics(zeros, data.targets, "count")["accuracy"], 1)
        module = Module(DenseReceiver(tuple(range(784)), 0, 0), (3,) + (0,)*9)
        def fixed(inputs, classes, width, seed, *, zero):
            return replace(active, modules=(module,)*width)
        def frozen(bank, x, active, y, *, independent, objective):
            from lcl.constructive_scale import contributions
            return bank, contributions(bank, x, independent), {"changed_entries": [0]*3, "nonzero_hiddens": 0,
                                                                "numeric_rechecks": 0}
        with patch("experiments.step12b_learning.initialize", fixed), patch("experiments.step12b_learning.develop", frozen):
            accepted, first, _, _ = state.step(data, zeros, indices, indices)
            self.assertEqual(accepted, (module,))
            self.assertEqual(state.identifiers, [1, 2, 3])
            scores = zeros + packed_cache_scores(CompiledBank(replace(active, modules=accepted)), x)
            _, second, _, _ = state.step(data, scores, indices, indices)
            self.assertEqual(second["ids"], [1, 2, 3, 4])
            self.assertLess(second["acceptance_gain"], first["acceptance_gain"])
        with patch("experiments.step12b_learning.develop", frozen):
            stalled = Discovery(case, active)
            for _ in range(8):
                _, result, _, _ = stalled.step(data, zeros, indices, indices)
            self.assertEqual(result["rejected_at_limit"], [0, 1, 2, 3])
            self.assertEqual(stalled.identifiers, [])

    def test_checkpoint_and_validation_isolation(self):
        case = Case("fixture", 4, True, "window", rotating=True)
        data = Fixture()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage = run(case, data, 10, root/"resume", end_after=4)
            self.assertTrue(stage["prospective"]["best"])
            resumed = run(case, data, 10, root/"resume")
            shifted_validation = Fixture()
            shifted_validation.val_targets[:] = (shifted_validation.val_targets+1)%10
            uninterrupted = run(case, shifted_validation, 10, root/"whole")
            for key in ("active", "prospective", "layout", "rng", "counts"):
                self.assertEqual(resumed[key], uninterrupted[key])
            self.assertEqual([x["training"] for x in resumed["history"]],
                             [x["training"] for x in uninterrupted["history"]])


class Fixture:
    def __init__(self):
        rng = np.random.default_rng(8)
        self.train = rng.integers(0, 2, size=(48, 784)).astype(np.float32)
        self.validation = rng.integers(0, 2, size=(8, 784)).astype(np.float32)
        self.targets = rng.integers(0, 10, size=48)
        self.val_targets = rng.integers(0, 10, size=8)
        self.original = np.arange(48)
        self.comparison = self.original[:16]
        self.rotating = self.original.reshape(3,16)
        self.probe = self.original[16:32]
        self.metadata = {"fixture": True}

    def order(self, epoch):
        return np.random.default_rng(epoch).permutation(self.original)


if __name__ == "__main__":
    unittest.main()
