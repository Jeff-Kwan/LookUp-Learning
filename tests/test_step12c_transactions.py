"""Exact references for program-level assessment, deletion and geometry."""

from dataclasses import replace
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    from experiments.io import read_gzip_report
    from experiments.step126_geometry import packed_scores
    from experiments.step12c_geometry import analytical_fit, decomposition, mass_sensitivity, optimum_output, overlap
    from experiments.step12c_learning import Case, run
    from lcl.constructive import CompiledBank, Module, ShallowProgram, initialize
    from lcl.constructive_scale import objective_gains
    from lcl.constructive_transactions import Assessment, addition_cost, deletion_scores, recognize_deletion
    from lcl.dense import DenseReceiver
    from lcl.semantic_consolidation import IncrementalConsolidator


@unittest.skipIf(np is None, "NumPy is optional")
class TransactionTests(unittest.TestCase):
    def test_assessment_uses_unique_subsequent_examples_and_rejects_stale_context(self):
        a = Assessment(19, {1,2,3})
        self.assertFalse(a.ready)
        self.assertEqual(a.observe(19,[2,4,4,5],[100,.5,100,-.5]),2)
        self.assertEqual((a.examples,a.signed,a.squared),(2,0.,.5))
        self.assertFalse(a.ready)
        a = Assessment.restore(a.payload())
        self.assertEqual(a.observe(19,[5,6,7],[100,.75,.75]),2)
        self.assertTrue(a.ready)
        self.assertAlmostEqual(a.support,1.5/(1.625**.5))
        with self.assertRaises(ValueError):
            a.observe(20,[8],[1.])
        self.assertEqual(a.examples,4)

    def test_ranked_deletions_match_independent_packed_execution_and_preview(self):
        p = initialize(5,3,7,11,zero=False)
        x = np.asarray(list(product((0,1),repeat=5)),dtype=np.uint8)
        y = np.arange(len(x))%3
        s = packed_scores(p.to_model(),x)[1]
        results = list(deletion_scores(p,x,s,y,chunk=3))
        gain = np.concatenate([r[0] for r in results])
        votes = np.concatenate([r[3] for r in results],axis=1)
        for i in range(p.width):
            keep=replace(p,modules=p.modules[:i]+p.modules[i+1:])
            after=packed_scores(keep.to_model(),x)[1]
            np.testing.assert_array_equal(after,s-votes[:,i])
            self.assertAlmostEqual(gain[i],objective_gains(s,after,y,"count").mean(),places=14)
        m = IncrementalConsolidator(p,"count")
        program = m.program()
        g = p.modules[0]
        cost = addition_cost(m,g)
        self.assertEqual(m.program(),program)
        m.add((g,))
        self.assertEqual(m.width-program.width,cost)

    def test_individually_beneficial_deletions_can_require_fallback(self):
        b=np.array([[0,0],[1,0],[0,2],[0,0],[1,0]])
        v=np.array([[[1,0],[1,1]],[[0,1],[0,1]],[[0,1],[0,0]],[[0,1],[0,0]],[[1,0],[0,1]]])
        y=np.array([0,1,0,0,0])
        s=b+v.sum(axis=1)
        self.assertTrue(all(objective_gains(s,s-v[:,i],y,"count").mean()>0 for i in range(2)))
        proposed,best,gain,sign=recognize_deletion(s,y,[1,0],[v])
        self.assertEqual((proposed,best,sign),((1,),(1,),-1))
        self.assertLess(gain,0)

    def test_rank_identity_and_invalid_additive_counterfactual(self):
        source=(0,1)
        original=Module(DenseReceiver(source,2|(2<<2),1<<2),(2,0))
        after=Module(DenseReceiver(source,0,1<<2),(1,0))
        p=ShallowProgram(2,2,(original,))
        q=replace(p,modules=(after,))
        x=np.array(list(product((0,1),repeat=2)),dtype=np.uint8)
        data=decomposition(CompiledBank(p),CompiledBank(q),x,np.zeros((4,2),dtype=np.int64),
                           np.array([0,1,0,1]))
        self.assertEqual(data["rank"],1)
        self.assertGreater(data["hidden_readout_interaction_l1"],0)
        self.assertEqual(len(data["subsets"]),7)
        self.assertEqual(data["subsets"]["mixer"]["invalid_rows"],1)
        self.assertIsNone(data["subsets"]["mixer"]["objective_interference"])
        for row in data["subsets"].values():
            if row["additive_gain"] is not None:
                self.assertAlmostEqual(row["actual_gain"],
                    row["p"]-row["objective_interference"]-row["computational_interference"])

    def test_overlap_and_mass_certificates(self):
        rng=np.random.default_rng(120302)
        b=rng.integers(0,18,(40,4))
        v=rng.integers(0,2,(40,4,4))
        v[::2,0]=0
        y=rng.integers(0,4,40)
        rows=overlap(b,v,y)
        for objective in ("raw","count"):
            self.assertGreaterEqual(rows[objective]["joint"]+1e-13,rows[objective]["bound"])
            self.assertGreaterEqual(rows[objective]["joint"]+1e-13,rows[objective]["overlap_bound"])
        terms=mass_sensitivity(b,v[:,0],y)["scales"]
        self.assertAlmostEqual(terms[2]["gain"],objective_gains(b,b+v[:,0],y,"count").mean())
        self.assertGreater(terms[0]["tv"],terms[-1]["tv"])

    def test_output_mass_optimum_matches_exhaustive_boolean_search(self):
        rng=np.random.default_rng(120303)
        b=rng.integers(0,7,(42,4))
        y=rng.integers(0,4,42)
        chosen=optimum_output(b,y,np.zeros(4,dtype=np.uint8))
        expected=max(objective_gains(b,b+np.array(v),y,"count").mean() for v in product((0,1),repeat=4))
        self.assertAlmostEqual(objective_gains(b,b+chosen,y,"count").mean(),expected)

    def test_receiver_fit_matches_exhaustive_packed_programs(self):
        rng = np.random.default_rng(120305)
        initial = initialize(3, 3, 1, 11, zero=False)
        x = np.asarray(list(product((0, 1), repeat=3)), dtype=np.uint8)
        active = rng.integers(0, 8, (len(x), 3))
        labels = rng.integers(0, 3, len(x))
        with patch("experiments.step12c_geometry.optimum_output", side_effect=lambda _, __, previous: previous):
            fitted = analytical_fit(CompiledBank(initial), x, active, labels).program
        module = fitted.modules[0]
        self.assertEqual(module.outputs, initial.modules[0].outputs)

        def gain(activation):
            trial = replace(module, receiver=replace(module.receiver, activation=activation))
            model = replace(fitted, modules=(trial,)).to_model()
            scores = packed_scores(model, x)[1]
            return objective_gains(active, active + scores, labels, "count").mean()

        self.assertAlmostEqual(gain(module.receiver.activation), max(gain(i) for i in range(16)))

    def test_checkpoint_resume_and_validation_independence(self):
        rng=np.random.default_rng(120304)
        class Fixture:
            def order(self,epoch):
                return np.random.default_rng(epoch).permutation(48)
        data=Fixture()
        data.train=rng.integers(0,2,(48,6)).astype(np.float32)
        data.targets=(data.train[:,:3].sum(axis=1)%3).astype(np.intp)
        data.validation=rng.integers(0,2,(15,6)).astype(np.float32)
        data.val_targets=rng.integers(0,3,15)
        data.rotating=np.arange(32).reshape(2,16)
        data.probe=np.arange(32,48)
        data.metadata={"fixture":True}
        reference=(ShallowProgram(6,3),None)
        for policy in ("window","ready"):
            with self.subTest(policy=policy), TemporaryDirectory() as tmp, \
                    patch("experiments.step12c_learning.start",return_value=reference), \
                    patch("experiments.step12c_learning.BATCH",16):
                root=Path(tmp)
                condition=Case("fixture",4,policy=policy)
                run(condition,data,2,root/"resumed")
                run(condition,data,5,root/"resumed")
                a=read_gzip_report(root/"resumed/fixture/latest.json.gz")
                old=data.val_targets.copy()
                data.val_targets=(old+1)%3
                run(condition,data,5,root/"whole")
                data.val_targets=old
                b=read_gzip_report(root/"whole/fixture/latest.json.gz")
                for key in ("active","pool","layout","pending","landmarks"):
                    self.assertEqual(a[key],b[key])
                actual, expected = dict(a["counts"]), dict(b["counts"])
                rank_replay = 64 if policy == "window" else 0
                self.assertEqual(actual.pop("ranking_examples") - expected.pop("ranking_examples"), rank_replay)
                self.assertEqual(actual, expected)
                self.assertEqual([r["training"] for r in a["history"]],[r["training"] for r in b["history"]])


if __name__=="__main__":
    unittest.main()
