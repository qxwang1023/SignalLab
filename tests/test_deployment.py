"""Regression tests for active-only top readout on matched probe schedules."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from bilateral_io import encode
from deployment_analysis import evaluate, aggregate
import deployment_study as deploy
from study_archive import digest, read
from verify_conventions import verify_trace
from joint_outcomes import joint_counts


class Readout(unittest.TestCase):
    def test_original_teammates_remain_stochastic(self):
        # Active rows favor a perfect code. Every row of each original has a
        # strict but tiny preference for the same code. Making the originals
        # deterministic as well would change both return scores to 100%.
        def policy(gap):
            identity=[[gap*float(i==j) for j in range(8)] for i in range(8)]
            return encode(identity,identity)
        old=policy(.01)
        x=dict(i=0,seeds={"A":1,"B":2},originals={"A":old,"B":old},noiseP=0.,
               directions={"AB":{"arms":{"a":{"final":{"logits":policy(2.),"hits":2500}}}}})
        values={r["readout"]:r for r in evaluate(x,"AB","a")}
        a,b=values["sampled"],values["both"]
        self.assertEqual(b["N"],1.)
        self.assertLess(a["N"],1.)
        for k in ("S","R"):
            self.assertGreater(b[k],.125)
            self.assertLess(b[k],.127)
        self.assertEqual(values["sender"]["R"],a["R"])
        self.assertEqual(values["receiver"]["S"],a["S"])
        for r in values.values():
            self.assertEqual(r["success"],.5)
        x["noiseP"]=.2
        noisy=list(evaluate(x,"AB","a"))[-1]
        self.assertAlmostEqual(noisy["N"],.8)

    def test_minimum_is_computed_within_each_direction(self):
        rows=[dict(i=0,direction=d,N=.9,S=s,R=1-s,W=.1,success=.7)
              for d,s in (("AB",.1),("BA",.9))]
        a,_=aggregate(rows)
        self.assertEqual(a["lowDirections"],2)
        self.assertEqual(a["anyLowPairs"],1)
        self.assertEqual(a["lowPairMeans"],1)
        self.assertAlmostEqual(a["W"],.1)
        self.assertAlmostEqual(min(a["S"],a["R"]),.5)
        with self.assertRaises(ValueError):
            aggregate(rows[:1])

    def test_counts_are_within_pairs_not_across_arms(self):
        def sample(i,d):
            a=dict(N=.81,S=.48,R=.64,W=.48,success=.6)
            b=dict(N=.8,S=.45,R=.65,W=.45,success=.7)
            if i==1:
                a["N"]=.795
            if i==2:
                a.update(N=.800000001,W=.45,S=.45)
            return [a,b]
        self.assertEqual(joint_counts(3,sample),dict(both=[0],roles=[],earned=[],limits=[0,1],trade=[1],loss=[]))
        with self.assertRaises(ValueError):
            joint_counts(3,lambda i,d: sample(i,d)[:1])


class Provenance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan=deploy.plan_for()
        cls.rows=deploy.load_rows(cls.plan,ROOT/"runs/071")

    def test_optimum_matches_every_code_on_small_examples(self):
        from itertools import permutations
        from random import Random
        from deployment_limits import frontier
        rng=Random(39)
        def vector(k):
            row=[rng.randint(1,100) for _ in range(k)]
            return [x/sum(row) for x in row]
        for n in (2,3,4,5,6,7,8):
            x=[vector(n) for _ in range(n)]
            y=[vector(n) for _ in range(n)]
            actual,assignment=frontier(x,y)
            def weaker(code):
                return min(sum(x[i][m] for i,m in enumerate(code)),sum(y[m][i] for i,m in enumerate(code)))/n
            self.assertEqual(sorted(assignment),list(range(n)))
            self.assertAlmostEqual(actual,weaker(assignment))
            self.assertAlmostEqual(actual,max(map(weaker,permutations(range(n)))))
        self.assertEqual(frontier([[0,1],[1,0]],[[1,0],[0,1]])[0],0.)
        with self.assertRaises(ValueError):
            frontier([[.7,.7],[.3,.7]],[[1,0],[0,1]])

    def test_conditional_bounds_respect_both_top_actions(self):
        from deployment_limits import direction
        for row in self.rows:
            for d in ("AB","BA"):
                limit=direction(row,d)
                self.assertEqual(sorted(limit["assignment"]),list(range(8)))
                for arm,info in limit["scores"].items():
                    values=list(evaluate(row,d,arm))[-1]
                    self.assertEqual(values["readout"],"both")
                    self.assertAlmostEqual(info["N"],values["N"])
                    self.assertAlmostEqual(info["W"],values["W"])
                    self.assertEqual(info["valid"],abs(values["N"]-(1-row["noiseP"]))<1e-12)
                    if info["valid"]:
                        self.assertAlmostEqual(limit["upper"],values["W"]+info["gap"])
                    else:
                        self.assertIsNone(info["gap"])

    def test_registered_size_schedules_and_readouts(self):
        self.assertEqual(len(self.rows),160)
        self.assertEqual({p:sum(r["noiseP"]==p for r in self.rows) for p in (0.,.2)},{0.:80,.2:80})
        self.assertEqual(len({seed for r in self.rows for seed in r["seeds"].values()}),320)
        self.assertEqual(self.plan["pretrain"],15000)
        self.assertEqual(self.plan["steps"],[0,5000])
        self.assertEqual(self.plan["readouts"],["sampled","sender","receiver","both"])

    def test_probe_trace_cannot_be_replaced_by_another_direction(self):
        row=self.rows[81]
        arm=row["directions"]["AB"]["arms"]["Split800"]
        play=dict(series=[arm["final"]],probe=dict(arm["probe"],trace=row["directions"]["BA"]["trace"]))
        with self.assertRaises((AssertionError,ValueError)):
            verify_trace(row,"AB",play,dict(length=800,rule="split"),.2)

    def test_partial_rows_with_swapped_methods_cannot_be_resumed(self):
        (ROOT/".tmp").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT/".tmp") as base:
            root=Path(base)
            row=deepcopy(self.rows[0])
            arms=row["directions"]["BA"]["arms"]
            arms["Keep65"],arms["Ease16"]=arms["Ease16"],arms["Keep65"]
            row["sha256"]=digest({k:v for k,v in row.items() if k!="sha256"})
            for f in ("config_used.json","run_manifest.json"):
                (root/f).write_bytes((ROOT/"runs/071"/f).read_bytes())
            (root/"results.json").write_text(json.dumps(dict(plan=digest(self.plan),records=[row])),encoding="utf8")
            with self.assertRaises(ValueError):
                deploy.load_rows(self.plan,root,partial=True)
            with patch.object(deploy,"simulate") as model,self.assertRaises(ValueError):
                deploy.run(self.plan,True)
            model.assert_not_called()

    def test_recomputed_digest_cannot_hide_wrong_training_stream(self):
        row=deepcopy(self.rows[80])
        row["directions"]["AB"]["arms"]["Ease16"]["final"]["rng"] ^= 1
        row["sha256"]=digest({k:v for k,v in row.items() if k!="sha256"})
        with self.assertRaises(ValueError):
            deploy.validate(self.plan,row,80)


if __name__=="__main__":
    unittest.main()
