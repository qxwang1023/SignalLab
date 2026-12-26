"""Small synthetic checks do not train on development or validation teams."""
import base64
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))

from bilateral_io import encode
from return_analysis import measure, rank
from return_controller import Player, Rule, controls, grid
from return_trials import banks, inputs, schedule, trial
from verify_returns import independent_events, independent_score, reconstruct


class HiddenReturns(unittest.TestCase):
    def test_counter(self):
        a=tuple(range(8))
        b=(0,2,1,3,5,4,6,7)
        p=Player((a,b),Rule((2,2),(3,3),True,False).snapshot(),"sender")
        self.assertEqual(p.act(1),2)
        p.observe(0,False)
        self.assertEqual(p.counter,0)
        p.observe(1,False)
        p.observe(1,True)
        self.assertEqual(p.counter,0)
        p.observe(1,False)
        p.observe(2,False)
        self.assertEqual(p.act(1),1)
        self.assertEqual(p.counter,0)
        self.assertFalse(hasattr(p,"seed"))
        self.assertFalse(hasattr(p,"context"))
        with self.assertRaises(AttributeError):
            p.identity=0
        self.assertEqual(len(grid()),20)
        for x in grid().values():
            self.assertLessEqual(max(x["bits"]),51)

    def test_reward_counts_in_old_vs_new(self):
        # 2 old segments and 2 new. Always win the sender's return, lose
        # the receiver's return, win all active-pair trials.
        sched=[[0,10],[1,10],[0,10],[1,10]]
        data=bytes([0x44]*5+[0xff]*5)*2
        got=measure(sched,base64.b64encode(data).decode())
        self.assertEqual((got["S"],got["R"],got["W"],got["N"]),(1,0,0,1))
        self.assertEqual((got["hits"],got["interactions"]),(40,60))
        self.assertEqual((got["first8Hits"],got["first8Cost"]),(24,32))
        self.assertEqual(got["bank"],1)
        self.assertEqual(got["falseRate"],0)
        with self.assertRaises(ValueError):
            measure(sched,base64.b64encode(data[:-1]).decode())
        with self.assertRaises(ValueError):
            measure(sched,base64.b64encode(bytes([0x44])*20).decode())

    def test_independent_channel_and_controller(self):
        def policy(shift):
            return [[4.5 if (i+shift)%8==j else -1. for j in range(8)] for i in range(8)]
        originals={"A":encode(policy(0),policy(0)),"B":encode(policy(3),policy(5))}
        seeds={"A":821,"B":937}
        for d in ("AB","BA"):
            for noise in (0,.2,.875):
                sched=schedule(seeds,d,[8,24])
                final={"logits":encode(policy(2),policy(6))}
                codes,frozen=banks(originals,d,final)
                events=list(inputs(seeds,d,noise,sched))
                row={"teams":seeds,"noiseP":noise,"originals":originals,
                     "directions":{d:{"final":final,"schedule":sched}}}
                s,r,ticks=independent_events(row,d,[8,24])
                for key,rule in {**controls(),**grid()}.items():
                    log=trial(rule,codes,frozen,events)
                    full,expected=reconstruct(rule,s,r,ticks)
                    self.assertEqual(log,expected,key)
                    self.assertEqual(measure(sched,log),independent_score(full))
                sched[0][1]+=1
                with self.assertRaisesRegex(ValueError,"timing"):
                    independent_events(row,d,[8,24])

    def test_predeclared_ties_and_fallback(self):
        plan={"candidates":list(grid()),"methods":grid()}
        base={k:{"total":.98,"floor":.96} for k in ["Known","Current",*grid()]}
        self.assertIsNone(rank(plan,base,base)["winner"])
        base["Current"]={"total":.57,"floor":.32}
        self.assertEqual(rank(plan,base,base)["winner"],"Miss2")
        noisy={**base,"Miss2":{"total":.99,"floor":.30}}
        self.assertEqual(rank(plan,base,noisy)["winner"],"Conflict2")


if __name__=="__main__":
    unittest.main()
