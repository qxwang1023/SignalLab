"""Artificial trajectories for switch calibration and drift tracking."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from bilateral_io import encode
from calibration_analysis import decisions
from calibration_trials import Tracker, tracked_sequence, window_fast
from return_trials import banks, inputs, schedule
from verify_calibration import interpretation
from verify_returns import independent_events


class CalibrationTests(unittest.TestCase):
    def test_training_cutoff(self):
        self.assertTrue(window_fast({"hits":1800},{"hits":2700}))
        self.assertFalse(window_fast({"hits":1800},{"hits":2699}))
        with self.assertRaises(ValueError):
            window_fast({"hits":1000},{"hits":2001})

    def test_no_early_switch_and_reset(self):
        x=Tracker(((1,4),(0,4)),False)
        x.feedback(0,False)
        x.feedback(0,False)
        self.assertEqual(x.bank,1)
        for _ in range(31):
            x.feedback(1,True)
        self.assertFalse(x.fast)
        x.feedback(1,True)
        self.assertTrue(x.fast)
        self.assertEqual(x.streak,0)
        for j in range(32):
            x.feedback(1,j>=4)
        self.assertFalse(x.fast)
        self.assertEqual(x.bank,1)
        for j in range(3):
            x.feedback(0,False)
            self.assertEqual(x.bank,int(j<2))

    def test_second_interpreter(self):
        def matrix(offset):
            return [[5.0 if (i+offset)%8==j and i<4 else float(i==j)
                     for j in range(8)] for i in range(8)]
        old=encode(matrix(0),matrix(0))
        new={"logits":encode(matrix(2),matrix(-2))}
        teams={"A":12,"B":599}
        original={"A":old,"B":old}
        for d in ("AB","BA"):
            segments=schedule(teams,d,[64,192])
            codes,frozen=banks(original,d,new)
            for noise in (0.0,0.2):
                tape=list(inputs(teams,d,noise,segments))
                raw=dict(teams=teams,noiseP=noise,originals=original,
                         directions={d:dict(final=new,schedule=segments)})
                left,right,spec=independent_events(raw,d,[64,192])
                for fast in (True,False):
                    expected=interpretation(left,right,spec,fast)[1]
                    self.assertEqual(tracked_sequence(codes,frozen,tape,fast),expected)

    def test_separate_gates_and_strict_comparisons(self):
        cases={f"long-{a}-{b}":{"comparisons":{
            ref:{k:{"lo":.25} for k in ("total","N","W","first8")}
            for ref in ("Cal1-Conflict3","Cal1-Toggle","Track-Cal1")}}
            for a in (0,20) for b in (0,20)}
        output=decisions(cases)
        self.assertTrue(output["Cal1"]["passed"] and output["Track"]["passed"])
        self.assertEqual(len(output["Cal1"]["tests"]),9)
        cases["long-20-0"]["comparisons"]["Track-Cal1"]["total"]["lo"]=.005
        output=decisions(cases)
        self.assertFalse(output["Track"]["passed"])
        self.assertTrue(output["Cal1"]["passed"])


if __name__=="__main__":
    unittest.main()
