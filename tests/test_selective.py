"""Synthetic checks of confidence recall before applying it to any saved study."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from selective_analysis import choices, restore, screen
from verify_selective import expected


class SelectiveReadout(unittest.TestCase):
    def test_unconfident_only(self):
        policy=[[.25]*4,[.75,.12,.09,.04],[.1,.15,.65,.10],[.20,.15,.50,.15]]
        before=deepcopy(policy)
        actual,n,flips=restore(policy,[3,2,1,1],.65)
        self.assertEqual((n,flips),(2,2))
        self.assertEqual(actual[0],[0,0,0,1])
        self.assertEqual(actual[3],[0,1,0,0])
        self.assertEqual(actual[1:3],policy[1:3])
        shifted,count,_=restore(policy,[3,2,1,1],.65,rotate=True)
        self.assertEqual(shifted[0],[1,0,0,0])
        self.assertEqual(count,n)
        self.assertEqual(policy,before)
        with self.assertRaises(ValueError):
            restore(policy,[1,2],.65)

    def test_same_single_action_under_noise(self):
        sender=[[float(j==i%4) for j in range(4)] for i in range(8)]
        decoder=[[float(k==m) for k in range(8)] for m in range(4)]
        for p,value in [(0,.5),(.2,.4),(.75,.125)]:
            self.assertAlmostEqual(expected(sender,decoder,4,p),value)
            self.assertAlmostEqual(expected(sender,decoder,4,p,{4:3,5:1}),value)
        self.assertLess(expected(sender,decoder,4,0,{0:1}),.5)

    def test_screen_requires_new_and_old(self):
        options=choices()
        self.assertEqual(len(options),21)
        value={"N":.48,"W":.25,"lowDirections":0,"anyLowPairs":0,"restored":0}
        scores={k:dict(value) for k in ("UL10","N10","Keep65",*options)}
        self.assertIsNone(screen(scores)["winner"])
        scores["UL10@45"].update(W=.30)
        scores["UL10@55"].update(W=.31,N=.39)
        scores["UL10@65"].update(W=.32,lowDirections=1)
        self.assertEqual(screen(scores)["winner"],"UL10@45")


if __name__=="__main__":
    unittest.main()
