"""Exact packed-state equivalence and adversarial checks of the 072 handoff."""
import copy
import itertools
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from bilateral_conventions import LocalPlayer
from bilateral_design import initial_state, stream
from bilateral_io import save
from compact_probes import CompactPlayer, play
from compact_analysis import analyze
import compact_study as study
from study_archive import read, digest
from verify_bilateral import unpack
from verify_conventions import Stream, fix, top
from verify_compact import check_play


class Equivalence(unittest.TestCase):
    def test_all_histories_of_length_nine_and_extremes(self):
        original=(3,2,5,0,1,6,4,7)
        for length, count in ((350,16),(800,17)):
            for start in range(8):
                histories=itertools.chain(itertools.product((0,1),repeat=9),((0,)*length,(1,)*length))
                for events in histories:
                    a=CompactPlayer(True,original,length)
                    b=LocalPlayer("sender",original)
                    for flag in events:
                        choice=b.action(start)
                        self.assertEqual(a.action(start),choice)
                        a.learn(start,flag)
                        b.learn(start,choice,flag)
                    self.assertEqual(a.action(start),b.action(start))
                    self.assertEqual(a.settle(),b.result("split"))
                    self.assertEqual(len(bytes.fromhex(a.packed())),count)
                    self.assertEqual(tuple(a.own(i) for i in range(8)),original)

    def test_balanced_cycles_need_only_local_maps(self):
        from balance_codes import balance,ideal
        from bilateral_conventions import agreed_map,invert
        left=tuple(range(8))
        right=(1,0,3,4,5,2,7,6)
        decoder=invert(right)
        def weaker(assignment):
            return min(sum(x==y for x,y in zip(assignment,target)) for target in (left,right))
        self.assertEqual(weaker(agreed_map(left,decoder,"split")),3)
        self.assertEqual(weaker(balance(left,decoder)),4)
        self.assertEqual(set(balance(left,decoder)),set(left))
        check=ideal()
        self.assertEqual(check["checked"],40320)
        self.assertGreater(check["improved"],0)
        self.assertEqual(set(check["cycles"]),{"2+4+2"})

    def test_bad_length(self):
        for length in (0,801):
            with self.assertRaises(ValueError):
                play({},'AB',(),(),0.,length)


class Confirmation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan=study.plan_for()
        cls.rows=study.load_rows(cls.plan,study.PATH)

    def test_fixed_decision_and_cells(self):
        self.assertEqual(self.plan["lengths"],{"Short":350,"Stop800":800})
        self.assertEqual(self.plan["packedBytes"],{"Full":131,"Short":16,"Stop800":17})
        self.assertEqual(self.plan["gates"],{"N":-.005,"W":-.005,"success":.01})
        screen=read(study.screen.SELECTION)
        self.assertEqual(self.plan["selection"],digest(screen))
        self.assertEqual(len(screen["results"]),15)
        self.assertEqual(max(r["length"] for r in screen["results"] if not r["eligible"]),300)
        self.assertEqual([r["noiseP"] for r in self.rows],[0.]*120+[.2]*120)
        self.assertEqual(len({n for r in self.rows for n in r["seeds"].values()}),480)
        result,table=analyze(self.plan,self.rows)
        self.assertEqual(len(table),1440)
        receipt=read(study.RECEIPT)
        self.assertEqual(digest(result),receipt["result"])
        self.assertEqual(digest(table),receipt["table"])

    def test_committed_prefix_checked_before_resume(self):
        (ROOT/".tmp").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT/".tmp") as temp:
            loc=Path(temp)
            save(loc/"config_used.json",self.plan)
            save(loc/"run_manifest.json",study.manifest(self.plan))
            row=copy.deepcopy(self.rows[0])
            row["directions"]["AB"]["Short"]["hits"]=0
            save(loc/"results.json",dict(plan=digest(self.plan),records=[row]))
            with patch.object(study,"RECEIPT",loc/"absent"),patch.object(study,"PATH",loc),patch.object(study,"simulate") as sim:
                with self.assertRaises(ValueError):
                    study.run(self.plan,resume=True)
                sim.assert_not_called()

    def test_bad_clocks_or_wrong_handoff_even_after_rehash(self):
        for field in ("hits1600","traceProbe","actions","state"):
            sample=copy.deepcopy(self.rows[119])
            case=sample["directions"]["BA"]["Stop800"]
            case[field]={"hits1600":-1,"traceProbe":"0"*64,"actions":[[0]*8]*2,"state":-2}[field]
            sample["sha256"]=digest({k:v for k,v in sample.items() if k!="sha256"})
            with self.assertRaises(ValueError):
                study.validate(self.plan,sample,119)

    def test_trace_and_counters_must_match_local_timeline(self):
        for i in (0,120,239):
            row=self.rows[i]
            for d in ("AB","BA"):
                a=fix(top(unpack(row["originals"][d[0]],8)[0]))
                b=fix(top(unpack(row["originals"][d[1]],8)[1]))
                env=Stream(initial_state(*stream(row["seeds"],d)))
                points=[(*env.episode(0,row["noiseP"]),env.state) for _ in range(5000)]
                case=row["directions"][d]["Short"]
                check_play(points,case,a,b,350)
                for field in ("packed","trace"):
                    changed=copy.deepcopy(case)
                    if field=="packed":
                        saved=changed[field][0]
                        changed[field][0]=("f" if saved[0]!="f" else "0")+saved[1:]
                    else:
                        changed[field]="0"*64
                    with self.assertRaises(ValueError):
                        check_play(points,changed,a,b,350)


if __name__=="__main__":
    unittest.main()
