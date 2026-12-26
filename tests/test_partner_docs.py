"""Cross-check key bilingual tables, units, direct evidence links and sample totals."""

import json
from pathlib import Path
import re
import unittest
import sys
import tempfile
from unittest.mock import patch
from urllib.parse import urlsplit

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import save_version
from joint_outcomes import example_counts


def companion(file):
    return json.loads((ROOT/"reports"/file).read_bytes())


def percentage(value):
    return f"{100*value:.2f}%"


def grids(text):
    tables=[]
    current=None
    for line in text.splitlines():
        if line.startswith("|"):
            cells=[x.strip() for x in line.strip("|").split("|")]
            if current is None:
                current=[cells]
                tables.append(current)
            elif not cells[0].startswith("---"):
                if len(cells)!=len(current[0]):
                    raise ValueError("Misaligned documentation table")
                current.append(cells)
        else:
            current=None
    return tables


def interval(v):
    return f"{100*v['mean']:+.3f} [{100*v['lo']:.3f}, {100*v['hi']:.3f}]".replace("-","−")


class Findings(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.core=companion("v080_bilateral.json")["blocks"]
        cls.returns=companion("v080_returns.json")
        cls.deployment=companion("v080_selective.json")["blocks"]
        cls.action=companion("v080_deployment.json")["blocks"]["071"]
        cls.compact=companion("v080_deployment.json")["blocks"]["072"]
        cls.docs=[ROOT/"reports"/f"v080_findings{language}.md" for language in ("",".en")]

    def test_counts_never_count_the_screen_twice(self):
        items={**self.core,**self.returns["blocks"],
               **{k:v for k,v in self.deployment.items() if k!="060"},
               "070":self.returns["calibration"],"071":self.action,"072":self.compact}
        self.assertEqual(set(items),{f"{n:03d}" for n in range(46,73)})
        self.assertEqual(sum(a["result"]["n"] for a in items.values()),1744)
        self.assertEqual(self.core["053"]["result"]["n"],40)
        self.assertEqual(self.action["verification"]["scoreRows"],6400)
        self.assertEqual(self.action["verification"]["uniqueProbeInteractions"],512000)
        self.assertEqual(sum(v["result"]["n"]*(3 if k=="053" else 2) for k,v in items.items()),3528)
        self.assertEqual(len(self.returns["calibration"]["result"]["cases"]),8)
        self.assertEqual(sum(items[f"{i:03d}"]["verification"]["checkedTicks"]
                             for i in (62,63,64,65,66,70)),9964449)

    def test_bilingual_tables(self):
        for path in self.docs:
            with self.subTest(file=path.name):
                tables=grids(path.read_text(encoding="utf8"))
                self.assertEqual([len(t)-1 for t in tables],[5,5,5,6,5,4,4,9,10,6])
                for row in tables[1][1:]:
                    s=self.core["049"]["result"]["steps"]["5000"][row[0]]
                    expected=[percentage(s[m]) for m in ("N","S","R","M","W","success")]
                    self.assertEqual(row[1:],expected+[f"{s['lowDirections']}/240"])
                for a,row in zip(("Plain","Keep65","OnlyNew","Recall","N10","P10"),tables[3][1:]):
                    s=self.core["054"]["result"]["steps"]["3"][a]
                    self.assertIn(a,row[0])
                    metrics=("oldBefore","oldReady","old1000","endN","cycleSuccess","cumulative")
                    self.assertEqual(row[1:],[percentage(s[m]) for m in metrics])
                for a,row in zip(("N10","Keep65","UL10","Restore","Rotate"),tables[4][1:]):
                    s=self.deployment["067"]["result"]["scores"][a]
                    self.assertIn("UL10@90" if a=="Restore" else a,row[0])
                    expected=[percentage(s[m]) for m in ("N","S","R","W","success")]
                    self.assertEqual(row[1:],expected+[f"{s['lowDirections']}/240"])
                for row in tables[5][1:]:
                    s=self.returns["blocks"][row[0][:3]]["result"]
                    self.assertIn(str(s["n"]),row[0])
                    self.assertIn("–".join(map(str,s["lengths"])),row[1])
                    q=s["scores"][s["candidate"]]
                    rates=[q[k] for k in ("total","first","first8","later","N","W")]
                    rates.extend(s["scores"][a]["total"] for a in ("Toggle","Known"))
                    self.assertEqual(row[2:],[percentage(v) for v in rates])
                for row in tables[6][1:]:
                    training,test=re.findall(r"(\d+)%",row[0])
                    c=self.returns["calibration"]["result"]["cases"][f"long-{training}-{test}"]
                    scores=c["scores"]
                    expected=[percentage(scores[m]["total"]) for m in ("Cal1","Track")]
                    expected.append(interval(c["comparisons"]["Track-Cal1"]["total"]))
                    expected.extend(percentage(scores["Track"][m]) for m in ("N","W"))
                    self.assertEqual(row[1:],expected)

                for row,item in zip(tables[7][1:],example_counts()):
                    block,ep,a,b,n,counts=item
                    self.assertEqual(row[0],block+" · "+("UL10@90" if a=="Restore" else a)+" − "+b)
                    self.assertEqual(row[1:],[str(n)]+[str(counts[k]) for k in ("both","roles","earned","trade","loss","limits")])
                for idx,row in enumerate(tables[8][1:]):
                    cohort="noisy" if idx>=5 else "clean"
                    arm=["Split800","Ease16","Keep65","N10","Whole"][idx%5]
                    self.assertEqual(row[:2],["20%" if idx>=5 else "0%",arm])
                    scores=self.action["result"]["cohorts"][cohort]["scores"]
                    first=scores[arm+"/sampled"]
                    top=scores[arm+"/both"]
                    expected=[percentage(x) for x in (first["N"],top["N"],first["W"],top["W"],top["success"])]
                    self.assertEqual(row[2:],expected+[str(top["lowDirections"])+"/160"])

                for idx,row in enumerate(tables[9][1:]):
                    cohort="noisy" if idx>=3 else "clean"
                    arm=("Full","Stop800","Short")[idx%3]
                    r=self.compact["result"]
                    c=r["cohorts"][cohort]["scores"][arm]
                    want=["20%" if idx>=3 else "0%",arm,("5,000","1,600","700")[idx%3],str(r["packedBytes"][arm])]
                    want.extend(percentage(c[m]) for m in ("first1600","success","N","W"))
                    want.extend(str(c[m])+"/240" for m in ("miss","lowDirections"))
                    self.assertEqual(row,want)

    def test_source_inventory_in_a_nested_clean_workspace(self):
        (ROOT/".tmp").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT/".tmp") as tmp:
            loc=Path(tmp)
            for name in ("src/ui/sub.js","src/.handoff/internal.js","src/.tmp/internal.js",
                         "scripts/qa.py","scripts/__pycache__/q.pyc","tests/state.py","tests/NIGHT.md"):
                path=loc/name
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_text("content",encoding="utf8")
            with patch.object(save_version,"ROOT",loc):
                result={p.relative_to(loc).as_posix() for p in save_version.collect_files()}
            self.assertEqual(result,{"src/ui/sub.js","scripts/qa.py","tests/state.py"})

    def test_local_relative_evidence_links(self):
        for path in self.docs:
            links=re.findall(r"\]\(([^)]+)\)",path.read_text(encoding="utf8"))
            self.assertGreaterEqual(len(links),15)
            for url in links:
                link=urlsplit(url)
                self.assertFalse(link.scheme or link.netloc)
                source=(path.parent/link.path).resolve()
                self.assertTrue(source.is_relative_to(ROOT) and source.is_file(),url)
                if link.fragment:
                    self.assertIn(f'id="{link.fragment}"',source.read_text(encoding="utf8"))


if __name__=="__main__":
    unittest.main()
