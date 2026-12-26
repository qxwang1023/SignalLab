"""Independent release checks performed in disposable copies only."""
from __future__ import annotations

import base64
from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))

from bilateral_io import load, plan_for
from bilateral_report_bridge import OUTPUTS, build_bundle, validate_release
from return_studies import plan_for as return_plan, read_run
from selective_studies import plan_for as selective_plan
from calibration_study import plan_for as calibration_plan, read_rows
from study_archive import digest, file_digest, read


@contextmanager
def mutation(path, adjust):
    original=path.read_bytes()
    try:
        document=json.loads(original)
        adjust(document)
        path.write_text(json.dumps(document,indent=2,ensure_ascii=False),encoding="utf-8")
        yield
    finally:
        path.write_bytes(original)


def refresh(row):
    row["sha256"]=digest({k:v for k,v in row.items() if k!="sha256"})


class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (ROOT/".tmp").mkdir(exist_ok=True)
        work=tempfile.TemporaryDirectory(dir=ROOT/".tmp",prefix="partner output-")
        cls.addClassCleanup(work.cleanup)
        cls.work=Path(work.name)
        for key in ("scripts","configs","runs","data","reports","src"):
            shutil.copytree(ROOT/key, cls.work/key,ignore=shutil.ignore_patterns("__pycache__"))
        for key in ("report.py","experiment.py"):
            shutil.copyfile(ROOT/key,cls.work/key)
        cls.destination=cls.work/"结果 空目录"
        cls.destination.mkdir()

    def test_01_control_and_chart(self):
        index,files=build_bundle(self.work,self.destination/"reports",self.destination/"data")
        self.assertEqual(len(index["studies"]),27)
        self.assertEqual(index["studies"]["071"]["n"],160)
        self.assertEqual(set(index["guide"]),{"049","059","067","070","071","072"})
        names={"049":("N10","Keep65"),"059":("Keep65","Ease16"),"067":("N10","Restore"),
               "070":("Cal1","Track"),"071":("Ease16/both","Split800/both"),"072":("Full","Short")}
        for key,row in index["guide"].items():
            self.assertEqual((row["reference"],row["candidate"]),names[key])
            self.assertEqual(row["n"]*(2 if key in ("070","071","072") else 1),index["studies"][key]["n"])
        check=index["primary"]["scores"]
        for metric in ("N","W","success"):
            self.assertEqual(index["guide"]["049"]["measures"][metric],[check["N10"][metric],check["Keep65"][metric]])
        self.assertEqual(index["studies"]["070"]["cells"],8)
        self.assertEqual(len(files),16)
        for path,txt in files:
            self.assertTrue(path.is_relative_to(self.destination))
            if path.suffix==".svg":
                chart=ET.fromstring(txt)
                self.assertEqual(len(chart.findall(".//{*}circle")),18)
        self.assertEqual(index["primary"]["scores"]["Keep65"]["lowDirections"],0)
        self.assertEqual(index["primary"]["paired"]["W"]["wins"],95)
        self.assertTrue(index["speed"]["passed"])

    def test_02_method_swap_even_with_recomputed_digest(self):
        folder=self.work/"runs/049"
        def swap(d):
            row=d["records"][0]
            by=row["directions"]["AB"]
            by["Keep65"],by["N10"]=by["N10"],by["Keep65"]
            refresh(row)
        with mutation(folder/"results.json",swap):
            with self.assertRaises(ValueError):
                load(folder,plan_for("049"),partial=True)
            with self.assertRaises(ValueError):
                validate_release(self.work)

    def test_03_hidden_trace_tampering(self):
        folder=self.work/"runs/063"
        def change(d):
            row=d["records"][0]
            traces=row["directions"]["BA"]["traces"]
            raw=bytearray(base64.b64decode(traces["Current"]))
            raw[0]^=12
            traces["Current"]=base64.b64encode(raw).decode()
            refresh(row)
        with mutation(folder/"results.json",change):
            with self.assertRaises(ValueError):
                read_run(folder,return_plan("063"),partial=True)
            with self.assertRaises(ValueError):
                validate_release(self.work)

    def test_04_missing_or_renamed_evidence(self):
        for rel in ("configs/v080/048.selection.json","configs/v080/052.receipt.json",
                    "runs/064/run_manifest.json","runs/070/results.json","runs/071/results.json","runs/072/results.json","data/deployment_data.js",
                    "reports/v080_compact.csv","configs/v080/compact.selected.json",
                    "reports/v080_deployment.csv","configs/v080/deployment.md","data/bilateral_data.js","reports/v080_returns.json"):
            path=self.work/rel
            content=path.read_bytes()
            try:
                path.unlink()
                with self.assertRaisesRegex(ValueError,rel):
                    validate_release(self.work)
            finally:
                path.write_bytes(content)
        with mutation(self.work/"configs/v080_release.json",lambda d:d["raw"].pop("runs/049/results.json")):
            with self.assertRaisesRegex(ValueError,"release"):
                validate_release(self.work)

    def report(self):
        return subprocess.run([sys.executable,"-S","report.py","--out-dir",str(self.destination/"reports"),
                               "--data-dir",str(self.destination/"data")],
                              cwd=self.work,capture_output=True,text=True,timeout=120)

    def test_05_real_report_in_empty_destination_rejects_one_changed_digit(self):
        with tempfile.TemporaryDirectory(dir=self.destination) as stage:
            original=self.destination
            self.destination=Path(stage)
            try:
                run=self.report()
                self.assertEqual(run.returncode,0,run.stderr[-1000:])
                for name in OUTPUTS:
                    self.assertEqual(file_digest(self.work/name),file_digest(self.destination/name))
                def contents():
                    return {p.relative_to(self.destination):file_digest(p) for p in self.destination.rglob("*") if p.is_file()}
                before=contents()
                self.assertEqual(len(before),46)
                path=self.work/"reports/v080_directions.csv"
                saved=path.read_bytes()
                try:
                    raw=bytearray(saved)
                    start=raw.index(b"0.",raw.index(b"\n"))+3
                    self.assertIn(raw[start],range(48,58))
                    raw[start]=48+(raw[start]-47)%10
                    path.write_bytes(raw)
                    run=self.report()
                    self.assertNotEqual(run.returncode,0)
                    self.assertIn("v080_directions.csv",run.stderr)
                    self.assertEqual(contents(),before)
                finally:
                    path.write_bytes(saved)
            finally:
                self.destination=original

    def test_06_false_gate_with_plausible_values(self):
        def wrong(doc):
            doc["blocks"]["049"]["result"]["comparisons"]["5000"]["Keep65-N10"]["both"]=False
        with mutation(self.work/"reports/v080_bilateral.json",wrong):
            with self.assertRaisesRegex(ValueError,"v080_bilateral"):
                build_bundle(self.work,self.destination,self.destination)

    def test_07_selective_swap_with_recomputed_hash(self):
        folder=self.work/"runs/067"
        def fake(data):
            row=data["records"][0]
            arm=row["directions"]["BA"]
            arm["N10"],arm["Keep65"]=arm["Keep65"],arm["N10"]
            refresh(row)
        with mutation(folder/"results.json",fake):
            with self.assertRaises(ValueError):
                load(folder,selective_plan("067"),partial=True)
            with self.assertRaises(ValueError):
                validate_release(self.work)

    def test_08_calibration_counterfactual_cannot_replace_another_branch(self):
        folder=self.work/"runs/070"
        def fake(data):
            row=data["records"][0]
            branches=row["directions"]["AB"]["branches"]
            branches["long-0-0"]["traces"]["Track"]=branches["long-0-20"]["traces"]["Track"]
            refresh(row)
        with mutation(folder/"results.json",fake):
            with self.assertRaises(ValueError):
                read_rows(calibration_plan(),folder,partial=True)
            with self.assertRaises(ValueError):
                validate_release(self.work)

    def test_09_rounded_plausible_alternative_still_rejected(self):
        def invert(data):
            claim=data["calibration"]["result"]["decisions"]["Track"]
            claim["passed"]=not claim["passed"]
        with mutation(self.work/"reports/v080_returns.json",invert):
            with self.assertRaisesRegex(ValueError,"v080_returns.json"):
                build_bundle(self.work,self.destination,self.destination)

    def test_10_no_borrowing_another_training_end_state(self):
        def shift(data):
            row=data["records"][0]
            groups=row["directions"]
            groups["BA"]["previous"]=groups["AB"]["previous"]
            refresh(row)
        folder=self.work/"runs/070"
        with mutation(folder/"results.json",shift):
            with self.assertRaises(ValueError):
                read_rows(calibration_plan(),folder,partial=True)
            with self.assertRaises(ValueError):
                validate_release(self.work)


if __name__=="__main__":
    unittest.main()
