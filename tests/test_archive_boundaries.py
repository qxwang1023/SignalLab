"""Adversarial checks for inherited studies. Mutations never touch the canonical inputs."""
import contextlib
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import v070_report_bridge as bridge
import verify_v070_clean_retrain_spotcheck as comparator
from study_archive import file_digest, read, read_resume


@contextlib.contextmanager
def mutate(path, edit):
    before = path.read_bytes()
    doc = json.loads(before)
    edit(doc)
    try:
        path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
        yield
    finally:
        path.write_bytes(before)


def first(doc):
    return next(iter(doc["records"].values()))


def candidate(doc):
    return first(doc)["directions"]["AB"]["arms"]["P50_NORM_1000_LR10"]


class ArchiveBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (ROOT / ".tmp").mkdir(exist_ok=True)
        work = tempfile.TemporaryDirectory(prefix="boundary-", dir=ROOT / ".tmp")
        cls.addClassCleanup(work.cleanup)
        cls.root = Path(work.name)
        shutil.copytree(ROOT / "configs", cls.root / "configs")
        for i in range(24, 46):
            name = f"runs/{i:03d}"
            shutil.copytree(ROOT / name, cls.root / name)
        cls.reports = cls.root / "reports"
        cls.reports.mkdir()
        for path in (ROOT / "reports").glob("*.json"):
            if path.name.startswith(("q49", "q5", "y")):
                shutil.copyfile(path, cls.reports / path.name)

    def build(self):
        return bridge.build_v070_bundle(self.root, self.reports)

    def run_cli(self, script, *args):
        return subprocess.run([sys.executable, "-S", str(ROOT / "scripts" / script), *map(str, args)],
                              cwd=ROOT, capture_output=True, text=True, timeout=60)

    def test_01_genuine_control(self):
        payload, charts = self.build()
        self.assertEqual(len(charts), 5)
        self.assertEqual(payload["q50_block1"]["verdict"], "UNCONFIRMED_GATE_FAILED")
        gates = payload["exploratory"]["y13b_norm1000Lr10Confirm"]["gates"]
        self.assertFalse(gates["vs_P50_LR10_W_superiority_gt_2pp"])
        ok = self.run_cli("verify_y13b_confirm_independent.py", "--run-dir", self.root / "runs/043")
        self.assertEqual(ok.returncode, 0, ok.stderr)

    def test_02_summary_gate_cannot_be_inverted(self):
        path = self.reports / "y13b_norm1000_lr10_confirm.json"
        with mutate(path, lambda d: d["gates"].update(vs_P50_LR10_W_superiority_gt_2pp=True)):
            with self.assertRaises(ValueError):
                self.build()

    def test_03_in_range_early_point_cannot_change_drilldown(self):
        def edit(doc):
            arm = first(doc)["directions"]["BA"]["arms"]["P50"]
            next(x for x in arm["checkpoints"] if x["episodes"] == 200)["analytical"] = 0.55
        with mutate(self.root / "runs/024/results.json", edit):
            with self.assertRaises(ValueError):
                self.build()

    def test_04_missing_replication_must_not_degrade(self):
        path = self.reports / "q51_block3_confirm.json"
        other = path.with_suffix(".held")
        path.rename(other)
        try:
            with self.assertRaises((ValueError, FileNotFoundError)):
                self.build()
        finally:
            other.rename(path)

    def test_05_seed_identity_full_metrics_and_arm_labels(self):
        folder = self.root / "runs/043"

        def swap(doc):
            for row in doc["records"].values():
                for direction in row["directions"].values():
                    arms = direction["arms"]
                    k = "P50_NORM_1000_LR10"
                    arms["P50_LR10"], arms[k] = arms[k], arms["P50_LR10"]

        for field, change in [
            ("seed", lambda d: first(d).update(seedA=37001)),
            ("derived", lambda d: candidate(d).update(M=-100)),
            ("roles", swap),
            ("nan", lambda d: candidate(d).update(N=float("nan"))),
        ]:
            with self.subTest(field=field), mutate(folder / "results.json", change):
                check = self.run_cli("verify_y13b_confirm_independent.py", "--run-dir", folder)
                self.assertNotEqual(check.returncode, 0, check.stdout[-260:])

    def test_06_resume_cannot_accept_corruption(self):
        folder = self.root / "runs/043"
        with mutate(folder / "results.json", lambda d: candidate(d).update(N=-100)):
            previous = (folder / "results.json").read_bytes()
            proc = self.run_cli("run_y13b_confirm.py", "--run-dir", folder, "--resume")
            self.assertNotEqual(proc.returncode, 0, proc.stdout[-260:])
            self.assertEqual((folder / "results.json").read_bytes(), previous)

    def test_07_spotcheck_must_compare_all_fields_and_types(self):
        for a, b in [
            ({"arm": 1}, {}), ({"N": 0}, {"N": False}),
            ({"N": 0.1}, {"N": float("nan")}), ({"N": 0.1}, {"N": float("inf")}),
        ]:
            with self.subTest(a=a, b=b):
                with self.assertRaises((AssertionError, ValueError)):
                    comparator.max_numeric_diff(a, b)
        self.assertEqual(comparator.max_numeric_diff({"elapsedSeconds": 1}, {"elapsedSeconds": 4})[0], 0.)

    def test_08_exploration_manifest_and_results_must_match(self):
        folder = self.root / "runs/045"
        with mutate(folder / "run_manifest.json", lambda m: m["effectiveSpec"].update(baseSeedC=123)):
            with self.assertRaises(ValueError):
                self.build()

    def test_09_approval_is_conditional_on_registry(self):
        path = self.root / "configs/archived_runs_registry.json"
        with mutate(path, lambda d: d["slots"].pop("q50_block1")):
            with self.assertRaises(ValueError):
                self.build()

    def test_10_fully_completed_resume_and_incomplete_identity(self):
        folder = self.root / "runs/043"
        runner = ROOT / "scripts/run_y13b_confirm.py"
        manifest, records = folder / "run_manifest.json", folder / "results.json"
        plan = read(manifest)["planHash"]
        original = records.read_bytes()
        ok = self.run_cli(runner.name, "--run-dir", folder, "--resume")
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertEqual(records.read_bytes(), original)
        with mutate(records, lambda d: d["records"].popitem()):
            # Old results are readable but must never be continued with changed code.
            with self.assertRaises(ValueError):
                read_resume(folder, plan, str(runner))
            with mutate(manifest, lambda m: m.update(runnerLfSha256=file_digest(runner))):
                self.assertEqual(len(read_resume(folder, plan, str(runner))["records"]), 39)
                for change in [lambda d: d.update(studyId="unknown"),
                               lambda d: candidate(d).update(N=0.55),
                               lambda d: first(d).update(pairIndex=True)]:
                    with mutate(records, change), self.assertRaises(ValueError):
                        read_resume(folder, plan, str(runner))
                with mutate(manifest, lambda m: m.update(coreLfSha256="0" * 64)):
                    with self.assertRaises(ValueError):
                        read_resume(folder, plan, str(runner))

    def test_11_invalid_json_is_rejected_before_coercion(self):
        path = self.root / "duplicate.json"
        for invalid in ['{"N":1,"N":0}', '{"N":NaN}', '{"N":1e999}', '{"N":-Infinity}', '[]']:
            with self.subTest(invalid=invalid):
                path.write_text(invalid, encoding="utf-8")
                with self.assertRaises(ValueError):
                    read(path)


class NumericIntegrityTests(unittest.TestCase):
    def test_q26_csv_shape_and_paired_values(self):
        import verify_repro_integrity as audit
        records = sorted(read(ROOT / "runs/009/results.json")["records"].values(),
                         key=lambda r: r["pairIndex"])
        original = ROOT / "reports/forgetting_pairs.csv"
        audit.verify_csv(records, original)
        with original.open(encoding="utf8", newline="") as source:
            clean = list(csv.reader(source))
        (ROOT / ".tmp").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / ".tmp") as work:
            path = Path(work) / "test.csv"
            for kind in ("digit", "order", "missing", "nonfinite", "duplicate", "wrong time"):
                with self.subTest(kind=kind):
                    rows = [r.copy() for r in clean]
                    if kind == "digit":
                        rows[3][11] = str(float(rows[3][11]) + 0.000001)
                    elif kind == "order":
                        rows[1], rows[2] = rows[2], rows[1]
                    elif kind == "missing":
                        rows.pop()
                    elif kind == "nonfinite":
                        rows[3][-2] = "NaN"
                    elif kind == "duplicate":
                        rows[0][5] = rows[0][6]
                    else:
                        rows[3][9], rows[3][13] = rows[3][13], rows[3][9]
                    with path.open("w", encoding="utf8", newline="") as output:
                        csv.writer(output).writerows(rows)
                    with self.assertRaises(AssertionError):
                        audit.verify_csv(records, path)

    def test_q26_rejects_incorrect_t_cutoffs_without_optional_packages(self):
        import verify_repro_integrity as audit
        original = audit.rep_mod.t_crit_95
        with patch.dict(sys.modules, {"scipy": None}):
            self.assertIn("optional comparison not run", audit.verify_critical_values())
            for altered_df in (1, 2, 19, 119):
                def changed(df):
                    return original(df) + (1e-6 if df == altered_df else 0)
                with self.subTest(df=altered_df), patch.object(audit.rep_mod, "t_crit_95", changed):
                    with self.assertRaisesRegex(AssertionError, f"df={altered_df} central mass"):
                        audit.verify_critical_values()


if __name__ == "__main__":
    unittest.main()
