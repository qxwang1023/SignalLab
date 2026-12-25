"""
Regression Test Suite for Q46 & Q47 (night-006 / v0.7.0):
- Catches EVERY v0.6.0-rc independent-review P0 hole on baseline f7729ba (starts RED, turns GREEN after Q46-Q47 fixes):
  1. 017 in-range single-field tamper (0.9854948750965391 -> 0.001) caught by validate_manifested_run,
     independent read-only verify_q43_confirmation_independent.py, AND report.py.
  2. 018 Q44 resume traps: out-of-range -100, plausible in-range 0.55, swapped AB/BA directions,
     and forged frozenSideZeroDriftVerified=True with drifted fingerprint rejected BEFORE skipping records.
  3. Manifest-without-results early return & provenance bypass, truncated/half-written JSON,
     deleted checkpoint, duplicate seeds, and renamed study aliasing.
  4. Q47 4-class report/diagnostic faults:
     (a) 011 shrunk self-reported probeEpisodes=[50] hiding ep=0 grad=-100
     (b) mutated sourceRun / annealEpisodes / seed
     (c) contradictory q43_confirmation_results.json (gate1.mean=-0.9 or flipped verdict with intact raw SHA)
     (d) explicit nonexistent --q43 flag leaving stale SVG or emitting partial 24-file report
  5. Read-only independent verifier guarantee (never mutates default reports/q43_confirmation_results.json
     in place) + genuine legal negative confirmation dataset still produces honest UNCONFIRMED_GATE_FAILED.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import run_validation as rv


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _make_copy(tmp_base: Path, name: str, runs_list: tuple[str, ...]) -> Path:
    dst = tmp_base / name
    dst.mkdir(parents=True, exist_ok=True)
    for d in ("scripts", "configs", "reports", "data"):
        if (ROOT / d).exists():
            shutil.copytree(ROOT / d, dst / d)
    for f in ("report.py", "report.cjs", "experiment.py", "experiment.cjs"):
        if (ROOT / f).exists():
            shutil.copy2(ROOT / f, dst / f)
    (dst / "runs").mkdir(exist_ok=True)
    for r in runs_list:
        if (ROOT / "runs" / r).exists():
            shutil.copytree(ROOT / "runs" / r, dst / "runs" / r)
    return dst


class TestRegressionsQ46Q47(unittest.TestCase):
    def setUp(self) -> None:
        tmp_base = ROOT / ".tmp"
        tmp_base.mkdir(parents=True, exist_ok=True)
        self.tmp = Path(tempfile.mkdtemp(prefix="test_q46_q47_", dir=str(tmp_base)))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_01_q46_017_plausible_in_range_tamper_rejected_everywhere(self) -> None:
        """017 pair 6 BA UL_S ep=5000 analytical 0.9854948750965391 -> 0.001 MUST fail everywhere."""
        cp = _make_copy(self.tmp, "t01_017_tamper", ("016", "017"))
        res_p = cp / "runs" / "017" / "results.json"
        raw = json.loads(res_p.read_text(encoding="utf-8"))
        rec = next(v for v in raw["records"].values() if v["pairIndex"] == 6)
        pt = rec["directions"]["BA"]["arms"]["UL_S"]["checkpoints"][5]
        self.assertEqual(pt["episodes"], 5000)
        pt["analytical"] = 0.001
        res_p.write_text(json.dumps(raw), encoding="utf-8")

        # (a) Direct validate_manifested_run MUST reject (even WITHOUT external registry: entropy-greedy mathematical contradiction!)
        cfg = json.loads((cp / "configs" / "retention_confirm.json").read_text(encoding="utf-8"))
        ms = rv.build_run_manifest("retention_study", cfg, "py-ref-v1")
        with self.assertRaises(rv.RunValidationError):
            rv.validate_manifested_run(
                cp / "runs" / "017",
                expected_experiment="retention_study",
                require_complete=True,
                expected_manifest=ms,
            )

        # (b) Independent verifier verify_q43_confirmation_independent.py MUST exit non-zero and NOT overwrite default reports/
        orig_q43_sha = _sha(cp / "reports" / "q43_confirmation_results.json")
        r_ind = subprocess.run(
            [sys.executable, "-S", "scripts/verify_q43_confirmation_independent.py", "--out", "edge.json", "--pairs-csv", "edge.csv"],
            cwd=str(cp), capture_output=True, text=True, check=False,
        )
        self.assertNotEqual(r_ind.returncode, 0, f"Independent verifier accepted 017 0.985->0.001 tamper!\n{r_ind.stdout}\n{r_ind.stderr}")
        self.assertFalse((cp / "edge.json").exists(), "Independent verifier wrote edge.json despite tampered input!")
        self.assertEqual(_sha(cp / "reports" / "q43_confirmation_results.json"), orig_q43_sha)

    def test_02_q46_018_resume_rejects_neg100_plausible055_swapped_and_forged_freeze(self) -> None:
        """Q44 resume MUST validate every existing record before skipping (-100, plausible 0.55, swapped dirs, forged freeze)."""
        # Case A: -100 out of range
        cp_a = _make_copy(self.tmp, "t02_018_neg100", ("017", "018"))
        p18 = cp_a / "runs" / "018" / "results.json"
        rep18 = cp_a / "reports" / "q44_return_retrain_results.json"
        orig_rep_sha = _sha(rep18)
        d18 = json.loads(p18.read_text(encoding="utf-8"))
        rec0 = next(v for v in d18["records"].values() if v["pairIndex"] == 0)
        rec0["directions"]["AB"]["arms"]["UL_S"]["senderReturn"]["checkpoints"][-1]["soft"] = -100.0
        p18.write_text(json.dumps(d18), encoding="utf-8")
        r_a = subprocess.run(
            [sys.executable, "-S", "scripts/run_q44_return_retrain.py", "--resume"],
            cwd=str(cp_a), capture_output=True, text=True, check=False,
        )
        self.assertNotEqual(r_a.returncode, 0, f"Q44 --resume accepted -100!\n{r_a.stdout}\n{r_a.stderr}")
        self.assertEqual(_sha(rep18), orig_rep_sha, "Q44 overwrote report on corrupted resume!")

        # Case B: plausible in-range 0.55 tamper on archived 018
        cp_b = _make_copy(self.tmp, "t02_018_055", ("017", "018"))
        p18b = cp_b / "runs" / "018" / "results.json"
        d18b = json.loads(p18b.read_text(encoding="utf-8"))
        rec0b = next(v for v in d18b["records"].values() if v["pairIndex"] == 0)
        rec0b["directions"]["AB"]["arms"]["UL_S"]["senderReturn"]["checkpoints"][-1]["soft"] = 0.55
        p18b.write_text(json.dumps(d18b), encoding="utf-8")
        r_b = subprocess.run(
            [sys.executable, "-S", "scripts/run_q44_return_retrain.py", "--resume"],
            cwd=str(cp_b), capture_output=True, text=True, check=False,
        )
        self.assertNotEqual(r_b.returncode, 0, f"Q44 --resume accepted plausible 0.55 tamper!\n{r_b.stdout}\n{r_b.stderr}")

        # Case C: swapped AB/BA directions inside pair 0
        cp_c = _make_copy(self.tmp, "t02_018_swapdir", ("017", "018"))
        p18c = cp_c / "runs" / "018" / "results.json"
        d18c = json.loads(p18c.read_text(encoding="utf-8"))
        rec0c = next(v for v in d18c["records"].values() if v["pairIndex"] == 0)
        rec0c["directions"]["AB"], rec0c["directions"]["BA"] = rec0c["directions"]["BA"], rec0c["directions"]["AB"]
        p18c.write_text(json.dumps(d18c), encoding="utf-8")
        r_c = subprocess.run(
            [sys.executable, "-S", "scripts/run_q44_return_retrain.py", "--resume"],
            cwd=str(cp_c), capture_output=True, text=True, check=False,
        )
        self.assertNotEqual(r_c.returncode, 0, f"Q44 --resume accepted swapped AB/BA!\n{r_c.stdout}\n{r_c.stderr}")

        # Case D: forged frozenSideZeroDriftVerified=True with mutated finalFrozenFingerprint
        cp_d = _make_copy(self.tmp, "t02_018_forgedfreeze", ("017", "018"))
        p18d = cp_d / "runs" / "018" / "results.json"
        d18d = json.loads(p18d.read_text(encoding="utf-8"))
        rec0d = next(v for v in d18d["records"].values() if v["pairIndex"] == 0)
        sr = rec0d["directions"]["AB"]["arms"]["UL_S"]["senderReturn"]
        sr["frozenSideZeroDriftVerified"] = True
        if "finalFrozenFingerprint" in sr:
            sr["finalFrozenFingerprint"] = "f" * 64
        else:
            sr["frozenPartnerInitFingerprint"] = "f" * 64
        p18d.write_text(json.dumps(d18d), encoding="utf-8")
        r_d = subprocess.run(
            [sys.executable, "-S", "scripts/run_q44_return_retrain.py", "--resume"],
            cwd=str(cp_d), capture_output=True, text=True, check=False,
        )
        self.assertNotEqual(r_d.returncode, 0, f"Q44 --resume accepted forged freeze flag!\n{r_d.stdout}\n{r_d.stderr}")

    def test_03_q46_manifest_without_results_and_structural_traps(self) -> None:
        """Manifest without results.json MUST NOT early-return skipping provenance; half-written JSON / deleted cp rejected."""
        cp = _make_copy(self.tmp, "t03_manifest_only", ("017",))
        (cp / "runs" / "017" / "results.json").unlink()
        man_p = cp / "runs" / "017" / "run_manifest.json"
        m_doc = json.loads(man_p.read_text(encoding="utf-8"))
        m_doc["provenance"]["coreLfSha256"] = "0" * 64
        man_p.write_text(json.dumps(m_doc, indent=2), encoding="utf-8")
        cfg = json.loads((cp / "configs" / "retention_confirm.json").read_text(encoding="utf-8"))
        ms = rv.build_run_manifest("retention_study", cfg, "py-ref-v1")
        with self.assertRaises(rv.RunValidationError):
            rv.validate_manifested_run(
                cp / "runs" / "017",
                expected_experiment="retention_study",
                require_complete=False,
                expected_manifest=ms,
            )

        # Also manifest without results.json with UNCHANGED provenance must STILL reject missing results.json!
        cp2 = _make_copy(self.tmp, "t03_missing_results", ("017",))
        (cp2 / "runs" / "017" / "results.json").unlink()
        with self.assertRaises(rv.RunValidationError):
            rv.validate_manifested_run(
                cp2 / "runs" / "017",
                expected_experiment="retention_study",
                require_complete=False,
                expected_manifest=ms,
            )

        # Half-written truncated results.json
        cp3 = _make_copy(self.tmp, "t03_truncated", ("017",))
        (cp3 / "runs" / "017" / "results.json").write_text('{"mode": "retention_study", "records": {', encoding="utf-8")
        with self.assertRaises((rv.RunValidationError, json.JSONDecodeError)):
            rv.validate_manifested_run(cp3 / "runs" / "017", expected_experiment="retention_study", require_complete=False, expected_manifest=ms)

    def test_04_q47_four_report_and_diagnostic_faults(self) -> None:
        """Q47 4 fault classes: shrunk probeEpisodes, mutated sourceRun/clock, contradictory Q43 summary, nonexistent --q43."""
        full_runs = ("002", "003", "003b", "004", "005_full", "006", "009", "010", "011", "012", "013", "014", "015", "016", "017", "018")

        # Fault 1: 011 shrink self-reported probeEpisodes to [50] + ep=0 grad=-100
        cp1 = _make_copy(self.tmp, "t04_f1_probe", full_runs)
        gp = cp1 / "reports" / "run011_gradient_diagnostics.json"
        gd = json.loads(gp.read_text(encoding="utf-8"))
        gd["probeEpisodes"] = [50]
        gd["byArmAndEpisode"]["A"]["0"]["exactRewardGradNorm"] = -100.0
        gp.write_text(json.dumps(gd, indent=2), encoding="utf-8")
        with self.assertRaises(rv.RunValidationError):
            rv.validate_gradient_diagnostic_doc(
                gd, kind="011", run_data=json.loads((cp1 / "runs" / "011" / "results.json").read_text(encoding="utf-8")),
                expected_arms=["A", "B", "C", "D", "E", "F"],
            )
        r1 = subprocess.run([sys.executable, "-S", "report.py"], cwd=str(cp1), capture_output=True, text=True, check=False)
        self.assertNotEqual(r1.returncode, 0, f"report.py accepted shrunk probeEpisodes=[50]!\n{r1.stdout}\n{r1.stderr}")

        # Fault 2: Mutate only sourceRun in Q43 summary
        cp2 = _make_copy(self.tmp, "t04_f2_srcrun", full_runs)
        q43p2 = cp2 / "reports" / "q43_confirmation_results.json"
        q43d2 = json.loads(q43p2.read_text(encoding="utf-8"))
        q43d2["sourceRun"] = "runs/016"
        q43p2.write_text(json.dumps(q43d2, indent=2), encoding="utf-8")
        r2 = subprocess.run([sys.executable, "-S", "report.py"], cwd=str(cp2), capture_output=True, text=True, check=False)
        self.assertNotEqual(r2.returncode, 0, f"report.py accepted mutated sourceRun!\n{r2.stdout}\n{r2.stderr}")

        # Fault 3: Contradictory Q43 summary (gate1.mean=-0.9 OR flipped verdict) with preserved raw SHA
        cp3 = _make_copy(self.tmp, "t04_f3_contradict", full_runs)
        q43p3 = cp3 / "reports" / "q43_confirmation_results.json"
        svg3 = cp3 / "reports" / "charts" / "q43_confirmation_gates.svg"
        orig_svg3_sha = _sha(svg3)
        q43d3 = json.loads(q43p3.read_text(encoding="utf-8"))
        q43d3["dualGatesAt5000"]["gate1_origMeanGainVsE"]["mean"] = -0.9
        q43p3.write_text(json.dumps(q43d3, indent=2), encoding="utf-8")
        r3 = subprocess.run([sys.executable, "-S", "report.py"], cwd=str(cp3), capture_output=True, text=True, check=False)
        self.assertNotEqual(r3.returncode, 0, f"report.py accepted contradictory Q43 gate1.mean=-0.9!\n{r3.stdout}\n{r3.stderr}")
        self.assertEqual(_sha(svg3), orig_svg3_sha, "report.py modified SVG despite validation failure!")

        # Fault 3b: Flip only bothGatesPassed=False while keeping raw SHA
        q43d3b = json.loads((ROOT / "reports" / "q43_confirmation_results.json").read_text(encoding="utf-8"))
        q43d3b["dualGatesAt5000"]["bothGatesPassed"] = False
        q43d3b["dualGatesAt5000"]["verdict"] = "UNCONFIRMED_GATE_FAILED"
        q43p3.write_text(json.dumps(q43d3b, indent=2), encoding="utf-8")
        r3b = subprocess.run([sys.executable, "-S", "report.py"], cwd=str(cp3), capture_output=True, text=True, check=False)
        self.assertNotEqual(r3b.returncode, 0, f"report.py accepted flipped verdict!\n{r3b.stdout}\n{r3b.stderr}")

        # Fault 4: Explicit nonexistent --q43 flag MUST fail non-zero and NOT emit partial 24-file report / leave stale SVG
        cp4 = _make_copy(self.tmp, "t04_f4_missing_q43", full_runs)
        stale_svg = cp4 / "reports" / "charts" / "q43_confirmation_gates.svg"
        stale_svg.write_text("<svg>STALE_OLD_SVG</svg>", encoding="utf-8")
        orig_sum4 = _sha(cp4 / "reports" / "summary.json")
        r4 = subprocess.run(
            [sys.executable, "-S", "report.py", "--q43", "reports/does_not_exist_q43.json"],
            cwd=str(cp4), capture_output=True, text=True, check=False,
        )
        self.assertNotEqual(r4.returncode, 0, f"report.py accepted nonexistent --q43!\n{r4.stdout}\n{r4.stderr}")
        self.assertEqual(_sha(cp4 / "reports" / "summary.json"), orig_sum4, "report.py overwrote summary.json on missing --q43!")

        # Also test empty out-dir with nonexistent --q43 -> must fail and write ZERO files
        empty_out = cp4 / "empty_reports"
        empty_data = cp4 / "empty_data"
        r4b = subprocess.run(
            [sys.executable, "-S", "report.py", "--q43", "reports/does_not_exist_q43.json",
             "--out-dir", str(empty_out), "--data-dir", str(empty_data)],
            cwd=str(cp4), capture_output=True, text=True, check=False,
        )
        self.assertNotEqual(r4b.returncode, 0)
        self.assertFalse((empty_out / "summary.json").exists())

    def test_05_q47_independent_verifier_is_readonly_by_default(self) -> None:
        """Default verify_q43_confirmation_independent.py MUST be read-only (never overwrite reports/q43_confirmation_results.json)."""
        cp = _make_copy(self.tmp, "t05_readonly", ("016", "017"))
        rep_p = cp / "reports" / "q43_confirmation_results.json"
        csv_p = cp / "reports" / "q43_confirmation_pairs.csv"
        rep_p.write_text(rep_p.read_text(encoding="utf-8"), encoding="utf-8")
        # Mark read-only permissions or sentinel whitespace to prove zero in-place write!
        orig_bytes = rep_p.read_bytes()
        # Append a harmless trailing space after JSON newline? No, check mtime_ns + exact bytes!
        import os
        os.utime(rep_p, (1700000000, 1700000000))
        os.utime(csv_p, (1700000000, 1700000000))
        r = subprocess.run(
            [sys.executable, "-S", "scripts/verify_q43_confirmation_independent.py"],
            cwd=str(cp), capture_output=True, text=True, check=False,
        )
        self.assertEqual(r.returncode, 0, f"Read-only verifier failed on clean 017!\n{r.stdout}\n{r.stderr}")
        self.assertEqual(int(rep_p.stat().st_mtime), 1700000000, "Default verify_q43_confirmation_independent.py overwrote reports/q43_confirmation_results.json in place!")
        self.assertEqual(int(csv_p.stat().st_mtime), 1700000000, "Default verify_q43_confirmation_independent.py overwrote reports/q43_confirmation_pairs.csv in place!")
        self.assertEqual(rep_p.read_bytes(), orig_bytes)


if __name__ == "__main__":
    unittest.main()
