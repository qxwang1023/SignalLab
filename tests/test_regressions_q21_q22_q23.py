"""
SignalLab v0.4.1 Regression Tests for Q21, Q22, and Q23 (TDD: written to catch v0.4.0 defects first).

All destructive mutations, fault injections, and stop-signal simulations execute strictly
inside unique isolated directories under `.tmp/` and clean up after themselves.
Real workspace `runs/`, `versions/`, and outer `STOP_REQUESTED` are NEVER modified.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot_dir_hashes(root: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not root.exists():
        return out
    for p in sorted(root.rglob("*")):
        if p.is_file():
            out[p.relative_to(root).as_posix()] = sha256_file(p)
    return out


class TestQ21Q22Q23Regressions(unittest.TestCase):
    def setUp(self) -> None:
        tmp_base = ROOT / ".tmp"
        tmp_base.mkdir(parents=True, exist_ok=True)
        self.tmp = Path(tempfile.mkdtemp(prefix="q21_q23_", dir=str(tmp_base)))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    # ==================== Q21: Protect Historical Evidence & Isolate Stop Tests ====================
    def test_q21_legacy_inertia_script_default_refuses_overwrite(self) -> None:
        # Build isolated mini workspace copy with scripts + runs/007
        iso = self.tmp / "iso_007"
        (iso / "scripts").mkdir(parents=True)
        (iso / "runs" / "007").mkdir(parents=True)
        for fn in ("scripts/analyze_readapt_inertia.py", "scripts/signallab_py.py", "experiment.py"):
            if (ROOT / fn).exists():
                shutil.copy2(ROOT / fn, iso / fn)
        if (ROOT / "scripts" / "run_validation.py").exists():
            shutil.copy2(ROOT / "scripts" / "run_validation.py", iso / "scripts" / "run_validation.py")
        shutil.copy2(ROOT / "runs" / "007" / "results.json", iso / "runs" / "007" / "results.json")

        before_hash = sha256_file(iso / "runs" / "007" / "results.json")

        # 1. Default run with no arguments must refuse overwriting historical 007
        p_def = subprocess.run(
            [PY, "-u", str(iso / "scripts" / "analyze_readapt_inertia.py")],
            cwd=str(iso),
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(p_def.returncode, 0, f"Default analyze_readapt_inertia.py must refuse writing! stdout={p_def.stdout}")
        self.assertEqual(sha256_file(iso / "runs" / "007" / "results.json"), before_hash)

        # 2. Even explicitly pointing at existing historical runs/007 must be refused
        p_explicit = subprocess.run(
            [
                PY,
                "-u",
                str(iso / "scripts" / "analyze_readapt_inertia.py"),
                "--run-dir",
                str(iso / "runs" / "007"),
                "--algo-version",
                "py-ref-v1",
            ],
            cwd=str(iso),
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(p_explicit.returncode, 0, "Pointing analyze_readapt_inertia.py at runs/007 must fail!")
        self.assertEqual(sha256_file(iso / "runs" / "007" / "results.json"), before_hash)

    def test_q21_non_empty_legacy_dir_not_treated_as_empty(self) -> None:
        legacy_dir = self.tmp / "legacy_non_empty"
        legacy_dir.mkdir(parents=True)
        sentinel = legacy_dir / "legacy_artifact.txt"
        sentinel.write_text("historical evidence", encoding="utf-8")
        before = snapshot_dir_hashes(legacy_dir)

        cfg = {
            "methodName": "m",
            "episodesPerTeam": 100,
            "readaptEpisodes": 0,
            "readaptCheckpoints": [],
            "trainCheckpoints": [0, 100],
            "mcEvalEpisodes": 50,
            "KList": [8],
            "numSeedPairs": 1,
            "baseSeedA": 1001,
            "baseSeedB": 2001,
            "trainer": {"lr": 8.0, "batchSize": 25},
        }
        cfg_path = self.tmp / "mini.json"
        cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

        for extra in ([], ["--resume"]):
            p = subprocess.run(
                [PY, "-u", str(ROOT / "experiment.py"), "--mode", "smoke", "--config", str(cfg_path), "--run-dir", str(legacy_dir), "--minutes", "2"] + extra,
                cwd=str(ROOT),
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(p.returncode, 0, f"Non-empty dir without manifest must be rejected (extra={extra})")
            self.assertEqual(snapshot_dir_hashes(legacy_dir), before)

    def test_q21_stop_test_preserves_outer_stop_requested(self) -> None:
        # Build isolated simulated outer workspace with a pre-existing user STOP_REQUESTED file
        outer = self.tmp / "sim_outer"
        (outer / "scripts").mkdir(parents=True)
        for fn in ("experiment.py", "scripts/signallab_py.py", "scripts/test_stop_and_resume.py"):
            shutil.copy2(ROOT / fn, outer / fn)
        if (ROOT / "scripts" / "run_validation.py").exists():
            shutil.copy2(ROOT / "scripts" / "run_validation.py", outer / "scripts" / "run_validation.py")

        outer_stop = outer / "STOP_REQUESTED"
        outer_stop.write_text("USER_STOP_SENTINEL_KEEP", encoding="utf-8")
        stop_hash_before = sha256_file(outer_stop)

        p = subprocess.run(
            [PY, "-u", str(outer / "scripts" / "test_stop_and_resume.py")],
            cwd=str(outer),
            capture_output=True,
            text=True,
        )
        self.assertEqual(p.returncode, 0, f"Isolated stop test should pass even when outer STOP_REQUESTED exists:\n{p.stdout}\n{p.stderr}")
        self.assertTrue(outer_stop.exists(), "Outer user STOP_REQUESTED was deleted!")
        self.assertEqual(sha256_file(outer_stop), stop_hash_before, "Outer user STOP_REQUESTED was modified!")
        # Must NOT have skipped tests!
        self.assertNotIn("skipping destructive test", p.stdout.lower(), "Test skipped instead of running in isolated copy!")
        self.assertIn("newly_run=1, skipped=2, total=3", p.stdout)
        self.assertIn("newly_run=0, skipped=3, total=3", p.stdout)

    # ==================== Q22: Unified Run, Resume & Report Validation ====================
    def _make_mini_smoke_cfg(self, seed_step: int = 10, n_pairs: int = 2) -> Path:
        cfg = {
            "methodName": "q22_mini",
            "episodesPerTeam": 1000,
            "readaptEpisodes": 0,
            "readaptCheckpoints": [],
            "trainCheckpoints": [0, 500, 1000],
            "mcEvalEpisodes": 100,
            "KList": [8],
            "numSeedPairs": n_pairs,
            "baseSeedA": 9501,
            "baseSeedB": 9601,
            "seedStep": seed_step,
            "trainer": {"lr": 8.0, "batchSize": 25},
        }
        p = self.tmp / f"cfg_step{seed_step}_n{n_pairs}.json"
        p.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        return p

    def test_q22_reject_seed_step_zero_duplicate_samples(self) -> None:
        cfg_zero = self._make_mini_smoke_cfg(seed_step=0, n_pairs=2)
        run_dir = self.tmp / "run_step0"
        p = subprocess.run(
            [PY, "-u", str(ROOT / "experiment.py"), "--mode", "smoke", "--config", str(cfg_zero), "--run-dir", str(run_dir), "--minutes", "2"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(p.returncode, 0, f"seedStep=0 with numSeedPairs=2 must be rejected!\n{p.stdout}\n{p.stderr}")
        self.assertFalse((run_dir / "results.json").exists(), "Must fail before writing results.json")

    def test_q22_reject_corrupted_records_on_resume_and_report(self) -> None:
        cfg_p = self._make_mini_smoke_cfg(seed_step=10, n_pairs=2)
        base_run = self.tmp / "base_2pair"
        p_ok = subprocess.run(
            [PY, "-u", str(ROOT / "experiment.py"), "--mode", "smoke", "--config", str(cfg_p), "--run-dir", str(base_run), "--minutes", "2"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(p_ok.returncode, 0, f"Base 2-pair run failed:\n{p_ok.stdout}\n{p_ok.stderr}")

        # 1. Valid 1-missing subset must recover cleanly via --resume
        sub_ok = self.tmp / "subset_valid"
        shutil.copytree(base_run, sub_ok)
        res = json.loads((sub_ok / "results.json").read_text(encoding="utf-8"))
        ks = sorted(res["records"].keys())
        del res["records"][ks[1]]
        (sub_ok / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        p_rec = subprocess.run(
            [PY, "-u", str(ROOT / "experiment.py"), "--mode", "smoke", "--config", str(cfg_p), "--run-dir", str(sub_ok), "--minutes", "2", "--resume"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(p_rec.returncode, 0, f"Valid missing-1 subset should recover:\n{p_rec.stdout}\n{p_rec.stderr}")
        self.assertIn("newly_run=1, skipped=1, total=2", p_rec.stdout)

        # 2. Five distinct corruptions must ALL be rejected by --resume with zero file changes
        def mutate_seedA(d: Path) -> None:
            r = json.loads((d / "results.json").read_text(encoding="utf-8"))
            k0, k1 = sorted(r["records"].keys())
            del r["records"][k1]
            r["records"][k0]["seedA"] = 7000
            (d / "results.json").write_text(json.dumps(r, indent=2), encoding="utf-8")

        def mutate_planHash(d: Path) -> None:
            r = json.loads((d / "results.json").read_text(encoding="utf-8"))
            r["planHash"] = "bad"
            (d / "results.json").write_text(json.dumps(r, indent=2), encoding="utf-8")

        def mutate_pairIndex(d: Path) -> None:
            r = json.loads((d / "results.json").read_text(encoding="utf-8"))
            k0 = sorted(r["records"].keys())[0]
            r["records"][k0]["pairIndex"] = 1
            (d / "results.json").write_text(json.dumps(r, indent=2), encoding="utf-8")

        def mutate_algoVersion(d: Path) -> None:
            r = json.loads((d / "results.json").read_text(encoding="utf-8"))
            k0 = sorted(r["records"].keys())[0]
            r["records"][k0]["algoVersion"] = "py-fast-v2"
            (d / "results.json").write_text(json.dumps(r, indent=2), encoding="utf-8")

        def mutate_configUsed(d: Path) -> None:
            c = json.loads((d / "config_used.json").read_text(encoding="utf-8"))
            c["episodesPerTeam"] = 2000
            (d / "config_used.json").write_text(json.dumps(c, indent=2), encoding="utf-8")

        for name, fn in [
            ("seedA_7000", mutate_seedA),
            ("results_planHash_bad", mutate_planHash),
            ("record_pairIndex", mutate_pairIndex),
            ("record_algoVersion", mutate_algoVersion),
            ("config_used_drift", mutate_configUsed),
        ]:
            corrupt_dir = self.tmp / f"corrupt_{name}"
            shutil.copytree(base_run, corrupt_dir)
            fn(corrupt_dir)
            before = snapshot_dir_hashes(corrupt_dir)
            p_res = subprocess.run(
                [PY, "-u", str(ROOT / "experiment.py"), "--mode", "smoke", "--config", str(cfg_p), "--run-dir", str(corrupt_dir), "--minutes", "2", "--resume"],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(p_res.returncode, 0, f"Resume MUST reject corruption {name}!\nstdout={p_res.stdout}\nstderr={p_res.stderr}")
            self.assertEqual(snapshot_dir_hashes(corrupt_dir), before, f"Corruption {name} modified files on failure!")

            # Report must also reject the corrupted run when passed as --main
            out_dir = self.tmp / f"out_{name}"
            data_dir = self.tmp / f"data_{name}"
            p_rep = subprocess.run(
                [
                    PY, "-u", str(ROOT / "report.py"),
                    "--ablation-lr", "runs/002",
                    "--ablation-ac", "runs/003",
                    "--ablation-ac-extra", "runs/003b",
                    "--main", str(corrupt_dir),
                    "--pop", "runs/005_full",
                    "--noise", "runs/006",
                    "--forgetting", "runs/009",
                    "--out-dir", str(out_dir),
                    "--data-dir", str(data_dir),
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(p_rep.returncode, 0, f"Report MUST reject corruption {name}!")
            self.assertFalse(out_dir.exists(), f"Report created outputs despite rejecting {name}!")

    def test_q22_forgetting_duplicate_seeds_and_bad_directions(self) -> None:
        base_009 = ROOT / "runs" / "009"

        def run_report_with_009_mutator(name: str, mutator) -> subprocess.CompletedProcess:
            d = self.tmp / f"fg_{name}"
            shutil.copytree(base_009, d)
            res_p = d / "results.json"
            data = json.loads(res_p.read_text(encoding="utf-8"))
            mutator(data)
            res_p.write_text(json.dumps(data, indent=2), encoding="utf-8")
            out_dir = self.tmp / f"fg_out_{name}"
            data_dir = self.tmp / f"fg_data_{name}"
            return subprocess.run(
                [
                    PY, "-u", str(ROOT / "report.py"),
                    "--ablation-lr", "runs/002",
                    "--ablation-ac", "runs/003",
                    "--ablation-ac-extra", "runs/003b",
                    "--main", "runs/004",
                    "--pop", "runs/005_full",
                    "--noise", "runs/006",
                    "--forgetting", str(d),
                    "--out-dir", str(out_dir),
                    "--data-dir", str(data_dir),
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
            )

        def dup_seeds(data):
            recs = sorted(data["records"].values(), key=lambda r: r["pairIndex"])
            recs[1]["seedA"] = recs[0]["seedA"]
            recs[1]["seedB"] = recs[0]["seedB"]

        def missing_ba(data):
            recs = sorted(data["records"].values(), key=lambda r: r["pairIndex"])
            del recs[0]["directions"]["BA"]

        def unknown_dir(data):
            recs = sorted(data["records"].values(), key=lambda r: r["pairIndex"])
            recs[0]["directions"]["XY"] = recs[0]["directions"].pop("BA")

        def bad_cp_order(data):
            recs = sorted(data["records"].values(), key=lambda r: r["pairIndex"])
            recs[0]["checkpoints"][1], recs[0]["checkpoints"][2] = recs[0]["checkpoints"][2], recs[0]["checkpoints"][1]

        for name, fn in [
            ("dup_seeds", dup_seeds),
            ("missing_ba", missing_ba),
            ("unknown_dir_XY", unknown_dir),
            ("bad_cp_order", bad_cp_order),
        ]:
            proc = run_report_with_009_mutator(name, fn)
            self.assertNotEqual(proc.returncode, 0, f"report.py MUST reject 009 mutation '{name}'!\nstdout={proc.stdout}\nstderr={proc.stderr}")

    def test_q22_ablation_same_dir_and_key_collision(self) -> None:
        out_dir = self.tmp / "abl_out"
        data_dir = self.tmp / "abl_data"
        # 1. Passing same directory runs/003 to both --ablation-ac and --ablation-ac-extra must fail
        p_same = subprocess.run(
            [
                PY, "-u", str(ROOT / "report.py"),
                "--ablation-lr", "runs/002",
                "--ablation-ac", "runs/003",
                "--ablation-ac-extra", "runs/003",
                "--main", "runs/004",
                "--pop", "runs/005_full",
                "--noise", "runs/006",
                "--forgetting", "runs/009",
                "--out-dir", str(out_dir),
                "--data-dir", str(data_dir),
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(p_same.returncode, 0, "Passing same dir for both ablation flags must be rejected!")
        self.assertFalse(out_dir.exists())

        # 2. Separate directories containing a duplicate record key must also fail
        dup_copy = self.tmp / "dup_003"
        shutil.copytree(ROOT / "runs" / "003", dup_copy)
        p_dup = subprocess.run(
            [
                PY, "-u", str(ROOT / "report.py"),
                "--ablation-lr", "runs/002",
                "--ablation-ac", "runs/003",
                "--ablation-ac-extra", str(dup_copy),
                "--main", "runs/004",
                "--pop", "runs/005_full",
                "--noise", "runs/006",
                "--forgetting", "runs/009",
                "--out-dir", str(out_dir),
                "--data-dir", str(data_dir),
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(p_dup.returncode, 0, "Colliding record keys across ablation dirs must be rejected!")
        self.assertFalse(out_dir.exists())

    # ==================== Q23: Single Statistical Source & Transactional Outputs ====================
    def test_q23_forgetting_and_main_redundant_field_tampering_rejected(self) -> None:
        # 1. Flip sign of all diff5000 in 009 copy -> MUST fail before writing
        fg_flip = self.tmp / "fg_flip"
        shutil.copytree(ROOT / "runs" / "009", fg_flip)
        d_fg = json.loads((fg_flip / "results.json").read_text(encoding="utf-8"))
        for r in d_fg["records"].values():
            r["diff5000"] = -r["diff5000"]
        (fg_flip / "results.json").write_text(json.dumps(d_fg, indent=2), encoding="utf-8")

        out_dir = self.tmp / "out_flip"
        data_dir = self.tmp / "data_flip"
        p_flip = subprocess.run(
            [
                PY, "-u", str(ROOT / "report.py"),
                "--forgetting", str(fg_flip),
                "--out-dir", str(out_dir),
                "--data-dir", str(data_dir),
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(p_flip.returncode, 0, "Flipping diff5000 in 009 MUST be rejected!")
        self.assertFalse(out_dir.exists())

        # 2. Tamper one pairMean entry in 009 copy -> MUST fail
        fg_pm = self.tmp / "fg_pm"
        shutil.copytree(ROOT / "runs" / "009", fg_pm)
        d_pm = json.loads((fg_pm / "results.json").read_text(encoding="utf-8"))
        r0 = sorted(d_pm["records"].values(), key=lambda x: x["pairIndex"])[0]
        r0["pairMean"]["decay"][5]["analytical"] += 0.05
        (fg_pm / "results.json").write_text(json.dumps(d_pm, indent=2), encoding="utf-8")
        p_pm = subprocess.run(
            [PY, "-u", str(ROOT / "report.py"), "--forgetting", str(fg_pm), "--out-dir", str(out_dir), "--data-dir", str(data_dir)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(p_pm.returncode, 0, "Tampering pairMean in 009 MUST be rejected!")

        # 3. Tamper one swapDrop in 004 copy -> MUST fail
        m_bad = self.tmp / "main_bad"
        shutil.copytree(ROOT / "runs" / "004", m_bad)
        d_m = json.loads((m_bad / "results.json").read_text(encoding="utf-8"))
        first_rec = next(iter(d_m["records"].values()))
        first_rec["cross"]["swapDrop"] += 0.1
        (m_bad / "results.json").write_text(json.dumps(d_m, indent=2), encoding="utf-8")
        p_m = subprocess.run(
            [PY, "-u", str(ROOT / "report.py"), "--main", str(m_bad), "--out-dir", str(out_dir), "--data-dir", str(data_dir)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(p_m.returncode, 0, "Tampering swapDrop in main run MUST be rejected!")

    def test_q23_default_report_generates_complete_16_files_and_works_without_scipy(self) -> None:
        out_dir = self.tmp / "default_out"
        data_dir = self.tmp / "default_data"
        # Default invocation with NO --forgetting flag must include forgetting and write all 16 files!
        p1 = subprocess.run(
            [PY, "-u", str(ROOT / "report.py"), "--out-dir", str(out_dir), "--data-dir", str(data_dir)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(p1.returncode, 0, f"Default report.py failed:\n{p1.stdout}\n{p1.stderr}")
        self.assertTrue((out_dir / "forgetting_pairs.csv").exists(), "Default report.py dropped forgetting_pairs.csv!")
        self.assertTrue((out_dir / "charts" / "forgetting_paired.svg").exists(), "Default report.py dropped forgetting_paired.svg!")
        self.assertTrue((out_dir / "forgetting_factorial_pairs.csv").exists(), "Default report.py dropped Q27 forgetting_factorial_pairs.csv!")
        self.assertTrue((out_dir / "charts" / "forgetting_factorial.svg").exists(), "Default report.py dropped Q27 forgetting_factorial.svg!")
        summ = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        self.assertIn("forgetting", summ, "Default summary.json dropped forgetting!")
        self.assertIn("forgettingFactorial", summ, "Default summary.json dropped forgettingFactorial!")
        self.assertEqual(len(summ["ablationAntiCollapse"]["byK"]["8"]), 8, "K=8 ablation must retain all 8 methods")
        self.assertAlmostEqual(summ["forgetting"]["primaryDiff5000"]["mean"] * 100.0, 66.2122695, places=3)
        self.assertAlmostEqual(summ["forgetting"]["secondaryDiff15000"]["mean"] * 100.0, 57.5810941, places=3)
        self.assertEqual(summ["forgetting"]["positiveCount5000"], 20)
        self.assertEqual(summ["forgetting"]["positiveCount15000"], 20)
        self.assertEqual(summ["forgettingFactorial"]["nPairs"], 20)
        self.assertEqual(summ["forgettingFactorial"]["positiveInteractionCount5000"], 20)

        # Tampering interaction5000 in a copy of runs/010 must be rejected before writing!
        ff_bad = self.tmp / "ff_bad"
        shutil.copytree(ROOT / "runs" / "010", ff_bad)
        d_ff = json.loads((ff_bad / "results.json").read_text(encoding="utf-8"))
        first_ff = next(iter(d_ff["records"].values()))
        first_ff["interaction5000"] = -first_ff["interaction5000"]
        (ff_bad / "results.json").write_text(json.dumps(d_ff, indent=2), encoding="utf-8")
        p_ff_bad = subprocess.run(
            [PY, "-u", str(ROOT / "report.py"), "--forgetting-factorial", str(ff_bad), "--out-dir", str(self.tmp / "ff_out"), "--data-dir", str(self.tmp / "ff_data")],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(p_ff_bad.returncode, 0, "Tampered interaction5000 in runs/010 copy MUST be rejected!")
        self.assertFalse((self.tmp / "ff_out").exists())

        # Running python -S report.py --help (no site-packages / no SciPy) must succeed!
        p_noscipy = subprocess.run(
            [PY, "-S", str(ROOT / "report.py"), "--help"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(p_noscipy.returncode, 0, f"report.py failed without site-packages/SciPy:\n{p_noscipy.stderr}")

    def test_q23_output_path_is_file_and_mid_replace_rollback(self) -> None:
        # 1. --out-dir pointing to an existing regular file must fail cleanly
        reg_file = self.tmp / "not_a_dir"
        reg_file.write_text("sentinel", encoding="utf-8")
        reg_hash = sha256_file(reg_file)
        p_file = subprocess.run(
            [PY, "-u", str(ROOT / "report.py"), "--out-dir", str(reg_file), "--data-dir", str(self.tmp / "d1")],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(p_file.returncode, 0)
        self.assertEqual(sha256_file(reg_file), reg_hash)

        # 2. Mid-commit replacement failure must roll back ALL files to exact pre-run hashes
        out_dir = self.tmp / "rb_out"
        data_dir = self.tmp / "rb_data"
        p_init = subprocess.run(
            [PY, "-u", str(ROOT / "report.py"), "--out-dir", str(out_dir), "--data-dir", str(data_dir)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(p_init.returncode, 0)
        # Modify sentinel content slightly so we can verify rollback restores PRE-RUN content (not new staged content!)
        (out_dir / "summary.json").write_text('{"sentinel": "pre_run_version"}', encoding="utf-8")
        (out_dir / "ablation_lr.csv").write_text("sentinel_pre_run\n", encoding="utf-8")
        before_out = snapshot_dir_hashes(out_dir)
        before_data = snapshot_dir_hashes(data_dir)

        env = os.environ.copy()
        env["SIGNALLAB_REPORT_FAIL_ON_REPLACE_IDX"] = "4"
        p_fail = subprocess.run(
            [PY, "-u", str(ROOT / "report.py"), "--out-dir", str(out_dir), "--data-dir", str(data_dir)],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(p_fail.returncode, 0, "Injected mid-commit fault must fail!")
        self.assertEqual(snapshot_dir_hashes(out_dir), before_out, "Mid-commit failure left partial new files in out_dir!")
        self.assertEqual(snapshot_dir_hashes(data_dir), before_data, "Mid-commit failure left partial new files in data_dir!")


if __name__ == "__main__":
    unittest.main()
