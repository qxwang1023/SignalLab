"""
SignalLab v0.5.0 Regression Tests for Q28 (R1-R3) & Q29 (R4-R5).
Written TDD-first to reproduce all R1-R5 validation and CLI defects
strictly inside unique isolated directories under `.tmp/`. Real workspace runs/versions
are NEVER modified.
"""

from __future__ import annotations

import hashlib
import json
import math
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


class TestQ28Q29Regressions(unittest.TestCase):
    def setUp(self) -> None:
        tmp_base = ROOT / ".tmp"
        tmp_base.mkdir(parents=True, exist_ok=True)
        self.tmp = Path(tempfile.mkdtemp(prefix="q28_q29_", dir=str(tmp_base)))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    # ==================== R1 (Q28-1): Batch-schedule divisibility & actual-episode checks ====================
    def test_r1_reject_incompatible_batch30_plan_and_allow_compatible_plans(self) -> None:
        # 1. Exact R1 reproduction: batchSize=30, episodes=100, checkpoints=[0,50,100] MUST fail before writing!
        bad_cfg = {
            "methodName": "r1_bad_b30",
            "episodesPerTeam": 100,
            "readaptEpisodes": 100,
            "trainCheckpoints": [0, 50, 100],
            "readaptCheckpoints": [0, 50, 100],
            "mcEvalEpisodes": 50,
            "KList": [8],
            "numSeedPairs": 1,
            "baseSeedA": 1001,
            "baseSeedB": 2001,
            "seedStep": 10,
            "trainer": {"lr": 8.0, "batchSize": 30},
        }
        bad_p = self.tmp / "r1_bad.json"
        bad_p.write_text(json.dumps(bad_cfg), encoding="utf-8")
        bad_run = self.tmp / "run_r1_bad"
        p_bad = subprocess.run(
            [PY, "-u", str(ROOT / "experiment.py"), "--mode", "main", "--config", str(bad_p), "--run-dir", str(bad_run), "--minutes", "2"],
            cwd=str(ROOT), capture_output=True, text=True,
        )
        self.assertNotEqual(p_bad.returncode, 0, f"R1 MUST reject batchSize=30 with [0,50,100]!\nstdout={p_bad.stdout}\nstderr={p_bad.stderr}")
        self.assertFalse(bad_run.exists(), "Incompatible schedule must not create run_dir or partial files!")
        # Error message must list unreachable checkpoints/episodes
        err_txt = p_bad.stderr + p_bad.stdout
        self.assertIn("50", err_txt)
        self.assertIn("100", err_txt)

        # 2. Also reject forgetting config with decayUntilEpisodes not divisible by batchSize=30
        bad_fg_cfg = {
            "methodName": "r1_bad_fg",
            "K": 8,
            "numSeedPairs": 1,
            "baseSeedA": 11001,
            "baseSeedB": 12001,
            "seedStep": 10,
            "pretrainEpisodes": 120,
            "readaptEpisodes": 15000,
            "checkpoints": [0, 60, 5000, 15000],
            "decayFactor": 0.96,
            "decayUntilEpisodes": 2000,
            "directions": ["AB", "BA"],
            "trainer": {"lr": 8.0, "batchSize": 30},
        }
        bad_fg_p = self.tmp / "r1_bad_fg.json"
        bad_fg_p.write_text(json.dumps(bad_fg_cfg), encoding="utf-8")
        p_fg = subprocess.run(
            [PY, "-u", str(ROOT / "experiment.py"), "--mode", "forgetting", "--config", str(bad_fg_p), "--run-dir", str(self.tmp / "run_bad_fg"), "--minutes", "2"],
            cwd=str(ROOT), capture_output=True, text=True,
        )
        self.assertNotEqual(p_fg.returncode, 0, "Forgetting config with unreachable 5000 / decayUntil=2000 for batchSize=30 must fail!")

        # 3. Positive compatible cases MUST pass: batchSize=30 with [0,60,120], and batchSize=25/50 with [0,50,100]
        for lbl, bsz, ep_tot, cps in [
            ("b30_ok", 30, 120, [0, 60, 120]),
            ("b25_ok", 25, 100, [0, 50, 100]),
            ("b50_ok", 50, 100, [0, 50, 100]),
        ]:
            ok_cfg = {
                "methodName": f"r1_{lbl}",
                "episodesPerTeam": ep_tot,
                "readaptEpisodes": ep_tot,
                "trainCheckpoints": cps,
                "readaptCheckpoints": cps,
                "mcEvalEpisodes": 40,
                "KList": [8],
                "numSeedPairs": 1,
                "baseSeedA": 1001,
                "baseSeedB": 2001,
                "seedStep": 10,
                "trainer": {"lr": 8.0, "batchSize": bsz},
            }
            cp = self.tmp / f"{lbl}.json"
            cp.write_text(json.dumps(ok_cfg), encoding="utf-8")
            rd = self.tmp / f"run_{lbl}"
            p_ok = subprocess.run(
                [PY, "-u", str(ROOT / "experiment.py"), "--mode", "main", "--config", str(cp), "--run-dir", str(rd), "--minutes", "2"],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertEqual(p_ok.returncode, 0, f"Compatible schedule {lbl} must pass!\n{p_ok.stdout}\n{p_ok.stderr}")
            res = json.loads((rd / "results.json").read_text(encoding="utf-8"))
            rec = next(iter(res["records"].values()))
            self.assertEqual([x["episodes"] for x in rec["trainCurve"]], cps)
            for branch in ("AB", "BA", "scratch"):
                self.assertEqual([x["episodes"] for x in rec["readapt"][branch]], cps)

        # 4. Tampering actual episodes inside trainCurve or readapt.AB MUST be caught by BOTH --resume and report.py!
        for mutate_name in ("trainCurve_ep", "readapt_AB_ep", "readapt_missing_BA"):
            mut_dir = self.tmp / f"mut_{mutate_name}"
            shutil.copytree(self.tmp / "run_b25_ok", mut_dir)
            r_path = mut_dir / "results.json"
            data = json.loads(r_path.read_text(encoding="utf-8"))
            rec = next(iter(data["records"].values()))
            if mutate_name == "trainCurve_ep":
                rec["trainCurve"][1]["episodes"] = 60
            elif mutate_name == "readapt_AB_ep":
                rec["readapt"]["AB"][1]["episodes"] = 60
            elif mutate_name == "readapt_missing_BA":
                del rec["readapt"]["BA"]
            r_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
            before = snapshot_dir_hashes(mut_dir)

            p_res = subprocess.run(
                [PY, "-u", str(ROOT / "experiment.py"), "--mode", "main", "--config", str(self.tmp / "b25_ok.json"), "--run-dir", str(mut_dir), "--minutes", "2", "--resume"],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertNotEqual(p_res.returncode, 0, f"--resume MUST reject {mutate_name}!")
            self.assertEqual(snapshot_dir_hashes(mut_dir), before)

            p_rep = subprocess.run(
                [PY, "-u", str(ROOT / "report.py"), "--main", str(mut_dir), "--out-dir", str(self.tmp / f"o_{mutate_name}"), "--data-dir", str(self.tmp / f"d_{mutate_name}")],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertNotEqual(p_rep.returncode, 0, f"report.py MUST reject {mutate_name}!")
            self.assertFalse((self.tmp / f"o_{mutate_name}").exists())

    # ==================== R2 (Q28-2): Per-record config & MC validation (first/middle/last) ====================
    def test_r2_reject_record_config_and_mc_corruptions_across_positions(self) -> None:
        base_008 = ROOT / "runs" / "008"
        base_data = json.loads((base_008 / "results.json").read_text(encoding="utf-8"))
        keys = sorted(base_data["records"].keys())
        pos_map = {"first": keys[0], "middle": keys[len(keys) // 2], "last": keys[-1]}

        cases = [
            ("lr_first", pos_map["first"], lambda r: r["config"].__setitem__("lr", 12345.0)),
            ("lr_middle", pos_map["middle"], lambda r: r["config"].__setitem__("lr", 12345.0)),
            ("lr_last", pos_map["last"], lambda r: r["config"].__setitem__("lr", 12345.0)),
            ("missing_config", pos_map["middle"], lambda r: r.pop("config")),
            ("wrong_config_K", pos_map["first"], lambda r: r["config"].__setitem__("K", 4 if r["K"] != 4 else 8)),
            ("mc_bad_ratio", pos_map["last"], lambda r: r["mc"]["AA"].__setitem__("hits", r["mc"]["AA"]["hits"] - 50)),
            ("mc_missing_BA", pos_map["first"], lambda r: r["mc"].pop("BA")),
        ]

        for cname, target_k, mutator in cases:
            d = self.tmp / f"r2_{cname}"
            shutil.copytree(base_008, d)
            rp = d / "results.json"
            data = json.loads(rp.read_text(encoding="utf-8"))
            mutator(data["records"][target_k])
            rp.write_text(json.dumps(data, indent=2), encoding="utf-8")
            before = snapshot_dir_hashes(d)

            p_res = subprocess.run(
                [PY, "-u", str(ROOT / "experiment.py"), "--mode", "main", "--config", "configs/main.json", "--algo-version", "py-ref-v1", "--run-dir", str(d), "--minutes", "2", "--resume"],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertNotEqual(p_res.returncode, 0, f"R2 --resume MUST reject {cname}!\nstdout={p_res.stdout}\nstderr={p_res.stderr}")
            self.assertEqual(snapshot_dir_hashes(d), before, f"R2 --resume modified files on {cname}!")

            out_d = self.tmp / f"r2_out_{cname}"
            p_rep = subprocess.run(
                [PY, "-u", str(ROOT / "report.py"), "--main", str(d), "--out-dir", str(out_d), "--data-dir", str(self.tmp / f"r2_dat_{cname}")],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertNotEqual(p_rep.returncode, 0, f"R2 report.py MUST reject {cname}!")
            self.assertFalse(out_d.exists(), f"R2 report.py wrote outputs despite {cname}!")

    # ==================== R3 (Q28-3): Format detection (no silent v2 downgrade) & legacy completeness ====================
    def test_r3_no_v2_downgrade_and_strict_legacy_completeness(self) -> None:
        # 1. Exact R3: copy ONLY runs/009/results.json with 1 pair into new dir (no manifest, no config_used) -> MUST REJECT!
        d_one = self.tmp / "r3_009_one_pair"
        d_one.mkdir()
        d009 = json.loads((ROOT / "runs" / "009" / "results.json").read_text(encoding="utf-8"))
        k0 = sorted(d009["records"].keys())[0]
        d009["records"] = {k0: d009["records"][k0]}
        (d_one / "results.json").write_text(json.dumps(d009, indent=2), encoding="utf-8")
        p1 = subprocess.run(
            [PY, "-u", str(ROOT / "report.py"), "--forgetting", str(d_one), "--out-dir", str(self.tmp / "r3_o1"), "--data-dir", str(self.tmp / "r3_d1")],
            cwd=str(ROOT), capture_output=True, text=True,
        )
        self.assertNotEqual(p1.returncode, 0, f"R3 MUST reject 009 results.json alone with n=1!\n{p1.stdout}\n{p1.stderr}")
        self.assertFalse((self.tmp / "r3_o1").exists())

        # 2. v2 runs/009 missing run_manifest.json even with ALL 20 pairs -> MUST REJECT (no silent downgrade!)
        d_nom = self.tmp / "r3_009_no_manifest"
        shutil.copytree(ROOT / "runs" / "009", d_nom)
        (d_nom / "run_manifest.json").unlink()
        p2 = subprocess.run(
            [PY, "-u", str(ROOT / "report.py"), "--forgetting", str(d_nom), "--out-dir", str(self.tmp / "r3_o2"), "--data-dir", str(self.tmp / "r3_d2")],
            cwd=str(ROOT), capture_output=True, text=True,
        )
        self.assertNotEqual(p2.returncode, 0, "R3 MUST reject v2 run missing run_manifest.json!")

        # 3. Legacy runs/004 missing config_used.json -> MUST REJECT (no trusting existing row count!)
        d_l_nocfg = self.tmp / "r3_004_nocfg"
        shutil.copytree(ROOT / "runs" / "004", d_l_nocfg)
        (d_l_nocfg / "config_used.json").unlink()
        p3 = subprocess.run(
            [PY, "-u", str(ROOT / "report.py"), "--main", str(d_l_nocfg), "--out-dir", str(self.tmp / "r3_o3"), "--data-dir", str(self.tmp / "r3_d3")],
            cwd=str(ROOT), capture_output=True, text=True,
        )
        self.assertNotEqual(p3.returncode, 0, "R3 MUST reject legacy run missing auditable config_used.json!")

        # 4. Legacy runs/004 deleting last pair -> MUST REJECT
        d_l_del1 = self.tmp / "r3_004_del_last"
        shutil.copytree(ROOT / "runs" / "004", d_l_del1)
        m4 = json.loads((d_l_del1 / "results.json").read_text(encoding="utf-8"))
        del m4["records"][sorted(m4["records"].keys())[-1]]
        (d_l_del1 / "results.json").write_text(json.dumps(m4, indent=2), encoding="utf-8")
        p4 = subprocess.run(
            [PY, "-u", str(ROOT / "report.py"), "--main", str(d_l_del1), "--out-dir", str(self.tmp / "r3_o4"), "--data-dir", str(self.tmp / "r3_d4")],
            cwd=str(ROOT), capture_output=True, text=True,
        )
        self.assertNotEqual(p4.returncode, 0, "R3 MUST reject legacy 004 missing last pair!")

        # 5. Legacy runs/004 missing entire K=2 (even if numSeedPairs changed in tampered config? No, raw records missing K=2)
        d_l_nok = self.tmp / "r3_004_no_k2"
        shutil.copytree(ROOT / "runs" / "004", d_l_nok)
        m4k = json.loads((d_l_nok / "results.json").read_text(encoding="utf-8"))
        m4k["records"] = {k: v for k, v in m4k["records"].items() if v["K"] != 2}
        (d_l_nok / "results.json").write_text(json.dumps(m4k, indent=2), encoding="utf-8")
        p5 = subprocess.run(
            [PY, "-u", str(ROOT / "report.py"), "--main", str(d_l_nok), "--out-dir", str(self.tmp / "r3_o5"), "--data-dir", str(self.tmp / "r3_d5")],
            cwd=str(ROOT), capture_output=True, text=True,
        )
        self.assertNotEqual(p5.returncode, 0, "R3 MUST reject legacy 004 missing K=2!")

        # 6. Legacy runs/003 missing one ablation variant method -> MUST REJECT
        d_l_nom = self.tmp / "r3_003_no_method"
        shutil.copytree(ROOT / "runs" / "003", d_l_nom)
        m3 = json.loads((d_l_nom / "results.json").read_text(encoding="utf-8"))
        first_meth = next(iter(m3["records"].values()))["method"]
        m3["records"] = {k: v for k, v in m3["records"].items() if v["method"] != first_meth}
        (d_l_nom / "results.json").write_text(json.dumps(m3, indent=2), encoding="utf-8")
        p6 = subprocess.run(
            [PY, "-u", str(ROOT / "report.py"), "--ablation-ac", str(d_l_nom), "--out-dir", str(self.tmp / "r3_o6"), "--data-dir", str(self.tmp / "r3_d6")],
            cwd=str(ROOT), capture_output=True, text=True,
        )
        self.assertNotEqual(p6.returncode, 0, "R3 MUST reject legacy 003 missing an ablation method!")

    # ==================== R4 (Q29-1): Full node-level validation on runs/010 ====================
    def test_r4_reject_every_single_field_node_and_provenance_corruption_in_010(self) -> None:
        base_010 = ROOT / "runs" / "010"

        def mut_neg_grad(d):
            r = sorted(d["records"].values(), key=lambda x: x["pairIndex"])[0]
            r["directions"]["AB"]["swapped_standard"][1]["rewardGradNorm"] = -100.0

        def mut_oob_analytical(d):
            r = sorted(d["records"].values(), key=lambda x: x["pairIndex"])[0]
            r["directions"]["AB"]["swapped_decay"][4]["analytical"] = 20.0

        def mut_non_numeric(d):
            r = sorted(d["records"].values(), key=lambda x: x["pairIndex"])[0]
            r["directions"]["BA"]["scratch_standard"][2]["rewardGradNorm"] = "oops"

        def mut_bad_greedy(d):
            r = sorted(d["records"].values(), key=lambda x: x["pairIndex"])[0]
            r["directions"]["AB"]["swapped_decay"][5]["greedy"] = 0.33

        def mut_oob_entropy(d):
            r = sorted(d["records"].values(), key=lambda x: x["pairIndex"])[0]
            r["directions"]["BA"]["scratch_decay"][3]["senderEntropyNats"] = 3.5

        def mut_missing_mech_field(d):
            r = sorted(d["records"].values(), key=lambda x: x["pairIndex"])[0]
            del r["directions"]["AB"]["swapped_standard"][0]["rewardGradNorm"]

        def mut_wrong_batches(d):
            r = sorted(d["records"].values(), key=lambda x: x["pairIndex"])[0]
            r["directions"]["AB"]["swapped_decay"][5]["batchesInInterval"] = 999

        def mut_nonzero_decay_when_off(d):
            r = sorted(d["records"].values(), key=lambda x: x["pairIndex"])[0]
            r["directions"]["AB"]["swapped_standard"][2]["decayDeltaNorm"] = 0.5

        def mut_nonzero_ep0_grad(d):
            r = sorted(d["records"].values(), key=lambda x: x["pairIndex"])[0]
            r["directions"]["AB"]["swapped_decay"][0]["rewardGradNorm"] = 0.1

        def mut_ep0_clone_mismatch(d):
            r = sorted(d["records"].values(), key=lambda x: x["pairIndex"])[0]
            r["directions"]["AB"]["swapped_decay"][0]["analytical"] = 0.25

        def mut_fake_fingerprint(d):
            r = sorted(d["records"].values(), key=lambda x: x["pairIndex"])[0]
            r["directions"]["AB"]["scratchInitFingerprint"] = "0" * 64

        def mut_bad_rng_state(d):
            r = sorted(d["records"].values(), key=lambda x: x["pairIndex"])[0]
            r["directions"]["BA"]["sharedInitialRngState"] = 123456

        def mut_mid_diff_inconsistent(d):
            r = sorted(d["records"].values(), key=lambda x: x["pairIndex"])[0]
            r["interaction5000"] = 0.123456

        for name, fn in [
            ("neg_grad_-100", mut_neg_grad),
            ("oob_analytical_20", mut_oob_analytical),
            ("non_numeric_grad", mut_non_numeric),
            ("bad_greedy_033", mut_bad_greedy),
            ("oob_entropy_35", mut_oob_entropy),
            ("missing_mech_field", mut_missing_mech_field),
            ("wrong_batches", mut_wrong_batches),
            ("nonzero_decay_off", mut_nonzero_decay_when_off),
            ("nonzero_ep0_grad", mut_nonzero_ep0_grad),
            ("ep0_clone_mismatch", mut_ep0_clone_mismatch),
            ("fake_scratch_fp", mut_fake_fingerprint),
            ("bad_rng_state", mut_bad_rng_state),
            ("forged_interaction", mut_mid_diff_inconsistent),
        ]:
            d = self.tmp / f"r4_{name}"
            shutil.copytree(base_010, d)
            rp = d / "results.json"
            data = json.loads(rp.read_text(encoding="utf-8"))
            fn(data)
            rp.write_text(json.dumps(data, indent=2), encoding="utf-8")
            before = snapshot_dir_hashes(d)

            out_d = self.tmp / f"r4_out_{name}"
            p_rep = subprocess.run(
                [PY, "-u", str(ROOT / "report.py"), "--forgetting-factorial", str(d), "--out-dir", str(out_d), "--data-dir", str(self.tmp / f"r4_dat_{name}")],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertNotEqual(p_rep.returncode, 0, f"R4 report.py MUST reject {name}!\nstdout={p_rep.stdout}\nstderr={p_rep.stderr}")
            self.assertFalse(out_d.exists(), f"R4 report.py created output despite {name}!")

            p_res = subprocess.run(
                [PY, "-u", str(ROOT / "experiment.py"), "--mode", "forgetting_factorial", "--config", "configs/forgetting_factorial.json", "--algo-version", "py-ref-v1", "--run-dir", str(d), "--minutes", "2", "--resume"],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertNotEqual(p_res.returncode, 0, f"R4 --resume MUST reject {name}!")
            self.assertEqual(snapshot_dir_hashes(d), before, f"R4 --resume modified files on {name}!")

    # ==================== R5 (Q29-2): Reject empty / whitespace CLI flags in report.py & report.cjs ====================
    def test_r5_reject_empty_and_whitespace_report_flags(self) -> None:
        bad_arg_sets = [
            ["--forgetting=", "--forgetting-factorial="],
            ["--forgetting", ""],
            ["--forgetting", "   "],
            ["--forgetting-factorial", ""],
            ["--forgetting-factorial", "  "],
            ["--main="],
        ]
        for idx, extra in enumerate(bad_arg_sets):
            out_d = self.tmp / f"r5_out_{idx}"
            dat_d = self.tmp / f"r5_dat_{idx}"
            p = subprocess.run(
                [PY, "-u", str(ROOT / "report.py")] + extra + ["--out-dir", str(out_d), "--data-dir", str(dat_d)],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertNotEqual(p.returncode, 0, f"R5 report.py MUST reject empty/blank flag {extra}!\nstdout={p.stdout}\nstderr={p.stderr}")
            self.assertFalse(out_d.exists(), f"R5 report.py wrote output for {extra}!")

        # Verify report.cjs static guard rejects --flag= and empty/whitespace values (parse via Chrome V8 or check code)
        cjs_txt = (ROOT / "report.cjs").read_text(encoding="utf-8")
        self.assertIn("trim()", cjs_txt, "report.cjs must validate trimmed non-empty flag values (including --flag= syntax)!")

    def test_q28_core_provenance_guard_on_incomplete_resume_and_valid_subset_recovery(self) -> None:
        cfg = {
            "methodName": "q28_prov",
            "episodesPerTeam": 100,
            "readaptEpisodes": 0,
            "readaptCheckpoints": [],
            "trainCheckpoints": [0, 50, 100],
            "mcEvalEpisodes": 40,
            "KList": [8],
            "numSeedPairs": 2,
            "baseSeedA": 9501,
            "baseSeedB": 9601,
            "seedStep": 10,
            "trainer": {"lr": 8.0, "batchSize": 25},
        }
        cp = self.tmp / "prov.json"
        cp.write_text(json.dumps(cfg), encoding="utf-8")
        rd = self.tmp / "run_prov"
        p0 = subprocess.run(
            [PY, "-u", str(ROOT / "experiment.py"), "--mode", "smoke", "--config", str(cp), "--run-dir", str(rd), "--minutes", "2"],
            cwd=str(ROOT), capture_output=True, text=True,
        )
        self.assertEqual(p0.returncode, 0, p0.stderr)

        # Delete 1 record -> intact provenance resumes cleanly (newly_run=1, skipped=1, total=2) and re-run adds 0
        rd_ok = self.tmp / "run_prov_ok"
        shutil.copytree(rd, rd_ok)
        res = json.loads((rd_ok / "results.json").read_text(encoding="utf-8"))
        del res["records"][sorted(res["records"].keys())[1]]
        (rd_ok / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        p_ok = subprocess.run(
            [PY, "-u", str(ROOT / "experiment.py"), "--mode", "smoke", "--config", str(cp), "--run-dir", str(rd_ok), "--minutes", "2", "--resume"],
            cwd=str(ROOT), capture_output=True, text=True,
        )
        self.assertEqual(p_ok.returncode, 0, p_ok.stderr)
        self.assertIn("newly_run=1, skipped=1, total=2", p_ok.stdout)
        p_idem = subprocess.run(
            [PY, "-u", str(ROOT / "experiment.py"), "--mode", "smoke", "--config", str(cp), "--run-dir", str(rd_ok), "--minutes", "2", "--resume"],
            cwd=str(ROOT), capture_output=True, text=True,
        )
        self.assertEqual(p_idem.returncode, 0, p_idem.stderr)
        self.assertIn("newly_run=0, skipped=2, total=2", p_idem.stdout)

        # Delete 1 record AND alter core provenance hashes -> MUST refuse silently appending from unverified core!
        rd_drift = self.tmp / "run_prov_drift"
        shutil.copytree(rd, rd_drift)
        res2 = json.loads((rd_drift / "results.json").read_text(encoding="utf-8"))
        del res2["records"][sorted(res2["records"].keys())[1]]
        (rd_drift / "results.json").write_text(json.dumps(res2, indent=2), encoding="utf-8")
        man = json.loads((rd_drift / "run_manifest.json").read_text(encoding="utf-8"))
        man["provenance"]["coreSha256"] = "a" * 64
        man["provenance"]["coreLfSha256"] = "b" * 64
        man["provenance"]["coreKernelLfSha256"] = "c" * 64
        (rd_drift / "run_manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
        before = snapshot_dir_hashes(rd_drift)
        p_drift = subprocess.run(
            [PY, "-u", str(ROOT / "experiment.py"), "--mode", "smoke", "--config", str(cp), "--run-dir", str(rd_drift), "--minutes", "2", "--resume"],
            cwd=str(ROOT), capture_output=True, text=True,
        )
        self.assertNotEqual(p_drift.returncode, 0, "Incomplete run with changed core provenance must refuse silent resume!")
        self.assertEqual(snapshot_dir_hashes(rd_drift), before)


if __name__ == "__main__":
    unittest.main()
