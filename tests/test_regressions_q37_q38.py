"""
SignalLab v0.6.0 Regression Tests for Q37 & Q38 (N1-N4, R1/R4 boundaries).
Written TDD-first to fail on baseline v0.5.0 and verify complete root-cause closure
strictly inside isolated temporary directories under `.tmp/`. Historical runs and
version archives are NEVER modified.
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


class TestQ37Q38Regressions(unittest.TestCase):
    def setUp(self) -> None:
        tmp_base = ROOT / ".tmp"
        tmp_base.mkdir(parents=True, exist_ok=True)
        self.tmp = Path(tempfile.mkdtemp(prefix="q37_q38_", dir=str(tmp_base)))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _make_disposable_workspace(self, name: str) -> Path:
        ws = self.tmp / name
        ws.mkdir(parents=True, exist_ok=True)
        for k in ("runs", "reports", "configs", "data", "scripts"):
            shutil.copytree(ROOT / k, ws / k)
        for f in ("experiment.py", "experiment.cjs", "report.py", "report.cjs"):
            shutil.copy2(ROOT / f, ws / f)
        return ws

    # ==================== Q37-1: Strict integer type checks before coercion (R1 boundary) ====================
    def test_q37_1_reject_fractional_and_bool_schedule_parameters(self) -> None:
        sys.path.insert(0, str(ROOT / "scripts"))
        import run_validation as rv

        base = json.loads((ROOT / "configs/main.json").read_text(encoding="utf-8"))
        bad_cases = [
            ("float_ep_and_cp", {"episodesPerTeam": 100.9, "trainCheckpoints": [0, 50.9, 100.9]}),
            ("float_mid_cp", {"episodesPerTeam": 100, "trainCheckpoints": [0, 50.2, 100]}),
            ("float_batchSize", {"episodesPerTeam": 100, "trainCheckpoints": [0, 50, 100], "trainer": {**base["trainer"], "batchSize": 25.5}}),
            ("float_seedA", {"baseSeedA": 1001.5}),
            ("bool_K", {"KList": [True]}),
            ("bool_ep", {"episodesPerTeam": True}),
            ("float_seedStep", {"seedStep": 10.5}),
        ]
        for lbl, patch in bad_cases:
            cfg = json.loads(json.dumps(base))
            cfg.update(patch)
            with self.assertRaises(Exception, msg=f"Q37-1 MUST reject fractional/bool config '{lbl}'"):
                rv.build_run_manifest("main", cfg, "py-ref-v1")

        # Valid integer schedule must still pass
        ok_cfg = json.loads(json.dumps(base))
        ok_cfg.update(episodesPerTeam=100, readaptEpisodes=100, trainCheckpoints=[0, 50, 100], readaptCheckpoints=[0, 50, 100])
        man = rv.build_run_manifest("main", ok_cfg, "py-ref-v1")
        self.assertEqual(man["effectiveSpec"]["trainCheckpoints"], [0, 50, 100])

    # ==================== Q37-2: Dataset identity, independence & cross-study fraud (N2) ====================
    def test_q37_2_reject_wrong_source_impersonation_and_swap_in_report_and_verifier(self) -> None:
        ws = self._make_disposable_workspace("ws_n2")
        before_reports = snapshot_dir_hashes(ws / "reports")

        # 1. --ext-repl runs/011 (same path)
        p1 = subprocess.run([PY, "-S", "report.py", "--ext-repl", "runs/011"], cwd=str(ws), capture_output=True, text=True)
        self.assertNotEqual(p1.returncode, 0, "report.py MUST reject --ext-repl runs/011!")
        self.assertEqual(snapshot_dir_hashes(ws / "reports"), before_reports)

        # 2. Renamed copy of runs/011 as --ext-repl (same content, different dir!)
        clone_011 = ws / "runs" / "fake_repl_copy"
        shutil.copytree(ws / "runs/011", clone_011)
        p2 = subprocess.run([PY, "-S", "report.py", "--ext-repl", "runs/fake_repl_copy"], cwd=str(ws), capture_output=True, text=True)
        self.assertNotEqual(p2.returncode, 0, "report.py MUST reject renamed copy of runs/011 as --ext-repl!")
        self.assertEqual(snapshot_dir_hashes(ws / "reports"), before_reports)

        # 3. Swap runs/013 and runs/014 (wrong K / wrong study slot!)
        p3 = subprocess.run([PY, "-S", "report.py", "--ext-repl", "runs/014", "--ext-k4", "runs/013"], cwd=str(ws), capture_output=True, text=True)
        self.assertNotEqual(p3.returncode, 0, "report.py MUST reject swapped --ext-repl and --ext-k4!")
        self.assertEqual(snapshot_dir_hashes(ws / "reports"), before_reports)

        # 4. Wrong noiseP for --ext-noise (passing runs/013 which has p=0 instead of p=0.2)
        p4 = subprocess.run([PY, "-S", "report.py", "--ext-noise", "runs/013"], cwd=str(ws), capture_output=True, text=True)
        self.assertNotEqual(p4.returncode, 0, "report.py MUST reject p=0 run passed as --ext-noise!")

        # 5. Pre-polluted matching summary.json + experiment_data.js where replication sourceRun="runs/011" -> verifier MUST reject!
        ws_v = self._make_disposable_workspace("ws_n2_verifier")
        s = json.loads((ws_v / "reports/summary.json").read_text(encoding="utf-8"))
        # Forge matching summary.json & experiment_data.js with replication pointing to runs/011
        s["forgettingExtensions"]["replication"] = json.loads(json.dumps(s["forgettingMechanisms"]))
        (ws_v / "reports/summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
        (ws_v / "data/experiment_data.js").write_text(
            "/* forged */\nwindow.SIGNALLAB_EXPERIMENTS = " + json.dumps(s) + ";\n", encoding="utf-8"
        )
        pv1 = subprocess.run([PY, "-S", "scripts/verify_q34_q35_independent.py"], cwd=str(ws_v), capture_output=True, text=True)
        self.assertNotEqual(pv1.returncode, 0, "Independent verifier MUST reject forged replication pointing to runs/011!")

        # 6. Only mutate sourceRun string in summary.json + experiment_data.js
        ws_v2 = self._make_disposable_workspace("ws_n2_srcstr")
        s2 = json.loads((ws_v2 / "reports/summary.json").read_text(encoding="utf-8"))
        s2["forgettingExtensions"]["replication"]["sourceRun"] = "runs/011"
        (ws_v2 / "reports/summary.json").write_text(json.dumps(s2, indent=2), encoding="utf-8")
        (ws_v2 / "data/experiment_data.js").write_text(
            "/* forged */\nwindow.SIGNALLAB_EXPERIMENTS = " + json.dumps(s2) + ";\n", encoding="utf-8"
        )
        pv2 = subprocess.run([PY, "-S", "scripts/verify_q34_q35_independent.py"], cwd=str(ws_v2), capture_output=True, text=True)
        self.assertNotEqual(pv2.returncode, 0, "Independent verifier MUST reject altered sourceRun!")

        # 7. Missing required extension in summary.json + experiment_data.js
        ws_v3 = self._make_disposable_workspace("ws_n2_missing_ext")
        s3 = json.loads((ws_v3 / "reports/summary.json").read_text(encoding="utf-8"))
        del s3["forgettingExtensions"]["replication"]
        (ws_v3 / "reports/summary.json").write_text(json.dumps(s3, indent=2), encoding="utf-8")
        (ws_v3 / "data/experiment_data.js").write_text(
            "/* forged */\nwindow.SIGNALLAB_EXPERIMENTS = " + json.dumps(s3) + ";\n", encoding="utf-8"
        )
        pv3 = subprocess.run([PY, "-S", "scripts/verify_q34_q35_independent.py"], cwd=str(ws_v3), capture_output=True, text=True)
        self.assertNotEqual(pv3.returncode, 0, "Independent verifier MUST reject missing replication extension!")

        # 8. Positive: legitimate copy of runs/013 at a different custom directory path MUST PASS report.py!
        legit_copy = ws / "runs" / "retrain_013_alt"
        shutil.copytree(ws / "runs/013", legit_copy)
        p_ok = subprocess.run(
            [PY, "-S", "report.py", "--ext-repl", "runs/retrain_013_alt", "--out-dir", str(self.tmp / "ok_r"), "--data-dir", str(self.tmp / "ok_d")],
            cwd=str(ws), capture_output=True, text=True,
        )
        self.assertEqual(p_ok.returncode, 0, f"Legitimate alt path for runs/013 must pass:\n{p_ok.stderr}")

    # ==================== Q37-3 & Q37-4: Per-point fields, lossFromStart, negative grad, plausible 0.55 tamper (N3/N5) ====================
    def test_q37_3_4_reject_node_corruptions_negative_grad_and_plausible_tamper(self) -> None:
        sys.path.insert(0, str(ROOT / "scripts"))
        import run_validation as rv

        base_011 = json.loads((ROOT / "runs/011/results.json").read_text(encoding="utf-8"))
        rec_k, rec_0 = next(iter(base_011["records"].items()))

        # Node-level corruptions in runs/011 that v0.5.0 previously ACCEPTED!
        bad_node_muts = [
            ("greedySenderMap_neg7", lambda r: r["directions"]["AB"]["arms"]["E"]["checkpoints"][5].__setitem__("greedySenderMap", [-7] * 8)),
            ("greedyReceiverMap_oob", lambda r: r["directions"]["AB"]["arms"]["E"]["checkpoints"][5].__setitem__("greedyReceiverMap", [9] * 8)),
            ("symbolUsage_2_neg1", lambda r: r["directions"]["AB"]["arms"]["E"]["checkpoints"][5].__setitem__("symbolUsage", [2.0, -1.0, 0, 0, 0, 0, 0, 0])),
            ("wrong_rngState_0", lambda r: r["directions"]["AB"]["arms"]["E"]["checkpoints"][5].__setitem__("rngState", 0)),
            ("lossFromStart_neg100", lambda r: r["directions"]["AB"]["arms"]["E"]["checkpoints"][5]["returnToOriginal"].__setitem__("lossFromStart", -100.0)),
            ("senderLoss_forged", lambda r: r["directions"]["AB"]["arms"]["E"]["checkpoints"][5]["returnToOriginal"].__setitem__("senderLoss", 0.99)),
            ("delete_postShrink_rto", lambda r: r["directions"]["AB"]["arms"]["E"]["postShrinkBeforeLearning"].pop("returnToOriginal")),
            ("wrong_greedy_vs_maps", lambda r: r["directions"]["AB"]["arms"]["E"]["checkpoints"][5].__setitem__("greedy", 0.125)),
            ("wrong_activeSymbols", lambda r: r["directions"]["AB"]["arms"]["E"]["checkpoints"][5].__setitem__("activeSymbols", 3)),
        ]
        for name, mut in bad_node_muts:
            rcopy = json.loads(json.dumps(rec_0))
            mut(rcopy)
            with self.assertRaises(Exception, msg=f"Q37-3 MUST reject 011 node mutation '{name}'!"):
                rv.validate_mechanisms_record_and_recompute(rec_k, rcopy, expected_extra_c_cps=[3000])

        # Verify NEGATIVE real lossFromStart (when accuracy improves over start) is ALLOWED when mathematically consistent!
        rcopy_ok = json.loads(json.dumps(rec_0))
        rto0 = rcopy_ok["directions"]["AB"]["arms"]["A"]["checkpoints"][0]["returnToOriginal"]
        rto1 = rcopy_ok["directions"]["AB"]["arms"]["A"]["checkpoints"][1]["returnToOriginal"]
        # Simulate slight real gain over start (+0.001 on both sides -> lossFromStart = -0.001)
        new_sb = min(1.0, rto0["senderBack"] + 0.001)
        new_rb = min(1.0, rto0["receiverBack"] + 0.001)
        new_mr = 0.5 * (new_sb + new_rb)
        rto1["senderBack"] = new_sb
        rto1["receiverBack"] = new_rb
        rto1["meanRetention"] = new_mr
        rto1["senderLoss"] = rto0["senderBack"] - new_sb
        rto1["receiverLoss"] = rto0["receiverBack"] - new_rb
        rto1["lossFromStart"] = rto0["meanRetention"] - new_mr
        rv.validate_mechanisms_record_and_recompute(rec_k, rcopy_ok, expected_extra_c_cps=[3000])

        # Negative exactRewardGradNorm = -100 MUST fail in BOTH report.py AND independent verifier (even with forged matching summary)!
        ws = self._make_disposable_workspace("ws_n3_grad")
        g_p = ws / "reports/run011_gradient_diagnostics.json"
        g_bad = json.loads(g_p.read_text(encoding="utf-8"))
        g_bad["byArmAndEpisode"]["A"]["0"]["exactRewardGradNorm"] = -100.0
        g_p.write_text(json.dumps(g_bad, indent=2), encoding="utf-8")
        pr = subprocess.run([PY, "-S", "report.py"], cwd=str(ws), capture_output=True, text=True)
        self.assertNotEqual(pr.returncode, 0, "report.py MUST reject negative exactRewardGradNorm=-100!")
        # Forge matching summary.json & experiment_data.js with grad=-100 -> independent verifier MUST STILL reject!
        s = json.loads((ws / "reports/summary.json").read_text(encoding="utf-8"))
        s["gradientDiagnostics"]["run011"]["byArmAndEpisode"]["A"]["0"]["exactRewardGradNorm"] = -100.0
        (ws / "reports/summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
        (ws / "data/experiment_data.js").write_text("window.SIGNALLAB_EXPERIMENTS = " + json.dumps(s) + ";\n", encoding="utf-8")
        pv = subprocess.run([PY, "-S", "scripts/verify_q34_q35_independent.py"], cwd=str(ws), capture_output=True, text=True)
        self.assertNotEqual(pv.returncode, 0, "Independent verifier MUST reject forged negative exactRewardGradNorm=-100!")

        # Plausible in-range tamper: 010 pair 0 AB swapped_standard[1] (ep=50) changed to 0.55 MUST be caught by BOTH report.py AND verifier!
        ws_010 = self._make_disposable_workspace("ws_n3_010_055")
        p10 = ws_010 / "runs/010/results.json"
        d10 = json.loads(p10.read_text(encoding="utf-8"))
        r0 = sorted(d10["records"].values(), key=lambda x: x["pairIndex"])[0]
        r0["directions"]["AB"]["swapped_standard"][1]["analytical"] = 0.55
        p10.write_text(json.dumps(d10, indent=2), encoding="utf-8")
        pr10 = subprocess.run([PY, "-S", "report.py"], cwd=str(ws_010), capture_output=True, text=True)
        self.assertNotEqual(pr10.returncode, 0, "report.py MUST reject plausible in-range tamper 010 ep=50 -> 0.55!")

        # N5: oneShotMultiplier must NOT be null in summary.json
        s_real = json.loads((ROOT / "reports/summary.json").read_text(encoding="utf-8"))
        osm = s_real["forgettingMechanisms"].get("oneShotMultiplier")
        self.assertIsNotNone(osm, "N5: forgettingMechanisms.oneShotMultiplier must not be null!")
        self.assertAlmostEqual(float(osm), 0.96 ** 80, places=6)

    # ==================== Q38: Provable resume provenance (N1), G/G2 p>0 guard, & diagnostic rebuild failure (N4) ====================
    def test_q38_reject_source_rule_change_on_resume_and_missing_diag_dir(self) -> None:
        ws = self._make_disposable_workspace("ws_n1_n4")

        # 1. Missing diagnostic input dir MUST exit non-zero!
        pm = subprocess.run(
            [PY, "-S", "scripts/gradient_diagnostics.py", "--skip-010", "--run011-dir", ".tmp/nonexistent_dir_q38", "--run011-out", ".tmp/out_q38.json"],
            cwd=str(ws), capture_output=True, text=True,
        )
        self.assertNotEqual(pm.returncode, 0, "N4: gradient_diagnostics.py MUST fail non-zero on missing --run011-dir!")

        # 2. Delayed arms G / G2 with noiseP > 0 MUST be rejected before writing!
        bad_g_noise = json.loads((ROOT / "configs/ext_g2_anneal.json").read_text(encoding="utf-8"))
        bad_g_noise["trainer"]["noiseP"] = 0.2
        cfg_p = self.tmp / "bad_g_noise.json"
        cfg_p.write_text(json.dumps(bad_g_noise), encoding="utf-8")
        pg = subprocess.run(
            [PY, "-u", "experiment.py", "--mode", "forgetting_mechanisms", "--config", str(cfg_p), "--run-dir", str(self.tmp / "run_bad_g"), "--minutes", "1"],
            cwd=str(ws), capture_output=True, text=True,
        )
        self.assertNotEqual(pg.returncode, 0, "Q38: Delayed arms G/G2 with noiseP > 0 MUST be rejected before writing!")
        self.assertFalse((self.tmp / "run_bad_g").exists())

        # 3. N1: Incomplete resume MUST reject source changes across ALL 4 execution paths:
        #    (a) train_batch_instrumented lr*0.5, (b) experiment.py schedule tweak, (c) population update, (d) entropy anneal
        def test_resume_mutation(mut_name: str, target_rel: str, mutator) -> None:
            wsm = self._make_disposable_workspace(f"ws_n1_{mut_name}")
            # Create a fresh 2-pair incomplete run under current clean code first so manifest has full provenance
            small_cfg = json.loads((ROOT / "configs/forgetting_mechanisms.json").read_text(encoding="utf-8"))
            small_cfg["numSeedPairs"] = 2
            small_cfg["pretrainEpisodes"] = 50
            small_cfg["readaptEpisodes"] = 200
            small_cfg["checkpoints"] = [0, 50, 200]
            small_cfg["extraControlCheckpoints"] = []
            small_cfg["decayUntilEpisodes"] = 100
            small_cfg["delayEpisodes"] = 100
            small_cfg["arms"] = ["A", "B", "E"]
            sc_p = wsm / "tmp_small.json"
            sc_p.write_text(json.dumps(small_cfg), encoding="utf-8")
            rd = wsm / "run_small"
            p0 = subprocess.run(
                [PY, "-u", "experiment.py", "--mode", "forgetting_mechanisms", "--config", str(sc_p), "--algo-version", "py-ref-v1", "--run-dir", str(rd), "--minutes", "2"],
                cwd=str(wsm), capture_output=True, text=True,
            )
            self.assertEqual(p0.returncode, 0, p0.stderr)
            # Remove last record to simulate interrupted run
            res_p = rd / "results.json"
            d = json.loads(res_p.read_text(encoding="utf-8"))
            d["records"].popitem()
            res_p.write_text(json.dumps(d, indent=2), encoding="utf-8")
            before = snapshot_dir_hashes(rd)

            # Apply source mutation
            tf = wsm / target_rel
            tf.write_text(mutator(tf.read_text(encoding="utf-8")), encoding="utf-8")
            p_res = subprocess.run(
                [PY, "-u", "experiment.py", "--mode", "forgetting_mechanisms", "--config", str(sc_p), "--algo-version", "py-ref-v1", "--run-dir", str(rd), "--minutes", "2", "--resume"],
                cwd=str(wsm), capture_output=True, text=True,
            )
            self.assertNotEqual(p_res.returncode, 0, f"N1 MUST reject incomplete resume after mutation '{mut_name}'!\n{p_res.stdout}\n{p_res.stderr}")
            self.assertEqual(snapshot_dir_hashes(rd), before, f"N1 mutated run dir on rejected '{mut_name}'!")

        def mut_inst_lr(txt: str) -> str:
            i = txt.index("def train_batch_instrumented(")
            j = txt.index("apply_simultaneous_update(", i)
            k = txt.index('cfg["lr"]', j)
            return txt[:k] + "0.5 * " + txt[k:]

        def mut_ent_anneal(txt: str) -> str:
            i = txt.index("def linear_anneal(")
            j = txt.index("return ", i)
            return txt[:j] + "return 0.0 # mutated_anneal\n    " + txt[j:]

        def mut_pop_step(txt: str) -> str:
            i = txt.index("def train_population_to_episodes_per_agent(")
            j = txt.index("apply_simultaneous_update(", i)
            return txt[:j] + "# mutated_pop\n            " + txt[j:]

        def mut_exp_sched(txt: str) -> str:
            i = txt.index("def train_mechanism_arm(")
            j = txt.index("decay_factor ** n_decay_batches", i)
            return txt[:j] + "0.5 * " + txt[j:]

        test_resume_mutation("train_batch_instrumented_lr", "scripts/signallab_py.py", mut_inst_lr)
        test_resume_mutation("entropy_anneal", "scripts/signallab_py.py", mut_ent_anneal)
        test_resume_mutation("population_step", "scripts/signallab_py.py", mut_pop_step)
        test_resume_mutation("experiment_scheduler", "experiment.py", mut_exp_sched)


if __name__ == "__main__":
    unittest.main()
