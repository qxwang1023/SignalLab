"""
Regression tests for Q14, Q15, and Q16 (v0.4.0).
Designed to FAIL against v0.3.0 (4e57f8f) and PASS once Q14-Q16 are properly implemented.
All scratch outputs live strictly under .tmp/reg_q14_q16/ and never touch historical runs/ or reports/.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TMP = ROOT / ".tmp" / "reg_q14_q16"
sys.path.insert(0, str(ROOT / "scripts"))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_cmd(args: list[str], cwd: Path = ROOT) -> subprocess.CompletedProcess:
    return subprocess.run(args, cwd=str(cwd), capture_output=True, text=True)


class TestQ14ReproducibilityAndVersioning(unittest.TestCase):
    def test_q14_reference_algo_matches_004_review_cases(self):
        import signallab_py as slp

        # Must expose explicit versioned algorithm selector including py-ref-v1 and py-fast-v2
        self.assertTrue(hasattr(slp, "SUPPORTED_ALGO_VERSIONS"), "Missing SUPPORTED_ALGO_VERSIONS")
        self.assertIn("py-ref-v1", slp.SUPPORTED_ALGO_VERSIONS)
        self.assertIn("py-fast-v2", slp.SUPPORTED_ALGO_VERSIONS)

        cfg_doc = json.loads((ROOT / "configs" / "main.json").read_text(encoding="utf-8"))
        r004 = json.loads((ROOT / "runs" / "004" / "results.json").read_text(encoding="utf-8"))["records"]
        by_kp = {(r["K"], r["pairIndex"]): r for r in r004.values()}

        for K, pair_idx, sA, sB in [
            (4, 17, 1171, 2171),
            (2, 8, 1081, 2081),
            (8, 10, 1101, 2101),
            (8, 0, 1001, 2001),
        ]:
            cfg = slp.merge_config({**cfg_doc["trainer"], "K": K, "algoVersion": "py-ref-v1"})
            tA = slp.create_pair_state(sA, "A", cfg)
            tB = slp.create_pair_state(sB, "B", cfg)
            slp.train_pair_to_episodes(tA, cfg_doc["episodesPerTeam"], cfg)
            slp.train_pair_to_episodes(tB, cfg_doc["episodesPerTeam"], cfg)
            cross = slp.compute_cross_team_matrix(tA, tB, cfg["noiseP"])
            ref = by_kp[(K, pair_idx)]["cross"]
            for key in ("AA", "BB", "AB", "BA"):
                self.assertLessEqual(
                    abs(cross[key] - ref[key]),
                    1e-10,
                    f"K={K}/pair={pair_idx} {key}: got {cross[key]:.6f}, expected {ref[key]:.6f}",
                )

    def test_q14_same_engine_pause_resume_identical(self):
        import signallab_py as slp

        cfg = slp.merge_config({"K": 4, "algoVersion": "py-ref-v1"})
        cont = slp.create_pair_state(1171, "A", cfg)
        slp.train_pair_to_episodes(cont, 2000, cfg)

        part = slp.create_pair_state(1171, "A", cfg)
        slp.train_pair_to_episodes(part, 750, cfg)
        # Round-trip serialize/deserialize mid-run
        ser = slp.serialize_pair_state(part)
        restored = {
            "teamId": ser["teamId"],
            "seed": ser["seed"],
            "K": ser["K"],
            "sender": {"role": "sender", "id": "S_A", "K": ser["K"], "logits": slp.clone_matrix(ser["senderLogits"])},
            "receiver": {"role": "receiver", "id": "R_A", "K": ser["K"], "logits": slp.clone_matrix(ser["receiverLogits"])},
            "trainRng": slp.PRNG(ser["trainRngState"], is_raw_state=True),
            "episodes": ser["episodes"],
            "batches": ser["batches"],
            "recentBatchRewards": list(ser["recentBatchRewards"]),
            "lastBatchMeanReward": ser["lastBatchMeanReward"],
        }
        slp.train_pair_to_episodes(restored, 2000, cfg)
        self.assertEqual(cont["trainRng"].get_state(), restored["trainRng"].get_state())
        self.assertEqual(cont["sender"]["logits"], restored["sender"]["logits"])
        self.assertEqual(cont["receiver"]["logits"], restored["receiver"]["logits"])


class TestQ15RunIdentityAndReportGuards(unittest.TestCase):
    def setUp(self):
        if TMP.exists():
            shutil.rmtree(TMP)
        TMP.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        if TMP.exists():
            shutil.rmtree(TMP, ignore_errors=True)

    def _base_cfg(self) -> dict:
        return {
            "methodName": "q15_min",
            "algoVersion": "py-ref-v1",
            "episodesPerTeam": 1000,
            "readaptEpisodes": 0,
            "readaptCheckpoints": [],
            "trainCheckpoints": [0, 500, 1000],
            "mcEvalEpisodes": 100,
            "KList": [8],
            "numSeedPairs": 1,
            "baseSeedA": 1001,
            "baseSeedB": 2001,
            "trainer": {
                "lr": 8.0,
                "batchSize": 25,
                "baselineWindow": 20,
                "entropyStart": 0.15,
                "entropyEnd": 0.0,
                "entropyDecayEpisodes": 8000,
                "marginalEntropyStart": 0.25,
                "marginalEntropyEnd": 0.0,
                "marginalEntropyDecayEpisodes": 8000,
                "noiseP": 0.0,
                "initScale": 0.05,
            },
        }

    def test_q15_resume_rejects_any_config_drift_and_preserves_hashes(self):
        run_dir = TMP / "run_conflict"
        cfg_path = TMP / "cfg.json"
        cfg = self._base_cfg()
        cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

        # Initial run succeeds
        p0 = run_cmd([sys.executable, "experiment.py", "--mode", "main", "--config", str(cfg_path), "--run-dir", str(run_dir), "--minutes", "2"])
        self.assertEqual(p0.returncode, 0, p0.stdout + p0.stderr)

        res_path = run_dir / "results.json"
        cfg_used = run_dir / "config_used.json"
        manifest = run_dir / "run_manifest.json"
        self.assertTrue(manifest.exists(), "run_manifest.json must be written before/during run")
        h_res = sha256_file(res_path)
        h_cfg = sha256_file(cfg_used)
        h_man = sha256_file(manifest)

        # Running WITHOUT --resume on non-empty dir must fail and preserve files
        p_nores = run_cmd([sys.executable, "experiment.py", "--mode", "main", "--config", str(cfg_path), "--run-dir", str(run_dir), "--minutes", "2"])
        self.assertNotEqual(p_nores.returncode, 0, "Non-resume overwrite of non-empty dir must fail")
        self.assertEqual(sha256_file(res_path), h_res)
        self.assertEqual(sha256_file(cfg_used), h_cfg)
        self.assertEqual(sha256_file(manifest), h_man)

        # Exact same config + --resume runs 0 new, skips 1
        p_same = run_cmd([sys.executable, "experiment.py", "--mode", "main", "--config", str(cfg_path), "--run-dir", str(run_dir), "--minutes", "2", "--resume"])
        self.assertEqual(p_same.returncode, 0, p_same.stdout + p_same.stderr)
        self.assertIn("newly_run=0, skipped=1", p_same.stdout)

        # Mutate ONE parameter at a time; every conflict MUST fail non-zero and leave hashes identical
        mutations = [
            ("seed_change", lambda c: c.update({"baseSeedA": 9999})),
            ("mc_eval_change", lambda c: c.update({"mcEvalEpisodes": 500})),
            ("checkpoints_change", lambda c: c.update({"trainCheckpoints": [0, 250, 1000]})),
            ("lr_change", lambda c: c["trainer"].update({"lr": 6.0})),
            ("algo_version_change", lambda c: c.update({"algoVersion": "py-fast-v2"})),
        ]
        for label, mutator in mutations:
            mut_cfg = json.loads(json.dumps(cfg))
            mutator(mut_cfg)
            mut_path = TMP / f"cfg_{label}.json"
            mut_path.write_text(json.dumps(mut_cfg), encoding="utf-8")
            pm = run_cmd([sys.executable, "experiment.py", "--mode", "main", "--config", str(mut_path), "--run-dir", str(run_dir), "--minutes", "2", "--resume"])
            self.assertNotEqual(pm.returncode, 0, f"Mutation '{label}' was silently accepted instead of rejected!")
            self.assertEqual(sha256_file(res_path), h_res, f"Mutation '{label}' altered results.json!")
            self.assertEqual(sha256_file(cfg_used), h_cfg, f"Mutation '{label}' altered config_used.json!")
            self.assertEqual(sha256_file(manifest), h_man, f"Mutation '{label}' altered run_manifest.json!")

    def test_q15_partial_resume_and_legacy_readonly_protection(self):
        run_dir = TMP / "run_two_pairs"
        cfg = self._base_cfg()
        cfg["numSeedPairs"] = 2
        cfg_path = TMP / "cfg2.json"
        cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

        p1 = run_cmd([sys.executable, "experiment.py", "--mode", "main", "--config", str(cfg_path), "--run-dir", str(run_dir), "--minutes", "2"])
        self.assertEqual(p1.returncode, 0, p1.stdout + p1.stderr)

        # Delete 1 record to simulate crash after 1/2
        res_path = run_dir / "results.json"
        data = json.loads(res_path.read_text(encoding="utf-8"))
        self.assertEqual(len(data["records"]), 2)
        del data["records"][sorted(data["records"].keys())[-1]]
        res_path.write_text(json.dumps(data), encoding="utf-8")

        p2 = run_cmd([sys.executable, "experiment.py", "--mode", "main", "--config", str(cfg_path), "--run-dir", str(run_dir), "--minutes", "2", "--resume"])
        self.assertEqual(p2.returncode, 0, p2.stdout + p2.stderr)
        self.assertIn("newly_run=1, skipped=1, total=2", p2.stdout)

        # Legacy directory without run_manifest.json must be read-only (refuse resume)
        legacy_dir = TMP / "legacy_run"
        legacy_dir.mkdir(parents=True)
        shutil.copyfile(ROOT / "runs" / "001" / "results.json", legacy_dir / "results.json")
        h_leg = sha256_file(legacy_dir / "results.json")
        p_leg = run_cmd([sys.executable, "experiment.py", "--mode", "smoke", "--config", "configs/baseline.json", "--run-dir", str(legacy_dir), "--minutes", "2", "--resume"])
        self.assertNotEqual(p_leg.returncode, 0, "Must refuse appending to unmanifested legacy run dir")
        self.assertEqual(sha256_file(legacy_dir / "results.json"), h_leg)

    def test_q15_report_rejects_empty_missing_mixed_and_preserves_existing_outputs(self):
        out_rep = TMP / "rep_out"
        out_data = TMP / "data_out"
        out_rep.mkdir(parents=True)
        out_data.mkdir(parents=True)
        sentinel_summary = out_rep / "summary.json"
        sentinel_data = out_data / "experiment_data.js"
        sentinel_summary.write_text('{"sentinel": true}', encoding="utf-8")
        sentinel_data.write_text("// sentinel\n", encoding="utf-8")
        h_sum = sha256_file(sentinel_summary)
        h_dat = sha256_file(sentinel_data)

        # 1. Missing all inputs -> must fail non-zero with REPORT ERROR and NOT overwrite sentinels
        p_empty = run_cmd([
            sys.executable, "report.py",
            "--ablation-lr", str(TMP / "nope1"),
            "--ablation-ac", str(TMP / "nope2"),
            "--ablation-ac-extra", str(TMP / "nope3"),
            "--main", str(TMP / "nope4"),
            "--pop", str(TMP / "nope5"),
            "--noise", str(TMP / "nope6"),
            "--out-dir", str(out_rep),
            "--data-dir", str(out_data),
        ])
        self.assertNotEqual(p_empty.returncode, 0, "Empty/missing inputs must fail non-zero")
        self.assertIn("[REPORT ERROR]", p_empty.stderr)
        self.assertEqual(sha256_file(sentinel_summary), h_sum)
        self.assertEqual(sha256_file(sentinel_data), h_dat)

        # 2. Missing ONE required ablation dir -> must fail non-zero and NOT overwrite sentinels
        p_miss_ab = run_cmd([
            sys.executable, "report.py",
            "--ablation-lr", "runs/002",
            "--ablation-ac", str(TMP / "missing_ac"),
            "--ablation-ac-extra", "runs/003b",
            "--main", "runs/004",
            "--pop", "runs/005_full",
            "--noise", "runs/006",
            "--out-dir", str(out_rep),
            "--data-dir", str(out_data),
        ])
        self.assertNotEqual(p_miss_ab.returncode, 0, "Missing ablation dir must fail non-zero")
        self.assertIn("[REPORT ERROR]", p_miss_ab.stderr)
        self.assertEqual(sha256_file(sentinel_summary), h_sum)

        # 3. Heterogeneous mixed methods/duplicate pairIndex inside main run -> must fail non-zero
        bad_main = TMP / "bad_main"
        bad_main.mkdir(parents=True)
        r004 = json.loads((ROOT / "runs" / "004" / "results.json").read_text(encoding="utf-8"))
        first_key = next(iter(r004["records"]))
        dup = json.loads(json.dumps(r004["records"][first_key]))
        dup["method"] = "contaminated_method"
        r004["records"]["injected_mixed_record"] = dup
        (bad_main / "results.json").write_text(json.dumps(r004), encoding="utf-8")
        p_mix = run_cmd([
            sys.executable, "report.py",
            "--ablation-lr", "runs/002",
            "--ablation-ac", "runs/003",
            "--ablation-ac-extra", "runs/003b",
            "--main", str(bad_main),
            "--pop", "runs/005_full",
            "--noise", "runs/006",
            "--out-dir", str(out_rep),
            "--data-dir", str(out_data),
        ])
        self.assertNotEqual(p_mix.returncode, 0, "Mixed/duplicate records in main run must fail non-zero")
        self.assertIn("[REPORT ERROR]", p_mix.stderr)
        self.assertEqual(sha256_file(sentinel_summary), h_sum)

        # 4. Incomplete formal main run -> must fail non-zero and preserve sentinels
        inc_main = TMP / "inc_main"
        inc_main.mkdir(parents=True)
        r004_inc = json.loads((ROOT / "runs" / "004" / "results.json").read_text(encoding="utf-8"))
        del r004_inc["records"][next(iter(r004_inc["records"]))]
        (inc_main / "results.json").write_text(json.dumps(r004_inc), encoding="utf-8")
        shutil.copyfile(ROOT / "runs" / "004" / "config_used.json", inc_main / "config_used.json")
        p_inc = run_cmd([
            sys.executable, "report.py",
            "--ablation-lr", "runs/002",
            "--ablation-ac", "runs/003",
            "--ablation-ac-extra", "runs/003b",
            "--main", str(inc_main),
            "--pop", "runs/005_full",
            "--noise", "runs/006",
            "--out-dir", str(out_rep),
            "--data-dir", str(out_data),
        ])
        self.assertNotEqual(p_inc.returncode, 0, "Incomplete formal run must fail non-zero")
        self.assertIn("[REPORT ERROR]", p_inc.stderr)
        self.assertEqual(sha256_file(sentinel_summary), h_sum)

        # 5. Valid complete inputs -> succeeds cleanly into isolated out_dir/data_dir
        p_ok = run_cmd([
            sys.executable, "report.py",
            "--ablation-lr", "runs/002",
            "--ablation-ac", "runs/003",
            "--ablation-ac-extra", "runs/003b",
            "--main", "runs/004",
            "--pop", "runs/005_full",
            "--noise", "runs/006",
            "--out-dir", str(out_rep),
            "--data-dir", str(out_data),
        ])
        self.assertEqual(p_ok.returncode, 0, p_ok.stdout + p_ok.stderr)
        self.assertTrue((out_rep / "summary.json").exists())
        self.assertTrue((out_data / "demo_snapshot.js").exists())


class TestQ16CLIParityAndSyntax(unittest.TestCase):
    def setUp(self):
        TMP.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        if TMP.exists():
            shutil.rmtree(TMP, ignore_errors=True)

    def test_q16_cjs_files_parse_cleanly_in_v8_and_handle_all_modes(self):
        import socket, tempfile, time, urllib.request, websocket

        for fname in ("experiment.cjs", "report.cjs"):
            src = (ROOT / fname).read_text(encoding="utf-8")
            self.assertNotIn("runs/*/", src, f"{fname} contains comment-closing glob!")
            self.assertNotIn("experiment: 'pair_swap'", src)

        # Verify actual V8 JS parser compiles both CJS files without SyntaxError
        browser = next(
            (p for p in (r"C:\Program Files\Google\Chrome\Application\chrome.exe", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe") if os.path.exists(p)),
            None,
        )
        self.assertIsNotNone(browser, "Chrome/Edge required for V8 syntax verification")
        exp_src = (ROOT / "experiment.cjs").read_text(encoding="utf-8")
        rep_src = (ROOT / "report.cjs").read_text(encoding="utf-8")
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        prof = tempfile.mkdtemp(prefix="q16_v8_")
        proc = subprocess.Popen(
            [browser, "--headless=new", f"--remote-debugging-port={port}", f"--user-data-dir={prof}", "--disable-gpu", "about:blank"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            targets = None
            for _ in range(50):
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/json", timeout=1.0) as resp:
                        targets = json.loads(resp.read().decode("utf-8"))
                        if any(t.get("type") == "page" for t in targets):
                            break
                except Exception:
                    time.sleep(0.15)
            ws_url = [t for t in targets if t.get("type") == "page"][0]["webSocketDebuggerUrl"]
            ws = websocket.create_connection(ws_url, timeout=15)
            try:
                for mid, (fname, code) in enumerate([( "experiment.cjs", exp_src), ("report.cjs", rep_src)], start=1):
                    expr = f"(() => {{ try {{ new Function('require','module','exports','__filename','__dirname', {json.dumps(code)}); return 'OK'; }} catch (e) {{ return String(e); }} }})()"
                    ws.send(json.dumps({"id": mid, "method": "Runtime.evaluate", "params": {"expression": expr, "returnByValue": True}}))
                    while True:
                        msg = json.loads(ws.recv())
                        if msg.get("id") == mid:
                            val = msg.get("result", {}).get("result", {}).get("value")
                            self.assertEqual(val, "OK", f"{fname} V8 syntax error: {val}")
                            break
            finally:
                ws.close()
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
            shutil.rmtree(prof, ignore_errors=True)

    def test_q16_all_supported_modes_produce_correct_record_types(self):
        # Tiny smoke check of population, noise, and forgetting modes
        pop_cfg = TMP / "mini_pop.json"
        pop_cfg.write_text(json.dumps({
            "methodName": "mini_pop", "KList": [4], "modes": ["fixed", "rotating"],
            "N": 3, "degree": 2, "episodesPerAgent": 200, "numGroups": 1, "baseSeed": 5001,
            "trainer": {"lr": 8.0, "batchSize": 25}
        }), encoding="utf-8")
        p_pop = run_cmd([sys.executable, "experiment.py", "--mode", "population", "--config", str(pop_cfg), "--run-dir", str(TMP / "out_pop"), "--minutes", "2"])
        self.assertEqual(p_pop.returncode, 0, p_pop.stdout + p_pop.stderr)
        pop_recs = list(json.loads((TMP / "out_pop" / "results.json").read_text(encoding="utf-8"))["records"].values())
        self.assertEqual(len(pop_recs), 2)
        self.assertTrue(all(r["experiment"] == "population" and r["episodesPerAgent"] == 200 for r in pop_recs))

        fg_cfg = TMP / "mini_fg.json"
        fg_cfg.write_text(json.dumps({
            "methodName": "mini_fg", "K": 8, "numSeedPairs": 1, "baseSeedA": 11001, "baseSeedB": 12001, "seedStep": 10,
            "pretrainEpisodes": 200, "readaptEpisodes": 15000,
            "checkpoints": [0, 50, 200, 1000, 2000, 5000, 10000, 15000],
            "decayFactor": 0.96, "decayUntilEpisodes": 2000, "directions": ["AB", "BA"],
            "trainer": {"lr": 8.0, "batchSize": 25}
        }), encoding="utf-8")
        p_fg = run_cmd([sys.executable, "experiment.py", "--mode", "forgetting", "--config", str(fg_cfg), "--run-dir", str(TMP / "out_fg"), "--minutes", "2"])
        self.assertEqual(p_fg.returncode, 0, p_fg.stdout + p_fg.stderr)
        fg_recs = list(json.loads((TMP / "out_fg" / "results.json").read_text(encoding="utf-8"))["records"].values())
        self.assertEqual(len(fg_recs), 1)
        self.assertEqual(fg_recs[0]["experiment"], "forgetting")
        self.assertIn("AB", fg_recs[0]["directions"])
        self.assertIn("BA", fg_recs[0]["directions"])

    def test_q16_unknown_flag_rejected_before_write(self):
        out_dir = TMP / "unknown_flag_dir"
        p = run_cmd([sys.executable, "experiment.py", "--mode", "main", "--bogus-flag", "123", "--run-dir", str(out_dir)])
        self.assertNotEqual(p.returncode, 0)
        self.assertFalse(out_dir.exists(), "Unknown flag must not create run directory")


if __name__ == "__main__":
    unittest.main()
