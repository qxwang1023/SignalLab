"""
SignalLab v0.8.0 Master Acceptance & Verification Runner.

Runs all automated verification checks sequentially (single compute stream, no concurrency),
including earlier checks and the following 0.8 studies:
- Twenty-seven partner studies, reconstructed CSVs, browser evidence and unannounced returns
- Joint validation, perturbation tests, paired archives and local replay controls
- Environment check (incl. thorough Node.js runtime search)
- Chrome V8 JS unit tests + Python parity
- Python core unit tests (incl. Q35 exact finite-diff gradient & noise RMS invariants)
- Q14/Q15/Q16, Q21/Q22/Q23, Q28/Q29 (R1-R5), Q37/Q38 (N1-N4, R1/R4), and Q46/Q47 regression tests
- Isolated STOP_REQUESTED & resume tests
- Q14 240-entry audit + cross-engine parity
- Q26 runs/009 raw recomputation + true empty-dir mini retrain + stdlib Student-t check
- Q34/Q35, Q43, and Q49 independent non-reporter recomputations under `python -S` (stdlib only, read-only)
- Extension B4 leave-one-pair-out sensitivity, noisy RNG alignment audit, and multi-K adversarial matrix
- Extension X4 adversarial 6-fault injection, blank-slate clean-room rebuild & alternate-code-path audit
- Q50-Q53 independent stdlib verifiers (Blocks I-VI), Y5 external reader & edge audit, Y12b/Y13b n=40 verifiers, v0.7.0 integrity suite, and 133-file historical hash audit
- Q48/Q53 real-browser QA v0.7.0 (desktop 1440x900 + touch mobile 390x844, p=0 & p=0.875 ZH/EN, 12/12 fault-injection meta-checks, v0.7.0 Bilateral & Switching Explorer)
- Q54 paired 4-env archive restore & rebuild on latest archive (and historical v007/v006/v005/v004/v003) + 5 negative checks (incl. 1-number CSV tamper)
- Real Node.js CLI dispatch across all 9 modes with content inspection (when `node` is found; explicitly marked NOT_EXECUTED when absent)

Any failed mandatory check exits non-zero; skipped/missing-environment checks are NEVER counted as PASS.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from verify_version_restore import verify_mode_output_content


def latest_version_name() -> str:
    v_root = ROOT / "versions"
    nums = sorted(int(d.name) for d in v_root.iterdir() if d.is_dir() and d.name.isdigit())
    return f"{nums[-1]:03d}" if nums else "005"


def run_step(name: str, cmd: list[str], timeout_sec: int = 360, env_extra: dict[str, str] | None = None) -> dict:
    t0 = time.perf_counter()
    print(f"\n--- [{name}] {' '.join(cmd)} ---")
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(ROOT),
            env=env,
            text=True,
            capture_output=True,
            timeout=timeout_sec,
        )
        elapsed = round(time.perf_counter() - t0, 2)
        out_tail = (proc.stdout or "").strip().splitlines()[-14:]
        err_tail = (proc.stderr or "").strip().splitlines()[-14:]
        for line in out_tail:
            print(f"  {line}")
        if proc.returncode != 0:
            for line in err_tail:
                print(f"  [stderr] {line}")
        status = "PASS" if proc.returncode == 0 else "FAIL"
        print(f"==> [{status}] {name} ({elapsed:.2f}s, exit={proc.returncode})")
        return {
            "name": name,
            "command": cmd,
            "status": status,
            "exitCode": proc.returncode,
            "elapsedSeconds": elapsed,
            "stdoutTail": out_tail,
            "stderrTail": err_tail,
        }
    except subprocess.TimeoutExpired:
        elapsed = round(time.perf_counter() - t0, 2)
        print(f"==> [FAIL] {name} (TIMEOUT after {elapsed:.2f}s)")
        return {
            "name": name,
            "command": cmd,
            "status": "FAIL",
            "exitCode": 124,
            "elapsedSeconds": elapsed,
            "stdoutTail": [],
            "stderrTail": [f"Timed out after {timeout_sec}s"],
        }


def find_node_executable() -> str | None:
    found = shutil.which("node")
    if found:
        return found
    if os.name == "nt":
        candidates = []
        for env_k in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA", "APPDATA", "USERPROFILE", "PROGRAMDATA"):
            base = os.environ.get(env_k)
            if not base:
                continue
            bp = Path(base)
            candidates.extend([
                bp / "nodejs" / "node.exe",
                bp / "Programs" / "nodejs" / "node.exe",
                bp / "scoop" / "shims" / "node.exe",
                bp / "scoop" / "apps" / "nodejs" / "current" / "node.exe",
                bp / "scoop" / "apps" / "nodejs-lts" / "current" / "node.exe",
                bp / ".volta" / "bin" / "node.exe",
                bp / "chocolatey" / "bin" / "node.exe",
            ])
            for glob_pat in ("nvm/*/node.exe", "fnm/node-versions/*/installation/node.exe", "fnm_multishells/*/node.exe"):
                candidates.extend(sorted(bp.glob(glob_pat), reverse=True))
        for cand in candidates:
            if cand.exists() and cand.is_file():
                try:
                    r = subprocess.run([str(cand), "--version"], capture_output=True, text=True, timeout=10)
                    if r.returncode == 0 and r.stdout.strip().startswith("v"):
                        return str(cand)
                except Exception:
                    continue
    return None


def run_real_node_dispatch_suite(node_bin: str, py_exe: str) -> dict:
    """When Node.js is installed, verify real Node dispatch across ALL 9 modes with output content inspection, exit 2 guards, and complete report parity."""
    t0 = time.perf_counter()
    name = "Node.js Real CLI Dispatch (all 9 modes + content checks + exit 2 + complete report parity)"
    print(f"\n--- [{name}] ---")
    env = os.environ.copy()
    env["SIGNALLAB_PYTHON"] = py_exe
    tmp_base = ROOT / ".tmp"
    tmp_base.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="node_dispatch_", dir=str(tmp_base)))
    try:
        # 1. Unknown flags, invalid modes & empty report flags must exit 2 before writing
        for bad_cmd in (
            [node_bin, "experiment.cjs", "--bad-flag"],
            [node_bin, "experiment.cjs", "--mode", "bogus"],
            [node_bin, "report.cjs", "--bad-flag"],
            [node_bin, "report.cjs", "--forgetting="],
            [node_bin, "report.cjs", "--forgetting-factorial", "   "],
        ):
            p_bad = subprocess.run(bad_cmd, cwd=str(ROOT), env=env, text=True, capture_output=True)
            assert p_bad.returncode == 2, f"Expected exit 2 on {bad_cmd}, got {p_bad.returncode}"

        # 2. Mini configs across ALL 8 experiment modes via node experiment.cjs -> Python delegation + content verification
        base_tr = {"lr": 8.0, "batchSize": 25}
        mode_cfgs = [
            ("smoke", "pair_swap", 1, {"methodName": "nsmk", "episodesPerTeam": 50, "readaptEpisodes": 0, "readaptCheckpoints": [], "trainCheckpoints": [0, 50], "mcEvalEpisodes": 20, "KList": [8], "numSeedPairs": 1, "baseSeedA": 9701, "baseSeedB": 9801, "seedStep": 10, "trainer": base_tr}),
            ("main", "pair_swap", 1, {"methodName": "nmain", "episodesPerTeam": 50, "readaptEpisodes": 50, "readaptCheckpoints": [0, 50], "trainCheckpoints": [0, 50], "mcEvalEpisodes": 20, "KList": [8], "numSeedPairs": 1, "baseSeedA": 9701, "baseSeedB": 9801, "seedStep": 10, "trainer": base_tr}),
            ("ablation", "ablation", 1, {"episodesPerTeam": 50, "trainCheckpoints": [0, 50], "mcEvalEpisodes": 20, "KList": [8], "numSeedPairs": 1, "baseSeedA": 9701, "baseSeedB": 9801, "seedStep": 10, "variants": [{"name": "v1", "trainer": base_tr}]}),
            ("population", "population", 1, {"methodName": "npop", "KList": [4], "modes": ["fixed"], "N": 3, "degree": 2, "episodesPerAgent": 50, "numGroups": 1, "baseSeed": 9901, "trainer": base_tr}),
            ("noise", "noise", 1, {"methodName": "nnoise", "KList": [4], "noiseLevels": [0.0], "episodesPerTeam": 50, "numSeedPairs": 1, "baseSeedA": 9701, "baseSeedB": 9801, "seedStep": 10, "trainer": base_tr}),
            ("forgetting", "forgetting", 1, {"methodName": "nfg", "K": 8, "numSeedPairs": 1, "baseSeedA": 9701, "baseSeedB": 9801, "seedStep": 10, "pretrainEpisodes": 50, "readaptEpisodes": 15000, "checkpoints": [0, 5000, 15000], "decayFactor": 0.96, "decayUntilEpisodes": 2000, "directions": ["AB", "BA"], "trainer": base_tr}),
            ("forgetting_factorial", "forgetting_factorial", 1, {"methodName": "nff", "K": 8, "numSeedPairs": 1, "baseSeedA": 9701, "baseSeedB": 9801, "seedStep": 10, "pretrainEpisodes": 50, "readaptEpisodes": 15000, "checkpoints": [0, 5000, 15000], "decayFactor": 0.96, "decayUntilEpisodes": 2000, "directions": ["AB", "BA"], "trainer": base_tr}),
            ("forgetting_mechanisms", "forgetting_mechanisms", 1, {"methodName": "nfm", "K": 8, "numSeedPairs": 1, "baseSeedA": 9701, "baseSeedB": 9801, "seedStep": 10, "pretrainEpisodes": 50, "readaptEpisodes": 5000, "checkpoints": [0, 2000, 5000], "extraControlCheckpoints": [], "arms": ["A", "B", "E"], "decayFactor": 0.96, "decayUntilEpisodes": 2000, "delayEpisodes": 2000, "directions": ["AB", "BA"], "rngTagPrefix": "nfm", "trainer": base_tr}),
            ("retention_study", "retention_study", 1, {"methodName": "nret", "protocolVersion": "v0.6.0-node-test", "K": 8, "numSeedPairs": 1, "baseSeedA": 9701, "baseSeedB": 9801, "seedStep": 10, "pretrainEpisodes": 50, "readaptEpisodes": 200, "checkpoints": [0, 50, 200], "decayFactor": 0.96, "decayUntilEpisodes": 100, "arms": ["A", "E", "UL_S"], "directions": ["AB", "BA"], "rngTagPrefix": "nret", "trainer": base_tr}),
        ]
        for m_name, exp_type, exp_cnt, m_cfg in mode_cfgs:
            cfg_p = tmp_dir / f"node_{m_name}.json"
            cfg_p.write_text(json.dumps(m_cfg), encoding="utf-8")
            run_p = tmp_dir / f"run_{m_name}"
            p_m = subprocess.run(
                [node_bin, "experiment.cjs", "--mode", m_name, "--config", str(cfg_p), "--run-dir", str(run_p), "--minutes", "2"],
                cwd=str(ROOT), env=env, text=True, capture_output=True,
            )
            assert p_m.returncode == 0, f"node experiment.cjs --mode {m_name} failed: {p_m.stderr}"
            verify_mode_output_content(run_p, m_name, exp_type, exp_cnt)

        # 3. Default node report.cjs vs python report.py parity across all generated files (LF-normalized)
        n_out, n_data = tmp_dir / "n_reports", tmp_dir / "n_data"
        p_out, p_data = tmp_dir / "p_reports", tmp_dir / "p_data"
        p_rep_n = subprocess.run([node_bin, "report.cjs", "--out-dir", str(n_out), "--data-dir", str(n_data)], cwd=str(ROOT), env=env, text=True, capture_output=True)
        assert p_rep_n.returncode == 0, f"node report.cjs failed: {p_rep_n.stderr}"
        p_rep_p = subprocess.run([py_exe, "-u", "report.py", "--out-dir", str(p_out), "--data-dir", str(p_data)], cwd=str(ROOT), env=env, text=True, capture_output=True)
        assert p_rep_p.returncode == 0, f"python report.py failed: {p_rep_p.stderr}"

        # Two empty sections would also compare equal. Require the full study content.
        for target in (p_out, n_out):
            rendered = json.loads((target / "summary.json").read_text(encoding="utf-8"))
            assert rendered["v070BilateralStudies"]["exploratory"]["y13b_norm1000Lr10Confirm"]["byArmAt5000"]
            assert (target / "charts/v070_y11_y13_discovery.svg").exists()
            assert len(rendered["v080PartnerStudies"]["studies"]) == 27
            assert rendered["v080PartnerStudies"]["primary"]["n"] == 120
            for rel in ["v080_bilateral.json", "v080_returns.json", "v080_directions.csv", "v080_switches.csv",
                        "v080_returns.csv","v080_deployment.json","v080_deployment.csv","v080_compact.csv", "v080_selective.json","v080_selective.csv", "charts/v080_partner_tradeoff.svg", "charts/v080_partner_tradeoff_en.svg"]:
                assert (target / rel).stat().st_size > 1000
        for target in (p_data, n_data):
            assert (target / "bilateral_data.js").stat().st_size > 1000
            assert (target / "returns_data.js").stat().st_size > 1000
            assert (target / "selective_data.js").stat().st_size > 1000
            assert (target / "deployment_data.js").stat().st_size > 1000
        for base_n, base_p in ((n_out, p_out), (n_data, p_data)):
            files_n = sorted(f.relative_to(base_n).as_posix() for f in base_n.rglob("*") if f.is_file())
            files_p = sorted(f.relative_to(base_p).as_posix() for f in base_p.rglob("*") if f.is_file())
            assert files_n == files_p, f"File lists differ: node={files_n} vs py={files_p}"
            for rel in files_n:
                tn = (base_n / rel).read_text(encoding="utf-8").replace("\r\n", "\n")
                tp = (base_p / rel).read_text(encoding="utf-8").replace("\r\n", "\n")
                assert tn == tp, f"Node vs Python report content mismatch on {rel}"

        elapsed = round(time.perf_counter() - t0, 2)
        print(f"==> [PASS] {name} ({elapsed:.2f}s)")
        return {"name": name, "command": [node_bin, "experiment.cjs", "report.cjs"], "status": "PASS", "exitCode": 0, "elapsedSeconds": elapsed}
    except Exception as exc:
        elapsed = round(time.perf_counter() - t0, 2)
        print(f"==> [FAIL] {name}: {exc}")
        return {"name": name, "command": [node_bin, "experiment.cjs", "report.cjs"], "status": "FAIL", "exitCode": 1, "elapsedSeconds": elapsed, "stderrTail": [str(exc)]}
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="SignalLab v0.8.0 Master Acceptance Runner")
    parser.add_argument("--with-screenshots", action="store_true", help="Refresh UI screenshots during browser QA")
    parser.add_argument("--archive-ver", type=str, default=None, help="Archive version to restore-verify (default: latest under versions/)")
    parser.add_argument("--json-out", type=str, default=None, help="Optional path to write machine-readable summary")
    args = parser.parse_args()

    py = sys.executable
    ver = args.archive_ver or latest_version_name()
    steps: list[dict] = []

    mandatory = [
        ("Environment Check", [py, "-u", "scripts/check_env.py"], 120),
        ("Chrome V8 JS Unit Tests + Python Parity", [py, "-u", "scripts/run_browser_tests.py"], 360),
        ("Python Core Unit Tests (incl. Q35 Gradient & Noise RMS)", [py, "-u", "-m", "unittest", "tests/test_core.py"], 240),
        ("Q14/Q15/Q16 Regression Tests", [py, "-u", "-m", "unittest", "tests/test_regressions_q14_q15_q16.py"], 600),
        ("Q21/Q22/Q23 Regression Tests", [py, "-u", "-m", "unittest", "tests/test_regressions_q21_q22_q23.py"], 900),
        ("Q28/Q29 Regression Tests (R1-R5)", [py, "-u", "-m", "unittest", "tests/test_regressions_q28_q29.py"], 1080),
        ("Q37/Q38 Regression Tests (N1-N4, R1/R4)", [py, "-u", "-m", "unittest", "tests/test_regressions_q37_q38.py"], 900),
        ("Q46/Q47 Regression Tests (017/018 Tamper, Manifest, ProbeEpisodes, Report Contradictions)", [py, "-u", "-m", "unittest", "tests/test_regressions_q46_q47.py"], 900),
        ("Isolated STOP_REQUESTED & Resume Tests", [py, "-u", "scripts/test_stop_and_resume.py"], 240),
        ("Q14 Full 60-Pair & Cross-Engine Parity", [py, "-u", "scripts/verify_q14_full.py"], 360),
        ("Q26 runs/009 Recompute + Empty-Dir Retrain + Stdlib t Check", [py, "-u", "scripts/verify_repro_integrity.py"], 360),
        ("Q34/Q35 Independent Non-Reporter Recompute (python -S)", [py, "-S", "scripts/verify_q34_q35_independent.py"], 240),
        ("Q43 Independent Non-Reporter Confirmation Recompute (python -S)", [py, "-S", "scripts/verify_q43_confirmation_independent.py"], 240),
        ("Q49 Independent v0.6.0 Audit (python -S, Read-Only)", [py, "-S", "scripts/verify_q49_v060_rebuild.py"], 240),
        ("Extension B4 Leave-One-Pair-Out + 015 RNG Audit + Adversarial Matrix", [py, "-u", "scripts/run_b4_sensitivity_and_adversarial.py"], 360),
        ("Extension X4 Adversarial 6-Fault + Clean-Room Rebuild + Alternate-Path Audit", [py, "-u", "scripts/run_x4_adversarial_audit.py"], 1500),
    ]
    if (ROOT / "runs/024/results.json").exists():
        mandatory.append(("Q50 Block I Independent Verifier (python -S, Read-Only)", [py, "-S", "scripts/verify_q50_block1_independent.py"], 240))
    if (ROOT / "runs/025/results.json").exists():
        mandatory.append(("Q51 Block II Screening Verifier (python -S, Read-Only)", [py, "-S", "scripts/analyze_q51_block2_screen.py"], 240))
    if (ROOT / "runs/026/results.json").exists():
        mandatory.append(("Q51 Block III Confirmation Verifier (python -S, Read-Only)", [py, "-S", "scripts/verify_q51_block3_independent.py"], 240))
    if (ROOT / "runs/027/results.json").exists() and (ROOT / "runs/028/results.json").exists():
        mandatory.append(("Q52 Block IV Return & 3-Cycle Verifier (python -S, Read-Only)", [py, "-S", "scripts/verify_q52_block4_independent.py"], 240))
    if (ROOT / "runs/029/results.json").exists() and (ROOT / "runs/030/results.json").exists():
        mandatory.append(("Q53 Blocks V-VI Boundaries Verifier (python -S, Read-Only)", [py, "-S", "scripts/verify_q53_boundaries_independent.py"], 240))
    mandatory.append(("Cold Rebuild of 24 Studies, 3 CSVs and Real Y5 Browser Roundtrip",
                      [py, "-u", "scripts/rebuild_v070_studies.py"], 480))
    if (ROOT / "runs/041/results.json").exists():
        mandatory.append(("Y12b n=40 Unseen Confirmation Verifier (python -S, Read-Only)", [py, "-S", "scripts/verify_y12b_confirm_independent.py"], 240))
    if (ROOT / "runs/043/results.json").exists():
        mandatory.append(("Y13b n=40 Fair-Matched Confirmation Verifier (python -S, Read-Only)", [py, "-S", "scripts/verify_y13b_confirm_independent.py"], 240))
    mandatory.append(("Frozen study identity, CLI resume, derived reports and counterexamples",
                      [py, "-S", "-m", "unittest", "tests/test_archive_boundaries.py","tests/test_retrain_v070.py"], 480))
    if (ROOT / "tests/test_v070_integrity.py").exists():
        mandatory.append(("v0.7.0 Studies Integrity, Tamper-Rejection, Zero-Collision & SVG Regression Suite", [py, "-u", "-m", "unittest", "tests/test_v070_integrity.py"], 480))
    mandatory.extend([
        ("133 Historical Inputs and Archive Footprint", [py, "-S", "scripts/verify_historical_hashes.py"], 120),
        ("Partner Learner, Switching, Memory, Noise and Selection Tests",
         [py, "-S", "-m", "unittest", "tests/test_bilateral_training.py","tests/test_bilateral_verification.py",
          "tests/test_switches.py","tests/test_conventions.py","tests/test_returns.py","tests/test_selective.py","tests/test_calibration.py",
          "tests/test_deployment.py","tests/test_compact.py"], 360),
        ("Partner Publication Tamper and Cold Output Tests",
         [py, "-S", "-m", "unittest", "tests/test_partner_release.py","tests/test_partner_docs.py","tests/test_replay_effects.py"], 300),
        ("Raw Reconstruction of 16 Partner Studies",
         [py, "-S", "-u", "scripts/build_bilateral_release.py","--verify"], 450),
        ("Independent Actions and Rewards for 5 Return Studies and Calibration 070",
         [py, "-S", "-u", "scripts/build_returns.py","--verify"], 400),
        ("Independent Selective Deployment Readout Rebuild",
         [py, "-S", "-u", "scripts/build_selective.py","--verify"], 280),
        ("071–072 Deployment and Compact Probe Reconstruction",
         [py, "-S", "-u", "scripts/build_deployment.py","--verify"], 600),
        ("Partner Page, Offline Localization, Replay Discrepancy and Error Tests",
         [py, "-u", "scripts/qa_partners.py"] + (["--screenshots"] if args.with_screenshots else []), 480),
        ("Unannounced Returns, Bilingual Timeline and Controls",
         [py, "-u", "scripts/qa_returns.py"] + (["--screenshots"] if args.with_screenshots else []), 240),
    ])
    mandatory.extend([
        (
            "Q48/Q53 Real Browser QA v0.7.0 (Desktop + Touch Mobile + 12 Fault Meta-Checks + v0.7.0 Explorer)",
            [py, "-u", "scripts/qa_browser_v070.py"] + ([] if args.with_screenshots else ["--no-screenshots"]),
            900,
        ),
        (
            f"Paired Archive Restore & Rebuild (versions/{ver})",
            [py, "-u", "scripts/verify_version_restore.py", ver, "--test-line-endings"],
            # Four fresh restores (including available Git exports), with four builders in each.
            3600 if ver.isdigit() and int(ver)>=8 else 1200,
        ),
    ])
    if ver != "007" and (ROOT / "versions/007/manifest.json").exists():
        mandatory.append(
            ("Historical Paired Archive Restore (versions/007)", [py, "-u", "scripts/verify_version_restore.py", "007", "--test-line-endings"], 1000)
        )
    if ver != "006" and (ROOT / "versions/006/manifest.json").exists():
        mandatory.append(
            ("Q54 Historical Paired Archive Restore (versions/006)", [py, "-u", "scripts/verify_version_restore.py", "006", "--test-line-endings"], 900)
        )
    if ver != "005" and (ROOT / "versions/005/manifest.json").exists():
        mandatory.append(
            ("Q45 Historical Paired Archive Restore (versions/005)", [py, "-u", "scripts/verify_version_restore.py", "005", "--test-line-endings"], 900)
        )
    if ver != "004" and (ROOT / "versions/004/manifest.json").exists():
        mandatory.append(
            ("Q45 Historical Paired Archive Restore (versions/004)", [py, "-u", "scripts/verify_version_restore.py", "004", "--test-line-endings"], 900)
        )
    if ver != "003" and (ROOT / "versions/003/manifest.json").exists():
        mandatory.append(
            ("Q45 Historical Paired Archive Restore (versions/003)", [py, "-u", "scripts/verify_version_restore.py", "003", "--test-line-endings"], 900)
        )

    for name, cmd, timeout in mandatory:
        if (ROOT / "STOP_REQUESTED").exists():
            print("STOP_REQUESTED. Verification paused.")
            return 2
        steps.append(run_step(name, cmd, timeout))

    # Optional Node.js CLI checks — NEVER reported as PASS if node is unavailable!
    node_bin = find_node_executable()
    if node_bin:
        steps.append(run_step("Node.js CLI Syntax (experiment.cjs)", [node_bin, "--check", "experiment.cjs"], 30))
        steps.append(run_step("Node.js CLI Syntax (report.cjs)", [node_bin, "--check", "report.cjs"], 30))
        steps.append(run_step("Node.js Core Tests (core.test.cjs)", [node_bin, "--test", "tests/core.test.cjs"], 60))
        steps.append(run_step("Node.js Partner Replay", [node_bin, "--test", "--test-concurrency=1", "tests/bilateral.test.cjs","tests/recall.test.cjs","tests/deployment.test.cjs","tests/compact.test.cjs"], 180))
        steps.append(run_real_node_dispatch_suite(node_bin, py))
    else:
        for label, cmd_desc in [
            ("Node.js CLI Syntax (experiment.cjs)", "node --check experiment.cjs"),
            ("Node.js CLI Syntax (report.cjs)", "node --check report.cjs"),
            ("Node.js Core Tests (core.test.cjs)", "node --test tests/core.test.cjs"),
            ("Node.js Partner Replay", "node --test --test-concurrency=1 tests/bilateral.test.cjs tests/recall.test.cjs tests/deployment.test.cjs tests/compact.test.cjs"),
            ("Node.js Real CLI Dispatch (all 9 modes + content checks + default report)", "node experiment.cjs & node report.cjs"),
        ]:
            steps.append(
                {
                    "name": label,
                    "command": [cmd_desc],
                    "status": "NOT_EXECUTED",
                    "exitCode": None,
                    "elapsedSeconds": 0.0,
                    "reason": "Node.js executable unavailable. Browser tests are reported separately.",
                }
            )

    passed = [s for s in steps if s["status"] == "PASS"]
    failed = [s for s in steps if s["status"] == "FAIL"]
    not_exec = [s for s in steps if s["status"] == "NOT_EXECUTED"]

    print("\n================ SignalLab Master Acceptance Summary ================")
    for s in steps:
        note = f" ({s['elapsedSeconds']:.1f}s)" if s["status"] != "NOT_EXECUTED" else f" — {s.get('reason', '')}"
        print(f"  [{s['status']:12s}] {s['name']}{note}")
    print(f"Totals: PASS={len(passed)}, FAIL={len(failed)}, NOT_EXECUTED={len(not_exec)}")

    summary = {
        "generatedAt": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "archiveVerified": ver,
        "passed": len(passed),
        "failed": len(failed),
        "notExecuted": len(not_exec),
        "steps": steps,
    }
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
