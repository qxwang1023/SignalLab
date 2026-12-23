"""
SignalLab v0.4.0 Master Acceptance & Verification Runner (Q20).

Runs all automated verification checks sequentially (single compute stream, no concurrency),
explicitly distinguishes PASS / FAIL / NOT_EXECUTED (never counting skipped checks as passed),
and exits non-zero if any check fails.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_step(name: str, cmd: list[str], timeout_sec: int = 300) -> dict:
    t0 = time.perf_counter()
    print(f"\n--- [{name}] {' '.join(cmd)} ---")
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(ROOT),
            text=True,
            capture_output=True,
            timeout=timeout_sec,
        )
        elapsed = round(time.perf_counter() - t0, 2)
        out_tail = (proc.stdout or "").strip().splitlines()[-12:]
        err_tail = (proc.stderr or "").strip().splitlines()[-12:]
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


def main() -> int:
    parser = argparse.ArgumentParser(description="SignalLab v0.4.0 Master Acceptance Runner")
    parser.add_argument("--with-screenshots", action="store_true", help="Refresh UI screenshots during browser QA")
    parser.add_argument("--json-out", type=str, default=None, help="Optional path to write machine-readable summary")
    args = parser.parse_args()

    py = sys.executable
    steps: list[dict] = []

    mandatory = [
        ("Environment Check", [py, "-u", "scripts/check_env.py"], 60),
        ("Chrome V8 JS Unit Tests + Python Parity", [py, "-u", "scripts/run_browser_tests.py"], 180),
        ("Python Core Unit Tests", [py, "-u", "-m", "unittest", "tests/test_core.py"], 120),
        ("Q14/Q15/Q16 Regression Tests", [py, "-u", "-m", "unittest", "tests/test_regressions_q14_q15_q16.py"], 180),
        ("STOP_REQUESTED & Resume Tests", [py, "-u", "scripts/test_stop_and_resume.py"], 120),
        ("Q14 Full 60-Pair & Cross-Engine Parity", [py, "-u", "scripts/verify_q14_full.py"], 180),
        (
            "Q17/Q18 Real Browser QA (file:// + 127.0.0.1 HTTP Worker + Mobile)",
            [py, "-u", "scripts/qa_browser_v04.py"] + ([] if args.with_screenshots else ["--no-screenshots"]),
            240,
        ),
    ]

    for name, cmd, timeout in mandatory:
        steps.append(run_step(name, cmd, timeout))

    # Optional Node.js CLI checks — NEVER reported as PASS if node is unavailable!
    node_bin = shutil.which("node")
    if node_bin:
        steps.append(run_step("Node.js CLI Syntax (experiment.cjs)", [node_bin, "--check", "experiment.cjs"], 30))
        steps.append(run_step("Node.js CLI Syntax (report.cjs)", [node_bin, "--check", "report.cjs"], 30))
        steps.append(run_step("Node.js Core Tests (core.test.cjs)", [node_bin, "--test", "tests/core.test.cjs"], 60))
    else:
        for label, cmd_desc in [
            ("Node.js CLI Syntax (experiment.cjs)", "node --check experiment.cjs"),
            ("Node.js CLI Syntax (report.cjs)", "node --check report.cjs"),
            ("Node.js Core Tests (core.test.cjs)", "node --test tests/core.test.cjs"),
        ]:
            steps.append(
                {
                    "name": label,
                    "command": [cmd_desc],
                    "status": "NOT_EXECUTED",
                    "exitCode": None,
                    "elapsedSeconds": 0.0,
                    "reason": "node not installed in current PATH (JS syntax & unit tests executed in Chrome V8 instead)",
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
