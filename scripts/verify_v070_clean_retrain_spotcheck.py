"""
SignalLab v0.7.0 Clean-Room Bit-Exact Re-Training Spot-Check across all Major v0.7.0 Runs.

Independently re-trains pair 0 from scratch into an isolated temporary directory using each study's
archived config & runner (runs/024, 025, 026, 027, 028, 029, 030, 041, 043) and asserts exact
bit-for-bit numerical equality (max|diff| == 0.0) on all checkpoints/metrics against the saved runs/NNN/results.json.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent


def max_numeric_diff(a: Any, b: Any, path: str = "") -> tuple[float, str]:
    if type(a) is not type(b):
        raise ValueError(f"Type mismatch at {path}")
    if isinstance(a, bool) or isinstance(b, bool):
        assert a == b, f"Bool mismatch at {path}: {a} != {b}"
        return 0.0, ""
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if not (math.isfinite(a) and math.isfinite(b)):
            raise ValueError(f"Non-finite value at {path}")
        d = abs(a - b)
        return d, (path if d > 0 else "")
    if isinstance(a, dict) and isinstance(b, dict):
        mx, mp = 0.0, ""
        if a.keys() != b.keys():
            raise ValueError(f"Key mismatch at {path}: {sorted(a.keys() ^ b.keys())}")
        for k in sorted(a):
            if k in ("elapsedSeconds", "createdAt", "updatedAt"):
                continue
            d, p = max_numeric_diff(a[k], b[k], f"{path}.{k}")
            if d > mx:
                mx, mp = d, p
        return mx, mp
    if isinstance(a, list) and isinstance(b, list):
        assert len(a) == len(b), f"List length mismatch at {path}: {len(a)} != {len(b)}"
        mx, mp = 0.0, ""
        for i, (u, v) in enumerate(zip(a, b)):
            d, p = max_numeric_diff(u, v, f"{path}[{i}]")
            if d > mx:
                mx, mp = d, p
        return mx, mp
    assert a == b, f"Value mismatch at {path}: {a!r} != {b!r}"
    return 0.0, ""


def main() -> int:
    if not __debug__:
        raise RuntimeError("Run this check without -O")
    tmp_base = ROOT / ".tmp"
    tmp_base.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="v070_retrain_", dir=str(tmp_base)))
    results_summary = []
    try:
        checks = [
            ("runs/024", [sys.executable, "-u", "scripts/run_v070_study.py", "--config", "configs/v070_block1_p50_confirm.json", "--run-dir", str(tmp / "r024"), "--max-pairs", "1"]),
            ("runs/025", [sys.executable, "-u", "scripts/run_v070_study.py", "--config", "configs/v070_block2_bilateral_screen.json", "--run-dir", str(tmp / "r025"), "--max-pairs", "1"]),
            ("runs/026", [sys.executable, "-u", "scripts/run_v070_study.py", "--config", "configs/v070_block3_challenger_confirm.json", "--run-dir", str(tmp / "r026"), "--max-pairs", "1"]),
            ("runs/027", [sys.executable, "-u", "scripts/run_v070_block4_return_switch.py", "--part", "return_probe_and_bilateral", "--run-dir", str(tmp / "r027"), "--max-pairs", "1"]),
            ("runs/028", [sys.executable, "-u", "scripts/run_v070_block4_return_switch.py", "--part", "three_cycle", "--run-dir", str(tmp / "r028"), "--max-pairs", "1"]),
            ("runs/029", [sys.executable, "-u", "scripts/run_v070_study.py", "--config", "configs/v070_block5_k4.json", "--run-dir", str(tmp / "r029"), "--max-pairs", "1"]),
            ("runs/030", [sys.executable, "-u", "scripts/run_v070_study.py", "--config", "configs/v070_block6_noise02.json", "--run-dir", str(tmp / "r030"), "--max-pairs", "1"]),
        ]
        # Also test pair 0 of runs/041 and runs/043 directly via one-pair config copies (exact same seeds & arms!)
        for run_rel, cfg_rel, runner_rel in (
            ("runs/041", "configs/v070_y12b_local_norm_confirm.json", "scripts/run_y12b_confirm_local_norm.py"),
            ("runs/043", "configs/v070_y13b_norm1000_lr10_confirm.json", "scripts/run_y13b_confirm.py"),
        ):
            c_doc = json.loads((ROOT / cfg_rel).read_text(encoding="utf-8"))
            c_doc["numSeedPairs"] = 1
            c_tmp = tmp / f"cfg_{Path(run_rel).name}.json"
            c_tmp.write_text(json.dumps(c_doc), encoding="utf-8")
            checks.append((run_rel, [sys.executable, "-u", runner_rel, "--config", str(c_tmp), "--run-dir", str(tmp / f"r{Path(run_rel).name}")]))

        for run_rel, cmd in checks:
            out_dir = Path(cmd[cmd.index("--run-dir") + 1])
            proc = subprocess.run(cmd, cwd=str(ROOT), text=True, capture_output=True)
            assert proc.returncode == 0, f"Clean retrain failed for {run_rel}:\n{proc.stdout}\n{proc.stderr}"

            saved = json.loads((ROOT / run_rel / "results.json").read_text(encoding="utf-8"))
            fresh = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
            s_p0 = next(v for v in saved["records"].values() if v["pairIndex"] == 0)
            f_p0 = next(v for v in fresh["records"].values() if v["pairIndex"] == 0)
            mx, mp = max_numeric_diff(s_p0, f_p0)
            assert mx == 0.0, f"{run_rel} pair 0 retrain diff {mx} at {mp}!"
            results_summary.append({"run": run_rel, "pairIndex": 0, "seedA": s_p0["seedA"], "seedB": s_p0["seedB"], "maxAbsDiff": mx, "exactBitMatch": True})
            print(f"  [PASS] {run_rel} pair=00 ({s_p0['seedA']}/{s_p0['seedB']}) clean retrain max|diff|={mx:.3e}")

        out_doc = {
            "schemaVersion": "v070-clean-retrain-spotcheck-v1",
            "runsVerified": len(results_summary),
            "allBitExact": all(r["exactBitMatch"] for r in results_summary),
            "checks": results_summary,
        }
        out_p = ROOT / "reports" / "v070_clean_retrain_spotcheck.json"
        out_p.write_text(json.dumps(out_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        print(f"[DONE] All {len(results_summary)}/{len(results_summary)} v0.7.0 major runs verified bit-exact (max|diff|=0.000e+00) -> {out_p}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
