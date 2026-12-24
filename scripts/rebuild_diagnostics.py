"""
Unified Blank-Slate Diagnostic Rebuild Command (N4 / Q38).

Rebuilds ALL derived gradient and audit diagnostics strictly from raw read-only runs/
inputs without reusing any pre-existing reports/*.json artifacts:
  - reports/run010_gradient_and_tails.json (from runs/010)
  - reports/run011_gradient_diagnostics.json (from runs/011)
  - reports/run015_gradient_diagnostics.json (from runs/015)
  - reports/b4_sensitivity_and_audit.json (from runs/011 + runs/015 + adversarial matrix)

Exits non-zero immediately if any required input directory or file is missing.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import gradient_diagnostics as gd
import run_b4_sensitivity_and_adversarial as b4


def resolve_path(p: str) -> Path:
    pp = Path(p)
    return pp if pp.is_absolute() else (ROOT / pp)


def main() -> int:
    parser = argparse.ArgumentParser(description="Rebuild all SignalLab derived diagnostics from blank slate")
    parser.add_argument("--out-dir", type=str, default="reports")
    parser.add_argument("--run010-dir", type=str, default="runs/010")
    parser.add_argument("--run011-dir", type=str, default="runs/011")
    parser.add_argument("--run015-dir", type=str, default="runs/015")
    parser.add_argument("--skip-b4", action="store_true", help="Skip B4 LOPO/adversarial audit JSON")
    args = parser.parse_args()

    out_dir = resolve_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    r10 = resolve_path(args.run010_dir)
    r11 = resolve_path(args.run011_dir)
    r15 = resolve_path(args.run015_dir)
    for lbl, d, req_man in (("runs/010", r10, True), ("runs/011", r11, True), ("runs/015", r15, True)):
        if not (d / "results.json").exists() or (req_man and not (d / "run_manifest.json").exists()):
            print(f"[REBUILD-DIAG ERROR] Missing required input {lbl} at '{d}'", file=sys.stderr)
            return 2

    res010 = gd.run_010_readonly_replay_and_tail_audit(r10)
    (out_dir / "run010_gradient_and_tails.json").write_text(json.dumps(res010, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[REBUILD-DIAG] 1/4 run010_gradient_and_tails.json rebuilt (sha={res010['sourceResultsContentSha256'][:12]})")

    res011 = gd.run_mechanisms_readonly_gradient_diagnostics(r11)
    (out_dir / "run011_gradient_diagnostics.json").write_text(json.dumps(res011, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[REBUILD-DIAG] 2/4 run011_gradient_diagnostics.json rebuilt (sha={res011['sourceResultsContentSha256'][:12]})")

    res015 = gd.run_mechanisms_readonly_gradient_diagnostics(r15)
    (out_dir / "run015_gradient_diagnostics.json").write_text(json.dumps(res015, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[REBUILD-DIAG] 3/4 run015_gradient_diagnostics.json rebuilt (sha={res015['sourceResultsContentSha256'][:12]})")

    if not args.skip_b4:
        b4_out = {
            "lopo011": b4.run_lopo_on_011(),
            "rngAlignment015": b4.run_015_rng_alignment_audit(),
            "adversarialMatrix": b4.run_adversarial_matrix(),
        }
        (out_dir / "b4_sensitivity_and_audit.json").write_text(json.dumps(b4_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[REBUILD-DIAG] 4/4 b4_sensitivity_and_audit.json rebuilt")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
