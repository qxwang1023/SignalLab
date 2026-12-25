"""
Verify all 77 read-only historical files (runs/001-023 incl. 003b, 005_full & versions/001-006)
remain byte-for-byte identical to the baseline snapshot in `.handoff/night-006/historical_hashes.json`,
and verify total new experiment artifact size (< 250 MB).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def sha_raw_lf(p: Path) -> tuple[str, str]:
    raw = p.read_bytes()
    return (
        hashlib.sha256(raw).hexdigest(),
        hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest(),
    )


def main() -> int:
    h_path = ROOT / ".handoff" / "night-006" / "historical_hashes.json"
    if not h_path.exists():
        print(f"[ERROR] Missing baseline hash ledger: {h_path}", file=sys.stderr)
        return 2
    baseline = json.loads(h_path.read_text(encoding="utf-8"))
    files = baseline.get("files", baseline)

    mismatches = []
    checked = 0
    for rel, info in sorted(files.items()):
        p = ROOT / rel
        if not p.exists():
            mismatches.append(f"MISSING: {rel}")
            continue
        raw_h, lf_h = sha_raw_lf(p)
        exp_raw = (info.get("sha256") or info.get("rawSha256")) if isinstance(info, dict) else info
        exp_lf = info.get("lfSha256") if isinstance(info, dict) else None
        if raw_h != exp_raw or (exp_lf is not None and lf_h != exp_lf):
            mismatches.append(f"CHANGED: {rel} raw={raw_h[:12]}!={exp_raw[:12]}")
        checked += 1

    # Measure new experiment artifacts (runs/024+ & versions/007+)
    new_bytes = 0
    new_runs = []
    for sub in sorted((ROOT / "runs").iterdir()):
        if sub.is_dir() and sub.name.isdigit() and int(sub.name) >= 24:
            sb = sum(f.stat().st_size for f in sub.rglob("*") if f.is_file())
            new_bytes += sb
            new_runs.append((sub.name, round(sb / (1024 * 1024), 2)))
    v7 = ROOT / "versions" / "007"
    if v7.exists():
        new_bytes += sum(f.stat().st_size for f in v7.rglob("*") if f.is_file())
    new_mb = new_bytes / (1024 * 1024)

    if mismatches:
        print(f"[FAIL] Historical integrity violated ({len(mismatches)} mismatches):", file=sys.stderr)
        for m in mismatches[:20]:
            print("  -", m, file=sys.stderr)
        return 1
    if new_mb >= 250.0:
        print(f"[FAIL] New artifacts {new_mb:.2f} MB exceed 250 MB budget!", file=sys.stderr)
        return 1

    print(f"[PASS] Historical integrity: {checked}/{checked} files byte-for-byte untouched.")
    print(f"[PASS] New artifact footprint: {new_mb:.2f} MB / 250.0 MB limit | runs={new_runs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
