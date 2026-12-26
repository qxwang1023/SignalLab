"""Guard the 133 historical artifacts and measure the current study footprint.

Normal verification is portable across CRLF and LF for declared text. A
locally captured baseline may additionally check exact checkout bytes.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from study_archive import file_digest, read

ROOT = Path(__file__).resolve().parents[1]
LEDGER = "d711dffaaad12241b03ee85dd57e4551924f0911ee083846214393ca8aed68e8"


def verify_history(root, raw_path=None):
    path = root / "configs/v080_history.json"
    if file_digest(path) != LEDGER:
        raise ValueError("Historical reference changed")
    portable = read(path)
    raw = read(raw_path) if raw_path else {}
    if len(portable) != 133 or raw_path and set(portable) != set(raw):
        raise ValueError("Historical file list changed")
    for rel, expected in portable.items():
        p = root / rel
        if p.suffix not in (".zip", ".md", ".json", ".csv", ".txt"):
            raise ValueError(f"Missing file type policy for {rel}")
        if p.suffix == ".zip" or raw_path:
            sha = hashlib.sha256(p.read_bytes()).hexdigest()
            if raw_path and sha != raw[rel]["sha256"]:
                raise ValueError(f"Historical bytes changed in {rel}")
        if (sha if p.suffix == ".zip" else file_digest(p)) != expected:
            raise ValueError(f"Historical content changed in {rel}")
    return len(portable)


def measure(root):
    parts = {
        "runs": [root / "runs" / f"{i:03d}" for i in range(46,73)],
        "archive": [root / "versions/008"],
        "reports": [*root.glob("reports/v080*"), *root.glob("reports/charts/v080*"),
                    root / "data/bilateral_data.js", root / "data/returns_data.js", root / "data/selective_data.js",
                    root / "data/deployment_data.js", *root.glob("assets/*v080*")],
        "definitions": [*root.glob("configs/v080*"), root / "configs/protocol_v080.md"]
    }
    return {key: sum(p.stat().st_size for path in paths
                     for p in (path.rglob("*") if path.is_dir() else [path]) if p.is_file())
            for key, paths in parts.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, help="Additional original checkout byte ledger")
    args = ap.parse_args()
    count = verify_history(ROOT, args.raw)
    parts = measure(ROOT)
    total = sum(parts.values())
    print("Historical records:", count, "raw + portable" if args.raw else "portable")
    print(f"New artifacts: {total/1e6:.3f} MB / 250 MB, by category in bytes", parts)
    if total >= 250_000_000:
        raise SystemExit("Footprint at or above limit")
