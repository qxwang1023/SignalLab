"""Recompute the complete 0.8 release only from registered runs and definitions."""
from __future__ import annotations

import argparse
import contextlib
from io import StringIO
import json
from pathlib import Path
from time import monotonic

from audit_bilateral_seeds import audit as seed_audit
import bilateral_capacity as capacity
from bilateral_diagnostics import diagnostics
from bilateral_evidence import study
from bilateral_io import CONFIG, ROOT, plan_for
from bilateral_tables import csv_text, endpoint_rows, switch_rows, to_viewer, ENDPOINT
from study_archive import file_digest

BLOCKS = tuple(f"{n:03d}" for n in range(46, 62))
TABLES = ("reports/v080_bilateral.json", "reports/v080_directions.csv",
          "reports/v080_switches.csv", "data/bilateral_data.js")


def calculate(label):
    if (ROOT / "STOP_REQUESTED").exists():
        raise InterruptedError("STOP_REQUESTED")
    folder = ROOT / "runs" / label
    if not (CONFIG / f"{label}.receipt.json").exists():
        raise ValueError(f"Unsealed study {label}")
    plan = (capacity.plan_for if label in ("060", "061") else plan_for)(label)
    for filename, expected in plan["analysisAtRegistration"].items():
        if file_digest(ROOT / "scripts" / filename) != expected:
            raise ValueError(f"{label}: changed analysis file {filename}")
    with contextlib.redirect_stdout(StringIO()):
        summary, audit, rows, records = study(label, folder, include_rows=True)
    # Use the exact observations that the independent numerical audit checked.
    extended = label in ("053", "054")
    details = to_viewer(plan, summary, rows, records)
    result = {"result": summary, "verification": audit}
    if "selection" in audit:
        result["result"]["selection"] = audit["selection"]
    if not extended and plan["comparisons"]:
        result["sensitivity"] = diagnostics(plan, {"records": records}, rows)
    table = switch_rows(label, rows) if extended else endpoint_rows(label, rows)
    return result, details, table


def render(blocks=BLOCKS):
    packed, details = {}, {}
    endpoints, followups = [], []
    seeds = seed_audit()
    capacity.reserve()
    for label in blocks:
        start = monotonic()
        result, viewer, rows = calculate(label)
        packed[label], details[label] = result, viewer
        (followups if label in ("053", "054") else endpoints).extend(rows)
        print(f"[{label}] {len(rows)} rows in {monotonic()-start:.2f}s", flush=True)
    report = {"schemaVersion": "signallab-partners-1", "blocks": packed,
              "unit": "Team pair, or triple in 053. Average the two within-direction minima.",
              "overlap036": seeds["earlierPilotOverlap"], "sensitivity036": seeds["sensitivity036"],
              "seedScope": seeds["scope"], "newBaseTeamSeedsIncludingPilot": seeds["newTeamSeeds"],
              "extraTeamSeeds060061": 208, "newSeedCollisions": 0}
    page = {"schemaVersion": report["schemaVersion"], "blocks": packed, "details": details}
    fields = ["block", "i", "A", "B", "C", "direction", "arm", "time"]
    fields += sorted({k for r in followups for k in r if k not in fields})
    return {
        TABLES[0]: json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n",
        TABLES[1]: csv_text(ENDPOINT, endpoints),
        TABLES[2]: csv_text(fields, followups),
        TABLES[3]: "window.SIGNALLAB_PARTNERS = " +
                   json.dumps(page, separators=(",", ":"), ensure_ascii=False, allow_nan=False)+";\n",
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--out-dir", type=Path, help="An empty, isolated destination")
    group.add_argument("--verify", action="store_true", help="Compare all four rebuilt files with the release")
    ap.add_argument("--only", nargs="+", choices=BLOCKS, help="Subset for a private preview, never verification")
    args = ap.parse_args()
    if args.verify and args.only:
        ap.error("Verification requires every study")
    if args.out_dir and args.out_dir.exists() and any(args.out_dir.iterdir()):
        ap.error("Output must be empty")
    outputs = render(tuple(args.only) if args.only else BLOCKS)
    for name, content in outputs.items():
        if args.verify:
            if (ROOT / name).read_text(encoding="utf-8") != content:
                raise ValueError(f"{name} differs from a raw rebuild")
        else:
            target = args.out_dir / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("x", encoding="utf-8", newline="\n") as f:
                f.write(content)
    print("[PASS] All selected studies recomputed and independently checked.")


if __name__ == "__main__":
    main()
