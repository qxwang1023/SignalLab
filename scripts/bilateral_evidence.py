"""Verify a complete study before sealing its row hashes or choosing any method."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import analyze_bilateral as primary
import bilateral_io as store
from bilateral_design import ROOT
from study_archive import digest, read
from verify_bilateral import verify


def crosscheck_selection(plan, result):
    scores = result["steps"]["5000"]
    best = scores["N10"]
    keys = []
    qualified = []
    by_arm = {e["arm"]: e for e in result["selection"]["all"]}
    for i, a in enumerate(plan["candidates"]):
        s = scores[a]
        eligible = (s["W"] >= best["W"] + .015 and s["N"] >= best["N"] - .0075 and
                    s["lowDirections"] <= best["lowDirections"] and s["anyLowPairs"] <= best["anyLowPairs"])
        if by_arm[a]["eligible"] is not eligible:
            raise ValueError("Screen status disagrees with the underlying metrics")
        bits = sum(item["bitsIfPacked"] for item in plan["memory"][a].values())
        key = (not eligible, -s["W"], s["lowDirections"], -s["N"], bits, i, a)
        keys.append(key)
        if eligible:
            qualified.append(key)
    if [item[-1] for item in sorted(keys)] != [r["arm"] for r in result["selection"]["all"]]:
        raise ValueError("Candidate ranking changed")
    if result["selection"]["winner"] != (min(qualified)[-1] if qualified else None):
        raise ValueError("Incorrect selected arm")


def write_new(path, obj):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def study(block, folder, *, seal=False, out=None, include_rows=False):
    if block in ("060", "061"):
        from bilateral_capacity import plan_for
        plan = plan_for(block)
    else:
        plan = store.plan_for(block)
    if seal and folder.resolve() != (ROOT / "runs" / block).resolve():
        raise ValueError("Cannot promote a replay")
    if block in ("053", "054"):
        from analyze_switches import analyze
        from verify_switches import verify as verify_switch
        summary, rows = analyze(plan, folder)
        check = verify_switch(plan, folder, summary, rows)
    else:
        summary, rows = primary.analyze(plan, folder)
        check = verify(plan, folder, summary, rows)
    if plan["candidates"]:
        crosscheck_selection(plan, summary)
    records = store.load(folder, plan)["records"]
    if block in ("055", "056", "057"):
        from verify_conventions import verify_probes
        check["probes"] = verify_probes(plan, records)
    hashes = [r["sha256"] for r in records]
    receipt = store.CONFIG / f"{block}.receipt.json"
    selection = store.CONFIG / f"{block}.selection.json"
    attest = {"plan": digest(plan), "rows": hashes, "summary": digest(summary)}
    if seal:
        if receipt.exists() or selection.exists():
            raise ValueError("Study already sealed")
        if (ROOT / "STOP_REQUESTED").exists():
            raise InterruptedError("STOP_REQUESTED")
        date = datetime.now(timezone.utc).isoformat(timespec="seconds")
        write_new(receipt, {"checkedUtc": date, **attest})
        if plan["candidates"]:
            write_new(selection, {"checkedUtc": date, "plan": attest["plan"],
                                  "summary": attest["summary"], "selection": summary["selection"]})
    if receipt.exists():
        registered = read(receipt)
        for k, val in attest.items():
            if registered[k] != val:
                raise ValueError(f"Mismatch with registered {k} for {block}")
        if plan["candidates"]:
            lock = read(selection)
            if (lock["plan"] != attest["plan"] or lock["summary"] != attest["summary"]
                    or digest(lock["selection"]) != digest(summary["selection"])):
                raise ValueError("Selection no longer follows from the archived inputs")
    if block in ("055", "058", "060"):
        if block == "055":
            from register_conventions import select as choose
            lock = store.CONFIG / "055.convention.json"
        elif block == "058":
            from bilateral_acceleration import choose
            lock = store.CONFIG / "058.acceleration.json"
        else:
            from bilateral_capacity import choose
            lock = store.CONFIG / "060.capacity.json"
        selected = choose(plan, summary)
        content = {"plan": digest(plan), "summary": digest(summary), "selection": selected}
        if seal:
            write_new(lock, content)
        if not lock.is_file() or digest(read(lock)) != digest(content):
            raise ValueError(f"{block} screen ranking changed")
        check["selection"] = selected
        print("Selected", block, selected["winner"])
    if block == "059":
        from bilateral_acceleration import decision
        check["acceleration"] = decision(plan, summary)
        print("Early reward follow-up", check["acceleration"])
    if out:
        write_new(out, {"result": summary, "audit": check})
    if block in ("053", "054"):
        last = "5000" if block == "053" else "3"
        for name, results in summary["steps"][last].items():
            print(name, " ".join(f"{key}={value*100:.2f}" for key,value in results.items() if isinstance(value,float)))
    else:
        primary.describe(summary)
    print("Verified", check.get("checkpoints", check.get("directionalRows")), "points,", check["compared"], "values. Max error",
          check["maxAbsDifference"])
    if include_rows:
        return summary, check, rows, records
    return summary, check


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("block")
    ap.add_argument("--run-dir", type=Path)
    ap.add_argument("--seal", action="store_true", help="Create an immutable receipt at first completion")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    study(a.block, a.run_dir or ROOT / "runs" / a.block, seal=a.seal, out=a.out)
