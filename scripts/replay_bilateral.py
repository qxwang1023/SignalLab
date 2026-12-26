"""Deterministic, single-process rerun of frozen partner studies, starting from seeds.

A receipt covers every logit, PRNG state, cumulative hit count and initial team.
Only one freshly trained row is held in memory. This tests training replay on
the original numerical runtime. Other runtimes can recompute saved scores with
build_bilateral_release.py even when their floating-point trajectories diverge.
"""
from __future__ import annotations

import argparse
import platform
from pathlib import Path
from time import monotonic

from bilateral_capacity import plan_for as capacity_plan
from bilateral_io import CONFIG, ROOT, load, plan_for, save
from run_bilateral import run_pair
from study_archive import digest, read

BLOCKS = tuple(f"{n:03d}" for n in range(46, 62))


def plan_and_receipt(block):
    plan = (capacity_plan if block in ("060", "061") else plan_for)(block)
    receipt = read(CONFIG / f"{block}.receipt.json")
    if receipt["plan"] != digest(plan) or len(receipt["rows"]) != plan["n"]:
        raise ValueError(f"Invalid replay reference for {block}")
    return plan, receipt


def replay(blocks, path, *, resume=False, batch_seconds=100, limit=None):
    if not 0 < batch_seconds <= 145 or limit is not None and limit < 1:
        raise ValueError("Invalid time or sample limit")
    if not blocks or len(set(blocks)) != len(blocks) or not set(blocks) <= set(BLOCKS):
        raise ValueError("Select distinct official studies")
    path = path.resolve()
    if any(path.is_relative_to((ROOT / p).resolve()) for p in ("versions", "runs", "configs")):
        raise ValueError("Do not place a replay log in an evidence directory")
    if path.exists() != resume:
        raise ValueError("Use a fresh log, or specify --resume for your existing log")
    stop = ROOT / "STOP_REQUESTED"
    if stop.exists():
        raise InterruptedError("STOP_REQUESTED")
    plans = {b: plan_and_receipt(b) for b in blocks}
    labels = [(b, i, sha) for b, (plan, proof) in plans.items() for i, sha in enumerate(proof["rows"])]
    header = dict(format="partner-replay-1", python=platform.python_version(),
                  blocks=list(blocks), receipts=[digest(proof) for _, proof in plans.values()])
    if resume:
        prior = read(path)
        if set(prior) != set(header) | {"checked"} or any(prior[k] != v for k,v in header.items()):
            raise ValueError("Resume context changed")
        done = prior["checked"]
        if not isinstance(done, list) or done != [list(t) for t in labels[:len(done)]]:
            raise ValueError("Invalid previous replay checks")
    else:
        done = []
    # Check archived rows independently of progress, including on resume.
    for b, (plan, proof) in plans.items():
        if stop.exists():
            raise InterruptedError("STOP_REQUESTED")
        if [r["sha256"] for r in load(ROOT / "runs" / b, plan)["records"]] != proof["rows"]:
            raise ValueError(f"Stored data differs from receipt for {b}")
    start, count = monotonic(), len(done)
    total = len(labels)
    while len(done) < total:
        if stop.exists():
            raise InterruptedError("STOP_REQUESTED")
        began = monotonic()
        prev = len(done)
        b = labels[prev][0]
        while len(done) < total and labels[len(done)][0] == b:
            if stop.exists():
                raise InterruptedError("STOP_REQUESTED")
            _, i, expected = labels[len(done)]
            row = run_pair(plans[b][0], i)
            if row.pop("sha256") != expected or digest(row) != expected:
                raise ValueError(f"First differing row in {b} at zero-based index {i}")
            done.append([b, i, expected])
            save(path, {**header, "checked": done})
            if stop.exists():
                raise InterruptedError("STOP_REQUESTED after saving a complete row")
            if limit is not None and len(done) - count >= limit or monotonic()-began >= batch_seconds:
                break
        print(f"{b} +{len(done)-prev} in {monotonic()-began:.1f}s · {len(done)}/{total}", flush=True)
        if stop.exists():
            raise InterruptedError("STOP_REQUESTED")
        if limit is not None and len(done) - count >= limit:
            break
    print(f"{'COMPLETE' if len(done)==total else 'PARTIAL'} {len(done)}/{total}, "
          f"{len(done)-count} newly checked in {monotonic()-start:.1f}s")
    return len(done)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New JSON progress file")
    parser.add_argument("--blocks", nargs="+", choices=BLOCKS, default=BLOCKS)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--batch-seconds", type=int, default=100)
    parser.add_argument("--limit", type=int, help="Stop cleanly after this many new rows")
    args = parser.parse_args()
    replay(args.blocks, args.out, resume=args.resume, batch_seconds=args.batch_seconds, limit=args.limit)
