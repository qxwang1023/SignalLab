"""Independent K=4 extension. Original 046–059 protocol identifiers stay unchanged."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

from audit_bilateral_seeds import old_seeds, TAGS
from bilateral_design import PROTOCOL, ROOT, DIRS, PHASES, initial_state, stream, seed_row, trainer
import bilateral_io as io
from bilateral_methods import CONTROLS, Method
from register_bilateral import register
from run_bilateral import execute
from study_archive import read, digest, file_digest

SEEDS = {"060": (210001, 24), "061": (215001, 80)}


def reserve():
    seen, directions, states, _ = old_seeds()
    def add(items, v):
        if v in items:
            raise ValueError(f"Additional seed collision: {v}")
        items.add(v)
    def check(row):
        for team, value in row.items():
            add(seen, value)
            for suffix in TAGS:
                add(states, initial_state(value, f"{team}-{suffix}"))
        for d in DIRS:
            add(directions, stream(row, d)[0])
            for phase in PHASES:
                add(states, initial_state(*stream(row, d, phase)))
    for block, n in [("pilot", PROTOCOL["seeds"]["pilotPairs"])] + [(b, p["n"]) for b,p in PROTOCOL["blocks"].items()]:
        for i in range(n):
            check(seed_row(block, i))
    for block in SEEDS:
        for row in samples(block):
            check(row)
    print("Reserved 104 new pairs, 208 team seeds, 208 directional seeds. No conflicts.")


def samples(block):
    start, n = SEEDS[block]
    return [{"A": start + 10*i, "B": start + 2000 + 10*i} for i in range(n)]


def methods():
    keep = Method(**read(io.CONFIG / "049.json")["methods"]["Keep65"])
    core = {**{k: CONTROLS[k] for k in ("UL10", "P10", "N10")}, "Keep65": keep}
    local = replace(keep, radiusS="self", radiusR="self", equalize=False)
    small = replace(keep, radiusS=7.5, radiusR=7.5)
    bare = replace(local, floor=0., strength=0., guardUntil=0)
    grid = {
        "K4Fixed": replace(small, equalize=False),
        "K4Reset": small,
        "K4Reset45": replace(small, floor=.45),
        "K4ResetFree": replace(small, floor=0., strength=0., guardUntil=0),
        "K4Own": local,
        "K4Own45": replace(local, floor=.45),
        "K4Own55": replace(local, floor=.55),
        "K4Own75": replace(local, floor=.75),
        "K4OnlyColumns": bare,
        "K4SoftColumns": replace(local, balance=.08),
        "K4NoColumns": replace(local, balance=0., balanceUntil=0),
        "K4Light45": replace(local, floor=.45, balance=0., balanceUntil=0),
        "K4Short": replace(local, until=500, guardUntil=750, balanceUntil=750),
        "K4Receiver": replace(small, radiusR=7.8, radiusS=7.2, equalize=False),
        "K4Sender": replace(small, radiusR=7.2, radiusS=7.8, equalize=False),
        "K4Fast": replace(local, earlyLR=14., earlyUntil=1000),
    }
    return core, grid


def choose(plan, report):
    stats = report["steps"]["5000"]
    ref = stats["N10"]
    ranking = []
    for i, arm in enumerate(plan["details"]["screen"]):
        a = stats[arm]
        ok = {"N": a["N"] - ref["N"] >= -.005, "W": a["W"] - ref["W"] >= .015,
              "directions": a["lowDirections"] <= ref["lowDirections"],
              "pairs": a["anyLowPairs"] <= ref["anyLowPairs"]}
        bits = sum(m["bitsIfPacked"] for m in plan["memory"][arm].values())
        ranking.append(dict(arm=arm, order=i, tests=ok, eligible=all(ok.values()), bits=bits))
    ranking.sort(key=lambda r: (not r["eligible"], -stats[r["arm"]]["W"], stats[r["arm"]]["lowDirections"],
                                -stats[r["arm"]]["N"], r["bits"], r["order"]))
    return {"all": ranking, "winner": next((r["arm"] for r in ranking if r["eligible"]), None)}


def construct(block):
    arms, screen = methods()
    prior = {"boundary052": digest(read(io.CONFIG / "052.receipt.json"))}
    candidate, pairs = None, []
    if block == "060":
        arms.update(screen)
    else:
        lock = read(io.CONFIG / "060.capacity.json")
        if digest(read(io.CONFIG / "060.json")) != lock["plan"]:
            raise ValueError("Incorrect K=4 lock")
        prior["selection060"] = digest(lock)
        candidate = lock["selection"]["winner"] or "N10"
        if candidate != "N10":
            arms[candidate] = screen[candidate]
            pairs.append([candidate, "N10", "matchedGate"])
        pairs.extend([[candidate, "Keep65", "matchedGate"], [candidate, "P10", "matchedGate"],
                      [candidate, "UL10", "unilateralGate"]])
    return {"block": block, "schema": io.FORMAT, "protocol": digest(PROTOCOL),
            "purpose": "capacity-screen" if block == "060" else "capacity-followup",
            "n": SEEDS[block][1], "config": trainer("052"), "seeds": samples(block),
            "pretrain": 15000, "steps": PROTOCOL["defaultCheckpoints"], "directions": list(DIRS),
            "sourceSha256": {**io.sources(block), "bilateral_capacity.py": file_digest(Path(__file__))},
            "analysisAtRegistration": {name: file_digest(ROOT / "scripts" / name)
                                       for name in ("analyze_bilateral.py", "verify_bilateral.py")},
            "prior": prior, "details": {"screen": list(screen) if block == "060" else [],
                                         "protocolHash": file_digest(io.CONFIG / "capacity.md")},
            "arms": list(arms), "candidate": candidate, "candidates": [], "comparisons": pairs,
            "methods": {key: asdict(v) for key,v in arms.items()},
            "memory": {key: {role: v.storage(role, 4) for role in ("sender", "receiver")} for key,v in arms.items()}}


def plan_for(block):
    plan = read(io.CONFIG / f"{block}.json")
    if digest({k:v for k,v in plan.items() if k != "registeredUtc"}) != digest(construct(block)):
        raise ValueError("K=4 protocol changed")
    return plan


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("block", choices=list(SEEDS))
    ap.add_argument("--register", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--run-dir", type=Path)
    ap.add_argument("--seconds", type=int, default=120)
    args = ap.parse_args()
    if args.register:
        reserve()
        register({**construct(args.block), "registeredUtc": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    else:
        path = (args.run_dir or ROOT / "runs" / args.block).resolve()
        if (path.is_relative_to(ROOT / "versions") or
                (path.is_relative_to(ROOT / "runs") and path != ROOT / "runs" / args.block)):
            ap.error("Cannot override a historical study")
        execute(path, plan_for(args.block), resume=args.resume, seconds=args.seconds)
