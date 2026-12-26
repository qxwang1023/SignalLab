"""Check new team seeds, streams and historical pilot overlaps before fitting."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from bilateral_design import DIRS, PHASES, PROTOCOL, ROOT, initial_state, seed_row, stream
from study_archive import digest, read

TEAM_KEYS = {"seed", "seedA", "seedB", "seedC", "teamASeed", "teamBSeed",
             "popASeed", "popBSeed", "seedPop1", "seedPop2", "seedS", "seedR"}
OLD_PILOT = [(61001, 62001), (61011, 62011)]
TAGS = ("sender-init", "receiver-init", "train")


def old_seeds() -> tuple[set, set, set, list]:
    seen, legacy_dir, legacy_init = set(), set(), set()
    overlaps = []
    # The history includes alternate names e.g. 003b and 005_full.
    for folder in sorted((ROOT / "runs").iterdir()):
        if not folder.name[:3].isdigit() or int(folder.name[:3]) > 45:
            continue
        if not (folder / "results.json").exists():
            continue
        doc = json.loads((folder / "results.json").read_bytes())
        if folder.name == "007":
            # Early AB-only diagnostic. The seeds were only recorded in
            # scripts/analyze_readapt_inertia.py, not in its original JSON.
            rows = [{"seedA": 1001 + 10*i, "seedB": 2001 + 10*i} for i in range(doc["nPairs"])]
        else:
            rows = doc["records"]
        for r in rows.values() if isinstance(rows, dict) else rows:
            for k in TEAM_KEYS:
                if type(r.get(k)) is int:
                    seen.add(r[k])
            a, b = r.get("seedA"), r.get("seedB")
            if type(a) is int and type(b) is int:
                if (a, b) in OLD_PILOT:
                    overlaps.append([folder.name, r["pairIndex"], a, b])
                for d, seed in (("AB", 31 * a + b), ("BA", 31 * b + a)):
                    legacy_dir.add(seed)
                    for prefix in ("v070", "y11", "y12", "y12b", "y13", "y13b", "y14a"):
                        legacy_init.add(initial_state(seed, f"{prefix}-{d}"))
            for k in ("dirSeed", "directionSeed", "readaptSeed"):
                if type(r.get(k)) is int:
                    legacy_dir.add(r[k])
            for direction in r.get("directions", {}).values() if isinstance(r.get("directions"), dict) else ():
                if isinstance(direction, dict) and type(direction.get("dirSeed")) is int:
                    legacy_dir.add(direction["dirSeed"])
    for start, count in ((35001, 20), (36001, 20), (49001, 4), (50001, 4),
                         (61001, 2), (62001, 2), (93001, 20), (94001, 20)):
        seen.update(start + 10 * i for i in range(count))
    for s in seen:
        for name in "ABC":
            for tag in TAGS:
                legacy_init.add(initial_state(s, f"{name}-{tag}"))
    return seen, legacy_dir, legacy_init, overlaps


def sensitivity() -> dict:
    data = read(ROOT / "runs/036/results.json")
    rows = list(data["records"].values())
    fresh = [r for r in rows if (r["seedA"], r["seedB"]) not in OLD_PILOT]
    if len(rows) != 20 or len(fresh) != 18:
        raise ValueError("Unexpected pilot split in 036")
    results = {}
    for reg, vals in rows[0]["regimes"].items():
        results[reg] = {}
        for arm in vals["directions"]["AB"]:
            def score(sample, metric):
                return mean(r["regimes"][reg]["directions"][d][arm][metric] for r in sample for d in DIRS)
            results[reg][arm] = {
                metric: {"published20": score(rows, metric), "withoutPilot18": score(fresh, metric)}
                for metric in ("N", "S", "R", "W")
            }
    return results


def audit() -> dict:
    old, old_dir, old_init, overlap = old_seeds()
    seeds, dirs, states = set(), set(), set()
    schedule = {}
    def reserve(value, ongoing, previous, name):
        if value in previous or value in ongoing:
            raise ValueError(f"{name} collision at {value}")
        ongoing.add(value)
    sizes = {"pilot": PROTOCOL["seeds"]["pilotPairs"]}
    sizes.update({block: b["n"] for block, b in PROTOCOL["blocks"].items()})
    for block, n in sizes.items():
        schedule[block] = {"n": n, "first": seed_row(block, 0), "last": seed_row(block, n - 1)}
        for i in range(n):
            row = seed_row(block, i)
            for team, seed in row.items():
                reserve(seed, seeds, old, "team")
                for t in TAGS:
                    reserve(initial_state(seed, f"{team}-{t}"), states, old_init, "training state")
            for direction in DIRS:
                seed, _ = stream(row, direction)
                reserve(seed, dirs, old_dir, "direction")
                for phase in PHASES:
                    reserve(initial_state(*stream(row, direction, phase)), states, old_init, "stream")
    return {"protocol": digest(PROTOCOL), "schedule": schedule, "newTeamSeeds": len(seeds),
            "newDirectionSeeds": len(dirs), "newInitialStatesIncludingReserved": len(states),
            "historicalAndReservedTeamSeeds": len(old), "historicalAndReservedInitialStates": len(old_init),
            "newCollisions": 0, "earlierPilotOverlap": overlap, "sensitivity036": sensitivity(),
            "scope": "All planned streams vs recorded historical seeds, A/B/C init/train and common v0.7 swap tags. Legacy auxiliary substreams without recorded states are not exhaustively recoverable."}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    results = audit()
    print({k: v for k, v in results.items() if k not in {"schedule", "sensitivity036", "scope"}})
    if args.out:
        with args.out.open("x", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
