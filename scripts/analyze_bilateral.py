"""Primary analysis of frozen bilateral studies from lossless raw trajectories.

One unit is one independently seeded team pair. Directional minima precede
the AB/BA average. No evaluation runs inside the training loop.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
from statistics import mean, stdev

from bilateral_design import DIRS, PROTOCOL, ROOT
import bilateral_io as store
import signallab_py as lab

METRICS = ("N", "S", "R", "M", "W", "Ng", "Sg", "Rg", "Wg", "success")
PRIMARY = PROTOCOL["primary"]
CHANCE = PROTOCOL["lowAtOrBelow"]


def score(s, r, s0, r0, noise, hits, ep):
    new = lab.compute_analytical_accuracy(s, r, noise)
    sender = lab.compute_analytical_accuracy(s, r0, noise)
    receiver = lab.compute_analytical_accuracy(s0, r, noise)
    ng = lab.compute_greedy_accuracy(s, r, noise)
    sg = lab.compute_greedy_accuracy(s, r0, noise)
    rg = lab.compute_greedy_accuracy(s0, r, noise)
    return dict(N=new, S=sender, R=receiver, M=(sender + receiver)/2, W=min(sender, receiver),
                Ng=ng, Sg=sg, Rg=rg, Wg=min(sg, rg), success=hits / ep if ep else None)


def unpack(payload, k):
    s, r = store.decode(payload, k)
    return lab.softmax_matrix(s), lab.softmax_matrix(r)


def directions(plan, data):
    k, noise = plan["config"]["K"], plan["config"]["noiseP"]
    for row in data["records"]:
        original = {name: unpack(payload, k) for name, payload in row["originals"].items()}
        for direction in DIRS:
            a, b = direction
            cross = lab.compute_analytical_accuracy(original[a][0], original[b][1], noise)
            initial = lab.compute_greedy_accuracy(original[a][0], original[b][1], noise)
            for arm in plan["arms"]:
                series = row["directions"][direction][arm]
                if plan["block"] in ("055", "056", "057"):
                    series = series["series"]
                for point in series:
                    s, r = unpack(point["logits"], k)
                    v = score(s, r, original[b][0], original[a][1], noise, point["hits"], point["ep"])
                    yield dict(i=row["i"], seedA=row["seeds"]["A"], seedB=row["seeds"]["B"],
                               direction=direction, arm=arm, ep=point["ep"], cross=cross, initial=initial, **v)


def interval(v):
    n = len(v)
    m, sd = mean(v), stdev(v)
    half = PROTOCOL["t975"][str(n)] * sd / math.sqrt(n)
    return dict(mean=m, lo=m-half, hi=m+half, wins=sum(d > 0 for d in v), losses=sum(d < 0 for d in v))


def aggregate(rows, ceiling):
    pairs = []
    for left, right in zip(rows[::2], rows[1::2]):
        if left["i"] != right["i"] or (left["direction"], right["direction"]) != DIRS:
            raise ValueError("Missing or misordered direction")
        pairs.append({m: (left[m]+right[m])/2 for m in METRICS if left[m] is not None})
    names = list(pairs[0])
    low = [[r["i"], r["direction"]] for r in rows if r["W"] <= CHANCE]
    stats = {m: mean(r[m] for r in pairs) for m in names}
    stats.update(lowDirections=len(low), anyLowPairs=len({i for i, d in low}),
                 lowPairMeans=sum(p["W"] <= CHANCE for p in pairs),
                 minW=min(r["W"] for r in rows),
                 minN=min(r["N"] for r in rows),
                 greedyMisses=sum(r["Ng"] < ceiling-1e-10 for r in rows))
    return stats, pairs, low


def contrast(a, b, gate):
    changes = {m: [x[m] - y[m] for x, y in zip(a, b)] for m in a[0]}
    ci = {m: interval(delta) for m, delta in changes.items()}
    tests = {m: ci[m]["lo"] > threshold for m, threshold in gate.items()}
    return {"paired": ci, "thresholds": gate, "passed": tests, "both": all(tests.values())}


def selection(plan, stats):
    limits = PROTOCOL["screen"]
    ref = stats["N10"]
    entries = []
    for order, arm in enumerate(plan["candidates"]):
        a = stats[arm]
        tests = {"N": a["N"] - ref["N"] >= limits["minNDelta"],
                 "W": a["W"] - ref["W"] >= limits["minWDelta"],
                 "pairs": a["anyLowPairs"] - ref["anyLowPairs"] <= limits["maxExtraLowPairs"],
                 "directions": a["lowDirections"] - ref["lowDirections"] <= limits["maxExtraLowDirections"]}
        bits = sum(r["bitsIfPacked"] for r in plan["memory"][arm].values())
        entries.append(dict(arm=arm, order=order, bits=bits, tests=tests, eligible=all(tests.values())))
    entries.sort(key=lambda e: (not e["eligible"], -stats[e["arm"]]["W"],
                                stats[e["arm"]]["lowDirections"], -stats[e["arm"]]["N"],
                                e["bits"], e["order"]))
    return {"all": entries, "winner": next((e["arm"] for e in entries if e["eligible"]), None)}


def summarize(plan, rows):
    k, noise = plan["config"]["K"], plan["config"]["noiseP"]
    ceiling = k * (1-noise) / 8
    groups = {ep: {arm: [] for arm in plan["arms"]} for ep in plan["steps"]}
    for row in rows:
        groups[row["ep"]][row["arm"]].append(row)
    result = {"block": plan["block"], "n": plan["n"], "purpose": plan["purpose"],
              "arms": plan["arms"], "K": k, "noiseP": noise, "ceiling": ceiling,
              "primary": PRIMARY, "steps": {}, "candidate": plan["candidate"]}
    for ep, group in groups.items():
        by_arm, paired, low = {}, {}, {}
        for arm, values in group.items():
            if len(values) != 2 * plan["n"]:
                raise ValueError("Wrong number of directions")
            by_arm[arm], paired[arm], low[arm] = aggregate(values, ceiling)
        result["steps"][str(ep)] = by_arm
        if ep == PRIMARY or ep == plan["steps"][-1]:
            cs = {}
            for cand, ref, rule in plan["comparisons"]:
                c = contrast(paired[cand], paired[ref], PROTOCOL[rule])
                c["riskNoWorse"] = all(by_arm[cand][field] <= by_arm[ref][field]
                                       for field in ("lowDirections", "anyLowPairs", "lowPairMeans"))
                cs[f"{cand}-{ref}"] = c
            result.setdefault("comparisons", {})[str(ep)] = cs
            result.setdefault("low", {})[str(ep)] = low
        if ep == PRIMARY and plan.get("candidates"):
            result["selection"] = selection(plan, by_arm)
        if ep == PRIMARY and plan["block"] == "046":
            result["factorial"] = {
                m: {title: interval([sum(sign * paired[name][i][m] for name, sign in weights.items())
                                     for i in range(plan["n"])])
                    for title, weights in {
                        "projection8": {"N8": 1, "P8": -1}, "projection10": {"N10": 1, "P10": -1},
                        "lrPlain": {"P10": 1, "P8": -1}, "lrProjected": {"N10": 1, "N8": -1},
                        "interaction": {"N10": 1, "P10": -1, "N8": -1, "P8": 1}
                    }.items()} for m in ("N", "W", "M")}
    return result


def analyze(plan: dict, folder: Path):
    if plan["block"] in ("053", "054"):
        raise ValueError("Use switch-specific analysis")
    data = store.load(folder, plan)
    rows = list(directions(plan, data))
    return summarize(plan, rows), rows


def describe(report):
    print(report["block"], report["purpose"], "n =", report["n"])
    for arm, summary in report["steps"][str(PRIMARY)].items():
        values = " ".join(f"{k}={summary[k]*100:5.2f}" for k in ("N", "S", "R", "M", "W", "success"))
        print(f"{arm:16} {values}  low={summary['lowDirections']}  greedy misses={summary['greedyMisses']}")
    for name, c in report["comparisons"][str(PRIMARY)].items():
        v = c["paired"]
        print(name, " ".join(f"{m} {100*v[m]['mean']:+.3f} [{100*v[m]['lo']:.3f},{100*v[m]['hi']:.3f}]"
                            for m in ("N", "W")), c["passed"], "risk", c["riskNoWorse"])
    if report.get("selection"):
        print("Selected:", report["selection"]["winner"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("block")
    ap.add_argument("--run-dir", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    summary, _ = analyze(store.plan_for(args.block), args.run_dir or ROOT / "runs" / args.block)
    describe(summary)
    if args.out:
        if args.out.exists():
            ap.error("Use an unused output path")
        store.save(args.out, summary, pretty=True)
