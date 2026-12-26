"""Independent v0.8 numerical check. No imports of trainer, plots or report statistics.

Re-decode every trajectory, reconstruct the channel from its uniform off-diagonal,
invert the t distribution by angular integration, and check all 5k contrasts.
A second full training run is what tests the attribution of a policy to an arm.
"""
from __future__ import annotations

import argparse
import base64
from functools import lru_cache
from math import atan, cos, exp, fsum, isfinite, pi, sin, sqrt, tan
from pathlib import Path
import struct

from bilateral_io import load, plan_for
from bilateral_design import ROOT
from study_archive import read


def require(condition, message):
    if not condition:
        raise ValueError(message)


@lru_cache(maxsize=16)
def critical(n):
    v = n - 1
    def area(theta):
        power = v - 1
        x, y = sin(theta), cos(theta)
        z = x if power % 2 else theta
        for j in range(2 + power % 2, power + 1, 2):
            z = (x * y**(j - 1) + (j - 1)*z)/j
        return z
    target = 0.95 * area(pi / 2)
    lo, hi = 0, pi / 2
    for _ in range(64):
        mid = (lo + hi)/2
        if area(mid) < target:
            lo = mid
        else:
            hi = mid
    return sqrt(v) * tan((lo + hi)/2)


def ci(values):
    n = len(values)
    avg = fsum(values)/n
    radius = critical(n)*sqrt(fsum((v-avg)**2 for v in values)/(n*(n-1)))
    return avg, avg-radius, avg+radius


def unpack(raw, k):
    stream = base64.b64decode(raw, validate=True)
    half = len(stream)//2
    require(half == 64*k, "Wrong policy width")
    def policy(data, cols):
        b = []
        for row in struct.iter_unpack("<" + "d"*cols, data):
            peak = max(row)
            pos = [exp(t - peak) for t in row]
            denom = fsum(pos)
            b.append([x/denom for x in pos])
        return b
    return policy(stream[:half], k), policy(stream[half:], 8)


def correct(s, r, noise, greedy=False):
    k = len(r)
    # For an arbitrary decoder its column sums need not equal one. The
    # channel's uniform component has accuracy exactly 1/8 after averaging
    # over the eight equally likely target objects.
    if greedy:
        alignment = sum(r[s[i].index(max(s[i]))].index(max(r[s[i].index(max(s[i]))])) == i
                        for i in range(8))/8
    else:
        alignment = fsum(s[i][j]*r[j][i] for i in range(8) for j in range(k))/8
    q = noise*k/(k-1)
    return (1-q)*alignment + q/8


def calculate(active, old_s, old_r, p, ep, hits):
    results = {"success": hits/ep if ep else None}
    s, r = active
    for greedy in (False, True):
        suffix = "g" if greedy else ""
        a = correct(s, old_r, p, greedy)
        b = correct(old_s, r, p, greedy)
        results["N"+suffix] = correct(s, r, p, greedy)
        results["S"+suffix] = a
        results["R"+suffix] = b
        results["W"+suffix] = min(a, b)
        if not greedy:
            results["M"] = (a+b)/2
    return results


def independent_rows(plan, data):
    k, p = plan["config"]["K"], plan["config"]["noiseP"]
    grouped = {step: {a: [] for a in plan["arms"]} for step in plan["steps"]}
    raw_rows = {}
    for row in data["records"]:
        i = row["i"]
        initial = {id_: unpack(raw, k) for id_, raw in row["originals"].items()}
        for d in ("AB", "BA"):
            own_s, original_r = initial[d[0]]
            original_s, own_r = initial[d[1]]
            for a, trajectory in row["directions"][d].items():
                if isinstance(trajectory, dict):
                    trajectory = trajectory["series"]
                for point in trajectory:
                    ep = point["ep"]
                    s, r = unpack(point["logits"], k)
                    if a in ("UL8", "UL10"):
                        require(r == own_r, "Unilateral receiver drifted")
                    stats = calculate((s, r), original_s, original_r, p, ep, point["hits"])
                    require(abs(correct(s, r, (k-1)/k)-0.125) < 2e-15, "Broken channel invariant")
                    grouped[ep][a].append(stats)
                    raw_rows[(i, d, a, ep)] = stats
    return grouped, raw_rows


class Compare:
    def __init__(self):
        self.largest = 0.0
        self.count = 0

    def number(self, actual, expected, name):
        require(type(actual) in (int, float) and isfinite(actual), f"Non-numeric {name}")
        delta = abs(actual - expected)
        self.count += 1
        self.largest = max(self.largest, delta)
        require(delta < 2e-12, f"{name}: {actual} != {expected}")


def verify(plan, folder, report=None, expected_rows=None):
    data = load(folder, plan)
    groups, raw_rows = independent_rows(plan, data)
    n = plan["n"]
    test = Compare()
    if expected_rows is not None:
        require(len(expected_rows) == len(raw_rows), "Different directional counts")
        pending = set(raw_rows)
        for row in expected_rows:
            key = row["i"], row["direction"], row["arm"], row["ep"]
            require(key in pending, f"Duplicate or missing observation {key}")
            pending.remove(key)
            require([row["seedA"], row["seedB"]] == [plan["seeds"][row["i"]][k] for k in "AB"],
                    "Mislabeled seeds")
            for m, v in raw_rows[key].items():
                if v is not None:
                    test.number(row[m], v, (key, m))
                else:
                    require(row[m] is None, "Unexpected pre-training reward")
    if report is not None:
        require(report["n"] == n and report["block"] == plan["block"] and report["arms"] == plan["arms"]
                and report["candidate"] == plan["candidate"] and report["primary"] == 5000, "Mislabeled study")
        require(set(report["steps"]) == {str(ep) for ep in plan["steps"]}, "Missing or extra steps")
        require(set(report["comparisons"]) == {"5000", str(plan["steps"][-1])}, "Unexpected contrast clock")
    checks = {}
    for ep, arms in groups.items():
        paired, risks = {}, {}
        for name, points in arms.items():
            paired[name] = {}
            require(len(points) == 2*n, "Incomplete set of directions")
            for m in points[0]:
                if points[0][m] is None:
                    continue
                vals = [fsum([points[2*j][m], points[2*j+1][m]])/2 for j in range(n)]
                paired[name][m] = vals
                if report is not None:
                    test.number(report["steps"][str(ep)][name][m], fsum(vals)/n, (ep, name, m))
            low = [[idx//2, ("AB", "BA")[idx%2]] for idx, v in enumerate(points) if v["W"] <= 1/8]
            risks[name] = (len(low), len({i for i, d in low}), sum(x <= 1/8 for x in paired[name]["W"]))
            if report is not None:
                a = report["steps"][str(ep)][name]
                require([a[k] for k in ("lowDirections", "anyLowPairs", "lowPairMeans")] == list(risks[name]),
                        f"Wrong low counts {ep} {name}")
                for m in ("N", "W"):
                    test.number(a["min"+m], min(v[m] for v in points), (name, m))
                ceiling = (1-plan["config"]["noiseP"]) * plan["config"]["K"] / 8
                test.number(report["ceiling"], ceiling, "ceiling")
                require(a["greedyMisses"] == sum(v["Ng"] < ceiling-1e-10 for v in points),
                        "Wrong greedy failure count")
                if ep in (5000, plan["steps"][-1]):
                    require(report["low"][str(ep)][name] == low, "Incorrect low-score identities")
        if ep not in (5000, plan["steps"][-1]):
            continue
        for cand, ref, gate in plan["comparisons"]:
            label = f"{cand}-{ref}"
            levels = {"unilateralGate": (-0.03, 0.05), "matchedGate": (-0.01, 0.02),
                      "originalP50Gate": (0.0, 0.02)}[gate]
            differences = {m: [x-y for x, y in zip(paired[cand][m], paired[ref][m])] for m in paired[cand]}
            ok = {m: ci(differences[m])[1] > t for m, t in zip(("N", "W"), levels)}
            risk = all(x <= y for x, y in zip(risks[cand], risks[ref]))
            if report is not None:
                part = report["comparisons"][str(ep)][label]
                require(part["passed"] == ok and part["both"] is all(ok.values()) and part["riskNoWorse"] is risk
                        and part["thresholds"] == dict(zip(("N", "W"), levels)), f"Bad decision {label}")
                for m, v in differences.items():
                    got = part["paired"][m]
                    for field, value in zip(("mean", "lo", "hi"), ci(v)):
                        test.number(got[field], value, (ep, label, m, field))
                    # For decimal ties the two numerical routes can differ at ~1e-16.
                    for sign, field in ((1, "wins"), (-1, "losses")):
                        require(sum(x*sign > 1e-13 for x in v) <= got[field] <= sum(x*sign >= -1e-13 for x in v),
                                f"Bad count {label} {m}")
            leave = []
            for i in range(n):
                leave.append(all(ci(differences[m][:i] + differences[m][i+1:])[1] > threshold
                                 for m, threshold in zip(("N", "W"), levels)))
            checks[f"{ep}/{label}"] = {"passed": ok, "riskNoWorse": risk,
                                        "leaveOneOutPasses": sum(leave),
                                        "influentialPairs": [i for i, v in enumerate(leave) if v != all(ok.values())]}
    return {"block": plan["block"], "pairs": n, "checkpoints": len(raw_rows),
            "compared": test.count, "maxAbsDifference": test.largest, "checks": checks}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("block")
    p.add_argument("--run-dir", type=Path)
    p.add_argument("--summary", type=Path)
    a = p.parse_args()
    print(verify(plan_for(a.block), a.run_dir or ROOT / "runs" / a.block,
                 read(a.summary) if a.summary else None))
