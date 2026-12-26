"""Sensitivity of paired comparisons to a fresh replay in a particular browser.

These are descriptive checks of the same data. A browser is not a new
experimental replicate, and these calculations never replace the reports.
"""
from __future__ import annotations

from math import isfinite
from statistics import mean

from analyze_bilateral import CHANCE, contrast

OUTCOMES = ("N", "W", "success")
RISK = ("lowDirections", "anyLowPairs", "lowPairMeans")


def _pairs(points, n):
    by_pair = [[points[i, d] for d in ("AB", "BA")] for i in range(n)]
    pairs = [{k: (x[k] + y[k]) / 2 for k in OUTCOMES} for x, y in by_pair]
    lows = [[p["W"] <= CHANCE for p in group] for group in by_pair]
    counts = dict(lowDirections=sum(sum(x) for x in lows), anyLowPairs=sum(map(any, lows)),
                  lowPairMeans=sum(p["W"] <= CHANCE for p in pairs))
    return pairs, counts


def replay_effects(study, trials):
    """For each reported comparison, recompute the paired interval and low counts."""
    n = study["n"]
    arms = study["arms"]
    ids = {(i, d, a) for i in range(n) for d in ("AB", "BA") for a in arms}
    lookup = {(r["i"], r["direction"], r["arm"]): r["endpoints"] for r in trials}
    if len(lookup) != len(trials) or set(lookup) != ids:
        raise ValueError("Missing, duplicate or mislabelled browser trial")
    endpoints = study["comparisons"]
    if any(set(points) != set(endpoints) for points in lookup.values()):
        raise ValueError("Inconsistent browser checkpoint schedule")
    out = {}
    for ep, comparisons in endpoints.items():
        paired, counts, methods = {}, {}, {}
        for arm in arms:
            points = {}
            for i in range(n):
                for d in ("AB", "BA"):
                    v = lookup[i, d, arm][ep]
                    for k in ("N", "S", "R", "success"):
                        x = v[k]
                        if type(x) not in (int, float) or not isfinite(x) or not 0 <= x <= 1:
                            raise ValueError("Invalid browser probability")
                    points[i, d] = dict(N=v["N"], W=min(v["S"], v["R"]), success=v["success"])
            pairs, low = _pairs(points, n)
            paired[arm], counts[arm] = pairs, low
            expected = study["steps"][ep][arm]
            methods[arm] = dict(
                meanDifference={k: mean(p[k] for p in pairs) - expected[k] for k in OUTCOMES},
                lowCountDifference={k: low[k] - expected[k] for k in RISK})
        changes = {}
        for name, original in comparisons.items():
            a, b = name.split("-")
            local = contrast(paired[a], paired[b], original["thresholds"])
            no_worse = all(counts[a][k] <= counts[b][k] for k in RISK)
            changes[name] = dict(
                local=local["paired"],
                meanDifference={k: local["paired"][k]["mean"] - original["paired"][k]["mean"]
                                for k in OUTCOMES},
                lowerDifference={k: local["paired"][k]["lo"] - original["paired"][k]["lo"]
                                 for k in OUTCOMES},
                changedGates=[k for k, ok in local["passed"].items() if ok != original["passed"][k]],
                changedRiskDecision=no_worse != original["riskNoWorse"])
        out[ep] = dict(methods=methods, comparisons=changes)
    return out
