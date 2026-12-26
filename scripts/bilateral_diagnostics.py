"""Post-hoc diagnostics only. Nothing in this file is imported by a learner."""
from __future__ import annotations

from collections import Counter
from math import comb
import random
from statistics import mean

import bilateral_io as store
from bilateral_design import DIRS


def top(matrix):
    return tuple(row.index(max(row)) for row in matrix)


def inverse(perm):
    indices = list(range(len(perm)))
    if sorted(perm) != indices:
        return None
    return tuple(perm.index(i) for i in indices)


def conflict(a, b):
    """Exact max-min overlap for a *perfect new greedy* permutation.

    If h goals already agree and d differ, at most 2h+d old answers can be kept
    across both sides. For even d, equality at half on both sides requires an
    entire-cycle subset of size d/2. With no such subset, dedicate one target to
    close a split cycle. This costs at most one answer and attains floor((d-1)/2)
    on each side. With odd d the same construction meets the simple bound.
    The result is not an upper bound for imperfect new play or soft policies.
    """
    inv = inverse(a)
    if len(a) != len(b) or inv is None or inverse(b) is None:
        return None
    links = [inv[t] for t in b]
    unvisited = set(range(len(a)))
    lengths = []
    while unvisited:
        length, i = 0, min(unvisited)
        while i in unvisited:
            unvisited.remove(i)
            length += 1
            i = links[i]
        if length > 1:
            lengths.append(length)
    d = sum(lengths)
    attainable = {0}
    for length in lengths:
        attainable |= {n+length for n in attainable}
    perfect_split = d % 2 == 0 and d//2 in attainable
    retained = len(a) - d + (d//2 if perfect_split else (d-1)//2)
    return {"agreements": len(a)-d, "cycles": sorted(lengths, reverse=True),
            "canSplitExactly": perfect_split, "maxMinGreedy": retained / len(a)}


def ceiling_analysis(plan, data, rows):
    if plan["config"]["K"] != 8 or plan["config"]["noiseP"]:
        return None
    lookup = {}
    for pair in data["records"]:
        both = {name: store.decode(raw, 8) for name, raw in pair["originals"].items()}
        for d in DIRS:
            a = inverse(top(both[d[0]][1]))
            b = top(both[d[1]][0])
            if a is not None:
                item = conflict(a, b)
                if item is not None:
                    lookup[pair["i"], d] = item
    scores = {}
    for arm in plan["arms"]:
        subset = [r for r in rows if r["arm"] == arm and r["ep"] == 5000
                  and r["Ng"] == 1. and (r["i"], r["direction"]) in lookup]
        gap = [lookup[r["i"], r["direction"]]["maxMinGreedy"] - r["Wg"] for r in subset]
        if any(x < -1e-12 for x in gap):
            raise ValueError("Observed a perfect code above its combinatorial bound")
        scores[arm] = {"eligiblePerfect": len(subset), "onBound": gap.count(0.0),
                       "meanGap": mean(gap) if gap else None}
    return {"eligible": len(lookup), "totalDirections": 2*plan["n"],
            "averageBound": mean(v["maxMinGreedy"] for v in lookup.values()) if lookup else None,
            "cycleTypes": dict(Counter("+".join(map(str, v["cycles"])) or "none" for v in lookup.values())),
            "methods": scores}


def paired_tail(a, b):
    """One binary event per pair. Exact two-sided conditional sign test on discordant pairs."""
    new = sum(x and not y for x, y in zip(a, b))
    rescued = sum(y and not x for x, y in zip(a, b))
    shared = sum(x and y for x, y in zip(a, b))
    n = new + rescued
    prob = min(1.0, 2 * sum(comb(n, i) for i in range(min(new, rescued) + 1)) / 2**n)
    return {"rescued": rescued, "new": new, "both": shared, "neither": len(a)-shared-n, "twoSided": prob}


def paired_bootstrap(a, b, n_resamples=8192):
    """Descriptive sensitivity. Each resample keeps both directions and methods together."""
    rng = random.Random(808637)
    n = len(a)
    values = {m: [] for m in ("N", "W", "M", "success")}
    diff = {m: [x[m]-y[m] for x, y in zip(a, b)] for m in values}
    for _ in range(n_resamples):
        chosen = rng.choices(range(n), k=n)
        for m, table in values.items():
            table.append(sum(diff[m][i] for i in chosen)/n)
    r = {}
    for m, v in values.items():
        v.sort()
        r[m] = [v[int(.025*n_resamples)], v[int(.975*n_resamples)]]
    return r


def diagnostics(plan, data, rows):
    point = [r for r in rows if r["ep"] == 5000]
    out = {"greedyBound": ceiling_analysis(plan, data, rows)}
    if not plan["comparisons"]:
        return out
    cand, ref, rule = plan["comparisons"][0]
    def pair_data(name):
        items = [r for r in point if r["arm"] == name]
        paired = []
        for x, y in zip(items[::2], items[1::2]):
            paired.append({**{m: (x[m]+y[m])/2 for m in ("N", "W", "M", "success")},
                           "low": min(x["W"], y["W"]) <= 1/8})
        return paired
    a, b = pair_data(cand), pair_data(ref)
    out.update(contrast=[cand, ref], risk=paired_tail([r["low"] for r in a], [r["low"] for r in b]),
               bootstrap=paired_bootstrap(a, b))
    return out
