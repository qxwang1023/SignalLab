"""Descriptive bound after 071. No information from this script goes to a learner.

At the maximum new accuracy under the project's symmetric channel, sender
and receiver must implement inverse permutations. An omniscient evaluator
can use both *stochastic* original policies to maximize min(S, R) over those
permutations. A local learner does not have that information.
"""
from __future__ import annotations

import argparse
import json
import math
from statistics import mean

from bilateral_io import decode
from deployment_study import PATH, RECEIPT, load_rows, plan_for, stop_check
from signallab_py import argmax, softmax_matrix
from study_archive import read, digest

TOL = 1e-8


def frontier(old_s, old_r):
    """Optimize over all bijections, retaining only undominated prefixes.

    After assigning the first t targets, the remaining choices depend only on
    the set of used symbols. With the same set, a prefix no better in either
    sum may be discarded because every possible continuation adds the same
    two scores to either prefix. No approximations, bins or learned weights.
    """
    k = len(old_s)
    for matrix in (old_s, old_r):
        if len(matrix) != k or not all(len(row) == k and
                all(math.isfinite(x) and 0 <= x <= 1 for x in row) and
                abs(sum(row)-1) <= 1e-10 for row in matrix):
            raise ValueError("Expected equally sized square probability matrices")
    if k < 2 or k > 8:
        raise ValueError("Expected 2–8 targets")
    partial = {0: [(0., 0., ())]}
    for target in range(k):
        options = {}
        for used, candidates in partial.items():
            for m in range(k):
                if used & (1 << m):
                    continue
                group = options.setdefault(used | (1 << m), [])
                a, b = old_r[m][target], old_s[target][m]
                group.extend((x+a, y+b, seq+(m,)) for x, y, seq in candidates)
        partial = {}
        for mask, choices in options.items():
            best_y = -1.
            kept = []
            for x, y, seq in sorted(choices, reverse=True):
                if y > best_y:
                    kept.append((x, y, seq))
                    best_y = y
            partial[mask] = kept
    x, y, mapping = max(partial[(1 << k)-1], key=lambda rc: min(rc[:2]))
    return min(x, y)/k, mapping


def accuracy(clean, noise):
    return (1-noise)*clean + noise*(1-clean)/7


def direction(row, d):
    noise = row["noiseP"]
    old_s = softmax_matrix(decode(row["originals"][d[1]], 8)[0])
    old_r = softmax_matrix(decode(row["originals"][d[0]], 8)[1])
    clean, mapping = frontier(old_s, old_r)
    limit = accuracy(clean, noise)
    scores = {}
    for arm, state in row["directions"][d]["arms"].items():
        s, r = decode(state["final"]["logits"], 8)
        pi, inv = list(map(argmax, s)), list(map(argmax, r))
        count = sum(inv[pi[t]] == t for t in range(8))
        first = sum(old_r[pi[t]][t] for t in range(8))/8
        second = sum(old_s[inv[m]][m] for m in range(8))/8
        w = accuracy(min(first, second), noise)
        if count == 8 and w > limit+1e-12:
            raise ValueError("Impossible weaker-role score")
        scores[arm] = dict(N=accuracy(count/8, noise), W=w, valid=count == 8,
                           gap=max(0., limit-w) if count == 8 else None)
    return dict(i=row["i"], direction=d, noiseP=noise, upper=limit,
                assignment=list(mapping), scores=scores)


def build():
    stop_check()
    if not RECEIPT.is_file():
        raise ValueError("Only inspect a sealed study")
    plan = plan_for()
    rows = load_rows(plan, PATH)
    if digest([r["sha256"] for r in rows]) != digest(read(RECEIPT)["rows"]):
        raise ValueError("Sample list differs from 071")
    data = []
    for row in rows:
        stop_check()
        data.extend(direction(row, d) for d in ("AB", "BA"))
    aggregates = {}
    for cohort, p in (("clean", 0.), ("noisy", .2)):
        records = [r for r in data if r["noiseP"] == p]
        scores = {}
        for arm in plan["arms"]:
            relevant = [r for r in records if r["scores"][arm]["valid"]]
            gaps = [r["scores"][arm]["gap"] for r in relevant]
            item = dict(eligible=len(gaps), exact=sum(d <= TOL for d in gaps),
                        within1pp=sum(d <= .01+TOL for d in gaps))
            if relevant:
                worst = relevant[gaps.index(max(gaps))]
                item.update(upper=mean(r["upper"] for r in relevant),
                            W=mean(r["scores"][arm]["W"] for r in relevant),
                            meanGap=mean(gaps), maxGap=max(gaps),
                            worst=[worst["i"], worst["direction"]])
            scores[arm] = item
        aggregates[cohort] = dict(directions=len(records), meanUpper=mean(r["upper"] for r in records),
                                  scores=scores)
    stop_check()
    return {"study":"071", "prespecified":False, "aggregates":aggregates, "directions":data}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--details", action="store_true", help="Print all assignments, indexed from zero")
    result = build() if parser.parse_args().details else build()["aggregates"]
    print(json.dumps(result, indent=2, allow_nan=False))
