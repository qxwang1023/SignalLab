"""Expected performance of four local readouts on the very same trained policies."""
from __future__ import annotations

from statistics import mean

from analyze_bilateral import contrast
from bilateral_io import decode
import signallab_py as lab


FIELDS = ("N", "S", "R", "W", "success")
RISKS = ("lowDirections", "anyLowPairs", "lowPairMeans")


def choices(raw):
    return [[float(j == lab.argmax(row)) for j in range(len(row))] for row in raw]


def evaluate(row, d, arm):
    noise = row["noiseP"]
    other = decode(row["originals"][d[1]], 8)[0]
    home = decode(row["originals"][d[0]], 8)[1]
    snapshot = row["directions"][d]["arms"][arm]["final"]
    a, b = decode(snapshot["logits"], 8)
    send = lab.softmax_matrix(a), choices(a)
    receive = lab.softmax_matrix(b), choices(b)
    old_s, old_r = lab.softmax_matrix(other), lab.softmax_matrix(home)
    def accuracy(s, r):
        return lab.compute_analytical_accuracy(s, r, noise)
    for mode, i, j in (("sampled", 0, 0), ("sender", 1, 0), ("receiver", 0, 1), ("both", 1, 1)):
        s, r = send[i], receive[j]
        x, y = accuracy(s, old_r), accuracy(old_s, r)
        yield dict(i=row["i"], A=row["seeds"]["A"], B=row["seeds"]["B"], noiseP=noise, direction=d,
                   arm=arm, readout=mode, N=accuracy(s, r), S=x, R=y, W=min(x, y), success=snapshot["hits"]/5000)


def aggregate(points):
    by_id = {}
    for x in points:
        by_id.setdefault(x["i"], {})[x["direction"]] = x
    if len(by_id)*2 != len(points):
        raise ValueError("Duplicate or missing direction")
    pairs, any_low = [], 0
    for i in sorted(by_id):
        a, b = (by_id[i][d] for d in ("AB", "BA"))
        pairs.append({k: (a[k]+b[k])/2 for k in FIELDS})
        any_low += int(min(a["W"], b["W"]) <= .125)
    values = {k: mean(r[k] for r in pairs) for k in FIELDS}
    values.update(lowDirections=sum(x["W"] <= .125 for x in points), anyLowPairs=any_low,
                  lowPairMeans=sum(r["W"] <= .125 for r in pairs), minW=min(x["W"] for x in points))
    return values, pairs


def analyze(plan, records):
    table = [v for row in records for d in plan["directions"] for arm in plan["arms"]
             for v in evaluate(row, d, arm)]
    cohorts = {}
    for label, p in (("clean", 0.0), ("noisy", 0.2)):
        groups = {}
        for row in table:
            if row["noiseP"] == p:
                groups.setdefault(row["arm"]+"/"+row["readout"], []).append(row)
        scores, samples = {}, {}
        for key, group in groups.items():
            scores[key], samples[key] = aggregate(group)
            if len(samples[key]) != 80:
                raise ValueError("Cohort must contain 80 independent pairs")
        comparisons = {}
        key = "Split800/both"
        for tag, ref in plan["references"].items():
            tests = contrast(samples[key], samples[ref], plan["gates"].get(tag, {}))
            if tag not in plan["gates"]:
                tests.pop("both")
            tests["riskNoWorse"] = all(scores[key][m] <= scores[ref][m] for m in RISKS)
            # Treat changes smaller than a millionth of a percentage point as equality.
            tests["jointGains"] = sum(x["N"] > y["N"]+1e-8 and x["W"] > y["W"]+1e-8
                                      for x, y in zip(samples[key], samples[ref]))
            tests["sameOrBetterNAndHigherW"] = sum(
                x["N"] >= y["N"]-1e-8 and x["W"] > y["W"]+1e-8
                for x, y in zip(samples[key], samples[ref]))
            comparisons[tag] = tests
        cohorts[label] = dict(n=80, noiseP=p, scores=scores, comparisons=comparisons)
    decisions = {}
    for tag in plan["gates"]:
        outcomes = [c["comparisons"][tag] for c in cohorts.values()]
        passed = all(c["both"] for c in outcomes)
        risk = all(c["riskNoWorse"] for c in outcomes)
        decisions[tag] = dict(passed=passed, riskNoWorse=risk, recommend=passed and risk)
    return dict(block="071", n=len(records), arms=plan["arms"], readouts=plan["readouts"],
                candidate="Split800/both", references=plan["references"], memory=plan["memory"],
                cohorts=cohorts, decisions=decisions), table
