"""Independent channel and interval calculation. No calls to the deployment scorer."""
from __future__ import annotations

from math import fsum, isfinite
from verify_bilateral import ci, correct, require, unpack
from verify_conventions import verify_trace


def fixed(rows):
    return [[int(j == row.index(max(row))) for j in range(8)] for row in rows]


def close(x, y):
    require(type(x) in (int, float) and isfinite(x) and abs(x-y) < 2e-11, "Deployment score mismatch")


def verify(plan, records, result, table):
    require(result["n"] == len(records) == 160 and result["block"] == "071", "Wrong totals")
    gates = {"method": {"N": -.01, "W": .02, "success": .10}, "readout": {"N": .01, "W": -.01}}
    refs = {"method": "Ease16/both", "readout": "Split800/sampled", "allocation": "Whole/both",
            "keep": "Keep65/both", "norm": "N10/both"}
    require(plan["gates"] == gates and plan["references"] == refs == result["references"], "Changed comparisons")
    require(result["candidate"] == "Split800/both" and set(result["decisions"]) == set(gates), "Wrong candidate")
    truth = {(r["i"],r["direction"],r["arm"],r["readout"]): r for r in table}
    require(len(truth) == len(table) == 6400, "Duplicate or missing directional score")
    values = {}
    counts = {c: {k: 0 for k in ("interactions", "incomplete", "wrongEstimate", "disagreement")}
              for c in ("clean", "noisy")}
    variables = ("N", "S", "R", "W", "success")
    for i, row in enumerate(records):
        p = 0. if i < 80 else .2
        require(row["noiseP"] == p and row["i"] == i and row["seeds"] == plan["samples"][i]["teams"],
                "Sample mismatch")
        cohort = "noisy" if i >= 80 else "clean"
        original = {who: unpack(blob, 8) for who, blob in row["originals"].items()}
        for d in ("BA", "AB"):
            stored = row["directions"][d]
            for arm in ("Ease16", "Keep65", "N10", "Whole", "Split800"):
                model = stored["arms"][arm]
                if arm in ("Whole", "Split800"):
                    proof = {"probe": dict(model["probe"], trace=stored["trace"]), "series": [model["final"]]}
                    spec = dict(length=800, rule="split" if arm == "Split800" else "whole")
                    audit = verify_trace(row, d, proof, spec, p)
                    # Each observation is shared with the matched allocation control.
                    if arm == "Split800":
                        for field in audit:
                            counts[cohort][field] += audit[field]
                a, b = unpack(model["final"]["logits"], 8)
                s0, r0 = original[d[1]][0], original[d[0]][1]
                for mode in ("sampled", "sender", "receiver", "both"):
                    x = fixed(a) if mode in ("sender", "both") else a
                    y = fixed(b) if mode in ("receiver", "both") else b
                    s, r = correct(x,r0,p), correct(s0,y,p)
                    rec = dict(N=correct(x,y,p), S=s, R=r, W=min(s,r), success=model["final"]["hits"]/5000)
                    known = truth[i,d,arm,mode]
                    require(known["noiseP"] == p and all(known[t] == row["seeds"][t] for t in "AB"), "Wrong CSV seeds")
                    for metric in variables:
                        close(known[metric], rec[metric])
                    values[i,d,arm+"/"+mode] = rec
    passed, risks = dict.fromkeys(gates, True), dict.fromkeys(gates, True)
    for name, start in (("clean", 0), ("noisy", 80)):
        c = result["cohorts"][name]
        require(c["n"] == 80 and c["noiseP"] == (0. if start == 0 else .2), "Wrong cohort")
        ids = list(range(start, start+80))
        paired, low = {}, {}
        keys = {key for i, d, key in values}
        require(set(c["scores"]) == keys and set(c["comparisons"]) == set(refs), "Missing readout")
        for key in keys:
            a = c["scores"][key]
            group = [[values[i,d,key] for d in ("AB","BA")] for i in ids]
            pairs = [{m:(v[m]+w[m])*.5 for m in variables} for v,w in group]
            paired[key] = pairs
            for m in variables:
                close(a[m], fsum(v[m] for v in pairs)/80)
            low[key] = (sum(v["W"] <= .125 for g in group for v in g),
                        sum(any(x["W"] <= .125 for x in g) for g in group),
                        sum(v["W"] <= .125 for v in pairs))
            require(tuple(a[f] for f in ("lowDirections","anyLowPairs","lowPairMeans")) == low[key], "Changed risks")
            close(a["minW"], min(v["W"] for g in group for v in g))
        key = "Split800/both"
        for tag, base in refs.items():
            comp = c["comparisons"][tag]
            changes = [{m:x[m]-y[m] for m in variables} for x,y in zip(paired[key], paired[base])]
            good = {}
            for m in variables:
                vals = [r[m] for r in changes]
                central, left, right = ci(vals)
                stats = comp["paired"][m]
                for k,v in (("mean",central),("lo",left),("hi",right)):
                    close(stats[k],v)
                if m in gates.get(tag, {}):
                    good[m] = left > gates[tag][m]
            require(comp["jointGains"] == sum(r["N"] > 1e-8 and r["W"] > 1e-8 for r in changes)
                    and comp["sameOrBetterNAndHigherW"] == sum(r["N"] >= -1e-8 and r["W"] > 1e-8 for r in changes),
                    "Changed overlap")
            require(good == comp["passed"] and gates.get(tag,{}) == comp["thresholds"], "Mismatched gates")
            safe = all(x <= y for x,y in zip(low[key],low[base]))
            require(safe == comp["riskNoWorse"], "Changed risk verdict")
            if tag in gates:
                require(comp["both"] == all(good.values()), "Changed local verdict")
                passed[tag] &= all(good.values())
                risks[tag] &= safe
    for tag in gates:
        expected = dict(passed=passed[tag], riskNoWorse=risks[tag], recommend=passed[tag] and risks[tag])
        require(expected == result["decisions"][tag], "Changed joint verdict")
    return {"scoreRows":len(truth), "endpointChecks":len(truth)*5, "probeChecksByCohort":counts,
            "uniqueProbeInteractions":sum(x["interactions"] for x in counts.values()),
            "sharedTraceCheckedUnderTwoRules":True}
