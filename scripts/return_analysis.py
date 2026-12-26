"""Read only the packed bank and reward traces to compute switching outcomes."""
from __future__ import annotations

from base64 import b64decode
from statistics import mean

from analyze_bilateral import interval
from bilateral_design import DIRS

METRICS = ("N", "S", "R", "W", "floor", "total", "first", "first8", "later", "bank", "falseRate")
COUNTS = ("ticks", "interactions", "hits", "firstHits", "firstCost", "first8Hits", "first8Cost",
          "laterHits", "laterCost", "matched", "falseFlips")


def decode_log(content, n):
    data = b64decode(content, validate=True)
    if len(data) != (n+1)//2 or n % 2 and data[-1] >> 4:
        raise ValueError("Incorrect packed trace length or padding")
    return [(data[i//2] >> (4*(i%2))) & 15 for i in range(n)]


def measure(segments, content):
    ticks = sum(n for ctx,n in segments)
    codes = decode_log(content, ticks)
    both = old_s = old_r = old_n = new_n = at = 0
    aligned = false = fh = fc = sh = sc = later = lc = 0
    for j, (ctx, length) in enumerate(segments):
        for k in range(length):
            event = codes[at]
            left, right = event % 2, event >> 1 & 1
            x, y = event >> 2 & 1, event >> 3
            if ctx:
                if x != y:
                    raise ValueError("The active pair must share a reward")
                both += x
                new_n += 1
            else:
                old_s += x
                old_r += y
                old_n += 1
            cost, hits = 2-ctx, x if ctx else x+y
            if j and k == 0:
                fh += hits
                fc += cost
            if j and k < 8:
                sh += hits
                sc += cost
            if j and k >= 8:
                later += hits
                lc += cost
            aligned += (left == ctx) + (right == ctx)
            if k+1 < length:
                changed = event ^ codes[at+1]
                false += int(left == ctx and bool(changed & 1))
                false += int(right == ctx and bool(changed & 2))
            at += 1
    n, s, r = both/new_n, old_s/old_n, old_r/old_n
    hits, interactions = both+old_s+old_r, new_n+2*old_n
    if not lc:
        raise ValueError("No observations after local tick eight")
    return dict(N=n, S=s, R=r, W=min(s,r), floor=min(n,s,r), total=hits/interactions,
                first=fh/fc, first8=sh/sc, later=later/lc, bank=aligned/(2*ticks),
                falseRate=false/(2*(ticks-len(segments))), ticks=ticks, interactions=interactions,
                hits=hits, firstHits=fh, firstCost=fc, first8Hits=sh, first8Cost=sc, laterHits=later,
                laterCost=lc, matched=aligned, falseFlips=false)


def rank(plan, clean, noisy):
    def review(arm, j):
        a, b = clean[arm], noisy[arm]
        gain_a = a["total"] - clean["Current"]["total"]
        gain_b = b["total"] - noisy["Current"]["total"]
        floor_a = a["floor"] - clean["Known"]["floor"]
        floor_b = b["floor"] - noisy["Known"]["floor"]
        delta_a = a["total"] - clean["Known"]["total"]
        delta_b = b["total"] - noisy["Known"]["total"]
        bits = max(plan["methods"][arm]["bits"])
        eligible = gain_a >= .10 and gain_b >= .10 and floor_a >= -.08 and floor_b >= -.15
        return dict(arm=arm, order=j, eligible=eligible, gainClean=gain_a, gainNoisy=gain_b,
                    floorClean=floor_a, floorNoisy=floor_b, worst=min(delta_a,delta_b),
                    sumGap=delta_a+delta_b, bits=bits)
    result = [review(a, j) for j,a in enumerate(plan["candidates"])]
    result.sort(key=lambda x:(not x["eligible"], -x["worst"], -x["sumGap"], x["bits"], x["order"]))
    choices = [x["arm"] for x in result if x["eligible"]]
    return {"all":result, "qualified":len(choices), "winner":choices[0] if choices else None}


def analyze(plan, records):
    per_arm = {k:[] for k in plan["methods"]}
    rows = []
    for row in records:
        for d in DIRS:
            current = row["directions"][d]
            for a in plan["methods"]:
                values = measure(current["schedule"], current["traces"][a])
                rows.append({"block":plan["block"],"i":row["i"],**row["teams"],"noiseP":row["noiseP"],
                             "direction":d,"arm":a,**values})
                per_arm[a].append(values)
    if not len(records)==len(plan["samples"]):
        raise ValueError("Incomplete return sample")
    pairs = {a:[{k:(u[k]+v[k])/2 for k in METRICS} for u,v in zip(vals[::2],vals[1::2])]
             for a,vals in per_arm.items()}
    def means(lo,hi):
        return {a:{k:mean(x[k] for x in seq[lo:hi]) for k in METRICS} for a,seq in pairs.items()}
    block = plan["block"]
    report = dict(block=block, n=len(records), lengths=plan["lengths"],
                  bits={k:v["bits"] for k,v in plan["methods"].items()})
    if block=="062":
        report.update(clean=means(0,24), noisy=means(24,48))
        report["selection"] = rank(plan,report["clean"],report["noisy"])
    else:
        cand = plan["winner"] or "Toggle"
        report.update(candidate=cand, noiseP=records[0]["noiseP"], scores=means(0,len(records)))
        contrasts = {}
        for ref in ("Known", "Current", "Toggle", "Original"):
            contrasts[ref] = {k:interval([x[k]-y[k] for x,y in zip(pairs[cand],pairs[ref])]) for k in METRICS}
        report["vs"] = contrasts
        if block in ("063","064") and plan["winner"]:
            limit = -.05 if block == "063" else -.08
            thresholds = {"Current":{"total":.10,"W":.10}, "Known":{"total":limit,"N":limit,"W":limit}}
            tests = {ref+"_"+k:contrasts[ref][k]["lo"]>v for ref, fields in thresholds.items() for k,v in fields.items()}
            report.update(thresholds=thresholds, tests=tests, passed=all(tests.values()))
        else:
            report["passed"] = None
    return report, rows
