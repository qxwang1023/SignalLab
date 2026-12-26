"""Selective sender recall. Only the sender and eight of its own stored actions enter the rule."""
from __future__ import annotations

from statistics import mean

from analyze_bilateral import interval, score, unpack
from bilateral_design import DIRS

BASES=("UL10","N10","Keep65")
CUTS=(.45,.55,.65,.75,.85,.90,.95)
MEASURES=("N","S","R","M","W","success","restored","changed")
RISKS=("lowDirections","anyLowPairs","lowPairMeans")


def restore(policy, favorites, cutoff, *, rotate=False):
    k=len(policy[0])
    restored=changed=0
    out=[]
    for p,action in zip(policy,favorites,strict=True):
        if max(p) < cutoff:
            restored+=1
            keep=(action+int(rotate))%k
            changed+=p.index(max(p))!=keep
            out.append([float(j==keep) for j in range(k)])
        else:
            out.append(list(p))
    return out,restored,changed


def choices():
    return {f"{a}@{round(c*100)}":{"base":a,"cutoff":c} for a in BASES for c in CUTS}


def readouts(extra):
    return {**{a:{"base":a,"cutoff":0.0} for a in BASES},**extra}


def rows_for(plan,records,specs):
    k=plan["config"]["K"]
    noise=plan["config"]["noiseP"]
    for rec in records:
        initial={name:unpack(v,k) for name,v in rec["originals"].items()}
        for d in DIRS:
            old_s,old_r=initial[d[1]][0],initial[d[0]][1]
            favorite=[p.index(max(p)) for p in initial[d[0]][0]]
            last={k:rec["directions"][d][k][-1] for k in BASES}
            trained={a:unpack(p["logits"],k) for a,p in last.items()}
            for arm,spec in specs.items():
                base=spec["base"]
                s,r=trained[base]
                deployed,count,changed=restore(s,favorite,spec["cutoff"],rotate=spec.get("rotate",False))
                if last[base]["ep"]!=5000:
                    raise ValueError("Wrong evaluation clock")
                values=score(deployed,r,old_s,old_r,noise,last[base]["hits"],5000)
                yield dict(block=plan["block"],i=rec["i"],**rec["seeds"],direction=d,arm=arm,base=base,
                           cutoff=spec["cutoff"],**{m:values[m] for m in MEASURES[:6]},restored=count,changed=changed)


def aggregate(rows,specs):
    summary,pairs={},{}
    for key in specs:
        subset=[r for r in rows if r["arm"]==key]
        paired=[{m:(x[m]+y[m])/2 for m in MEASURES} for x,y in zip(subset[::2],subset[1::2])]
        low=[r["i"] for r in subset if r["W"]<=.125]
        pairs[key]=paired
        summary[key]={**{m:mean(p[m] for p in paired) for m in MEASURES},
                      "lowDirections":len(low),"anyLowPairs":len(set(low)),
                      "lowPairMeans":sum(p["W"]<=.125 for p in paired),
                      "minW":min(p["W"] for p in subset)}
    return summary,pairs


def screen(scores):
    ref=scores["N10"]
    ranked=[]
    for i,(arm,spec) in enumerate(choices().items()):
        x=scores[arm]
        criteria=dict(new=x["N"]>=max(ref["N"],scores[spec["base"]]["N"])-.005,weak=x["W"]>=ref["W"]+.015,
                      directions=x["lowDirections"]<=ref["lowDirections"],pairs=x["anyLowPairs"]<=ref["anyLowPairs"])
        ranked.append({"name":arm,**spec,"order":i,"tests":criteria,"eligible":all(criteria.values())})
    ranked.sort(key=lambda r:(not r["eligible"],-scores[r["name"]]["W"],-scores[r["name"]]["N"],
                              scores[r["name"]]["restored"],r["order"]))
    ok=[r for r in ranked if r["eligible"]]
    return dict(winner=ok[0]["name"] if ok else None,qualified=len(ok),all=ranked)


def analyze(plan,records,*,development=False):
    if development:
        specs=readouts(choices())
    else:
        candidate=plan["selected"]
        specs=readouts({"Restore":candidate,"Rotate":{**candidate,"rotate":True}})
    rows=list(rows_for(plan,records,specs))
    scores,pairs=aggregate(rows,specs)
    result=dict(block=plan["block"],n=len(records),K=plan["config"]["K"],noiseP=plan["config"]["noiseP"],scores=scores)
    if development:
        result["selection"]=screen(scores)
        return result,rows
    comparisons={}
    for ref in [*BASES,"Rotate"]:
        comparisons[ref]={m:interval([a[m]-b[m] for a,b in zip(pairs["Restore"],pairs[ref])])
                          for m in MEASURES[:6]}
    result.update(selected=candidate,vs=comparisons,
                  riskNoWorse=all(scores["Restore"][k]<=scores["N10"][k] for k in RISKS))
    if plan["block"]=="067" and plan["winner"]:
        priors=comparisons["N10"]
        raw=comparisons[candidate["base"]]
        tests={"N10_N":priors["N"]["lo"]>-.01,"N10_W":priors["W"]["lo"]>.02,
               "base_N":raw["N"]["lo"]>-.005,"base_W":raw["W"]["lo"]>.02}
        result.update(tests=tests,passed=all(tests.values()),recommend=all(tests.values()) and result["riskNoWorse"])
    else:
        result.update(passed=None,recommend=None)
    return result,rows
