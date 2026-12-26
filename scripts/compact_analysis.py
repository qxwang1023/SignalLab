"""Three equal-budget arms. No pooling across noise or repeated directions."""
from __future__ import annotations

from statistics import mean

from analyze_bilateral import contrast
from bilateral_conventions import invert, repair
from bilateral_io import decode
from compact_probes import actions
from compact_trials import ARMS
from deployment_analysis import aggregate, RISKS
from signallab_py import compute_analytical_accuracy, softmax_matrix


def unpack(state,length):
    bits=6+(2*length).bit_length()
    x=int.from_bytes(bytes.fromhex(state),"little")
    return invert(repair(tuple((x >> (bits*i+3)) & 7 for i in range(8))))


def score(plan,row,d,arm):
    data=row["directions"][d]
    m=data[arm]
    p=row["noiseP"]
    original=row["originals"]
    a0=softmax_matrix(decode(original[d[1]],8)[0])
    b0=softmax_matrix(decode(original[d[0]],8)[1])
    target=(repair(actions(original[d[1]])[1]),repair(actions(original[d[0]])[0]))
    state=data["Stop800"] if arm=="Full" else m
    length=plan["lengths"].get(arm,800)
    codes=tuple(unpack(v,length) for v in state["packed"])
    s,r=actions(m["final"]["logits"]) if arm=="Full" else tuple(map(tuple,m["actions"]))
    s1,r1=[[[float(j==t) for j in range(8)] for t in a] for a in (s,r)]
    x=compute_analytical_accuracy(s1,b0,p)
    y=compute_analytical_accuracy(a0,r1,p)
    n=compute_analytical_accuracy(s1,r1,p)
    hits=m["final"]["hits"] if arm=="Full" else m["hits"]
    original_full=actions(data["Full"]["final"]["logits"])
    return dict(i=row["i"],A=row["seeds"]["A"],B=row["seeds"]["B"],direction=d,
                noiseP=p,arm=arm,adaptive=5000 if arm=="Full" else 2*length,
                probes=2*length,probeHits=state["hitsProbe"],hits1600=state["hits1600"],
                hits=hits,success=hits/5000,N=n,S=x,R=y,W=min(x,y),
                estimateError=int(codes!=target),
                disagreement=int(any(state["actions"][1][v]!=t for t,v in enumerate(state["actions"][0]))),
                miss=int(n<1-p-1e-10),different=int((s,r)!=original_full))


def analyze(plan,rows):
    table=[score(plan,row,d,arm) for row in rows for d in ("AB","BA") for arm in ARMS]
    cohorts={}
    for label,p in (("clean",0.),("noisy",.2)):
        scores, paired = {}, {}
        for arm in ARMS:
            group=[v for v in table if v["noiseP"]==p and v["arm"]==arm]
            if len(group)!=240:
                raise ValueError("Wrong number of directions for this condition")
            item,pairs=aggregate(group)
            item.update(first1600=mean(x["hits1600"]/1600 for x in group),
                        duringProbes=mean(x["probeHits"]/x["probes"] for x in group),
                        pairsWithMiss=sum(group[i]["miss"] or group[i+1]["miss"] for i in range(0,len(group),2)))
            item.update({key:sum(x[key] for x in group) for key in ("estimateError","disagreement","miss","different")})
            scores[arm]=item
            paired[arm]=pairs
        tests={}
        for k,a,b in (("primary","Short","Full"),("freeze","Stop800","Full"),("duration","Short","Stop800")):
            item=contrast(paired[a],paired[b],plan["gates"] if k=="primary" else {})
            if k!="primary":
                item.pop("both")
            item["riskNoWorse"]=all(scores[a][key]<=scores[b][key] for key in RISKS)
            tests[k]=item
        cohorts[label]=dict(n=120,p=p,scores=scores,comparisons=tests)
    outcomes=[r["comparisons"]["primary"] for r in cohorts.values()]
    passed=all(x["both"] for x in outcomes)
    safe=all(x["riskNoWorse"] for x in outcomes)
    length=plan["lengths"]["Short"]
    return dict(block="072",n=len(rows),arms=list(ARMS),cohorts=cohorts,length=length,
                packedBytes=plan["packedBytes"],horizon=5000,passed=passed,riskNoWorse=safe,
                recommend=passed and safe and plan["cleanScreen"] and length<800),table
