"""Second interpreter for study 070. No trainer, simulator or summary routines imported."""
from __future__ import annotations

from base64 import b64encode
from math import fsum,sqrt

from verify_returns import independent_events, independent_score, reconstruct

FACTORS=("N","S","R","W","floor","total","first","first8","later","bank","falseRate")


def interpretation(left,right,inputs,fast):
    bank=[1,1]
    active=[fast,fast]
    failures=[0,0]
    fixed=[[],[]]
    events=[]
    for seg,j,together,g,other,choices in inputs:
        incoming,hit=choices[bank[0]]
        correct=int(right[bank[1]][incoming]==(g if together else other))
        rewards=(correct if together else hit,correct)
        events.append((seg,j,together,*bank,*rewards))
        for k,(codes,x) in enumerate(((left,g),(right,incoming))):
            same=codes[0][x]==codes[1][x]
            if active[k] or not same:
                failures[k]=0 if rewards[k] else 1+failures[k]
            if failures[k]>=(1 if active[k] else 3):
                bank[k]=1-bank[k]
                failures[k]=0
            if same:
                fixed[k].append(rewards[k])
                if len(fixed[k])==32:
                    new=sum(fixed[k])>=29
                    if active[k]!=new:
                        failures[k]=0
                    active[k]=new
                    fixed[k]=[]
    digits=[a|(b<<1)|(u<<2)|(v<<3) for i,j,c,a,b,u,v in events]
    packed=bytes(x+16*y for x,y in zip(digits[::2],(digits+[0])[1::2]))
    return events,b64encode(packed).decode("ascii")


def verify(plan,records,summary,table):
    data={(x["case"],x["i"],x["direction"],x["arm"]):x for x in table}
    if len(data)!=len(table) or len(data)!=4480 or len(records)!=80:
        raise ValueError("Missing or duplicate calibration detail")
    maximum=seen=ticks_checked=0
    def compare(a,b):
        nonlocal seen,maximum
        if not abs(a-b)<1e-12:
            raise ValueError(f"Calibration result differs: {a} and {b}")
        maximum=max(maximum,abs(a-b))
        seen+=1

    bounds={}
    for key,case in plan["cases"].items():
        sample=[r for r in records if r["noiseP"]==case["train"]]
        target=summary["cases"][key]
        arms=("Current","Known","Toggle","Conflict2","Conflict3","Cal1","Track")
        per_pair={a:[] for a in arms}
        count=0
        for raw in sample:
            results={}
            for d in ("AB","BA"):
                record=raw["directions"][d]
                fast=record["final"]["hits"]-record["previous"]["hits"]>=900
                if fast is not record["fast"]:
                    raise ValueError("Invalid local estimate")
                count+=fast
                trace=record["branches"][key]
                pseudo={"teams":raw["teams"],"noiseP":case["test"],"originals":raw["originals"],
                        "directions":{d:{"final":record["final"],"schedule":trace["schedule"]}}}
                left,right,inputs=independent_events(pseudo,d,case["lengths"])
                for arm in arms:
                    if arm=="Track":
                        events,proof=interpretation(left,right,inputs,fast)
                    else:
                        selected=("Toggle" if fast else "Conflict3") if arm=="Cal1" else arm
                        events,proof=reconstruct(plan["controls"][selected],left,right,inputs)
                    if trace["traces"][arm]!=proof:
                        raise ValueError(f"Calibration disagreement at {key}/{raw['i']}/{d}/{arm}")
                    ticks_checked+=len(events)
                    q=independent_score(events)
                    results[d,arm]=q
                    entry=data[key,raw["i"],d,arm]
                    if (entry["trainNoise"]!=case["train"] or entry["noiseP"]!=case["test"] or
                            entry["fast"]!=int(fast) or any(entry[k]!=v for k,v in raw["teams"].items()) or
                            any(entry[k]!=v for k,v in q.items())):
                        raise ValueError("Invalid calibration CSV row")
                    seen+=len(q)
            for a in arms:
                per_pair[a].append({k:(results["AB",a][k]+results["BA",a][k])/2 for k in FACTORS})
        if count!=target["fastDirections"] or not len(sample)==target["n"]==40:
            raise ValueError("Incorrect calibration count")
        for arm,series in per_pair.items():
            for k in FACTORS:
                compare(fsum(x[k] for x in series)/40,target["scores"][arm][k])
        for first in ("Cal1","Track"):
            for ref in ("Toggle","Conflict2","Conflict3","Cal1"):
                if first==ref:
                    continue
                for k in FACTORS:
                    diff=[a[k]-b[k] for a,b in zip(per_pair[first],per_pair[ref])]
                    center=fsum(diff)/40
                    half=2.022690920036761*sqrt(fsum((x-center)**2 for x in diff)/(40*39))
                    stats=target["comparisons"][first+"-"+ref][k]
                    for field,v in (("mean",center),("lo",center-half),("hi",center+half),
                                    ("wins",sum(x>0 for x in diff)),("losses",sum(x<0 for x in diff))):
                        compare(v,stats[field])
                    bounds[key,first,ref,k]=center-half
    expected={}
    for c,a,name,limit in (
        ("long-0-0","Conflict3","total",.005),
        ("long-0-0","Conflict3","first8",.15),
        ("long-20-20","Toggle","total",.05)):
        expected[c+"/"+a+"/"+name]=bounds[c,"Cal1",a,name]>limit
    for c,a in (("long-0-0","Toggle"),("long-20-20","Conflict3")):
        for k in ("N","W","total"):
            expected[c+"/"+a+"/"+k]=bounds[c,"Cal1",a,k]>-.01
    other={c:bounds[c,"Track","Cal1","total"]>limit for c,limit in
           {"long-0-0":-.01,"long-0-20":.05,"long-20-0":.005,"long-20-20":-.01}.items()}
    for a,criteria in (("Cal1",expected),("Track",other)):
        if summary["decisions"][a]!={"tests":criteria,"passed":all(criteria.values())}:
            raise ValueError("Calibration decisions do not match")
    return {"checkedTicks":ticks_checked,"checkedValues":seen,"maxAbsDifference":maximum}
