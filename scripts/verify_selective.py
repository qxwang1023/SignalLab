"""Second calculation, scoring each restored target directly under the observed channel."""
from math import fsum

from verify_bilateral import ci, unpack


def expected(s, receiver, k, p, override=None):
    hits=[]
    for t in range(8):
        if override and t in override:
            h=receiver[override[t]][t]
        else:
            h=fsum(s[t][a]*receiver[a][t] for a in range(k))
        hits.append((1-p)*h + p*(fsum(q[t] for q in receiver)-h)/(k-1))
    return fsum(hits)/8


def verify(plan,records,result,rows):
    error=checks=0
    def compare(x,y):
        nonlocal error,checks
        if not abs(x-y)<1e-12:
            raise ValueError(f"Readout mismatch: {x} vs {y}")
        error=max(error,abs(x-y))
        checks+=1
    reference=("UL10","N10","Keep65")
    dev=plan["block"]=="060"
    specs={a:(a,0,0) for a in reference}
    if dev:
        for a in reference:
            for q in (45,55,65,75,85,90,95):
                specs[f"{a}@{q}"]=(a,q/100,0)
    else:
        chosen=plan["selected"]
        specs["Restore"]=(chosen["base"],chosen["cutoff"],0)
        specs["Rotate"]=(chosen["base"],chosen["cutoff"],1)
    by_arm={a:[] for a in specs}
    table={(x["i"],x["direction"],x["arm"]):x for x in rows}
    n=len(records)
    if len(table)!=len(rows) or len(rows)!=n*2*len(specs):
        raise ValueError("Incomplete readouts")
    k,p=plan["config"]["K"],plan["config"]["noiseP"]
    for i,rec in enumerate(records):
        originals={team:unpack(raw,k) for team,raw in rec["originals"].items()}
        for d in ("AB","BA"):
            prev,old_r=originals[d[0]]
            old_s=originals[d[1]][0]
            latest={a:unpack(rec["directions"][d][a][-1]["logits"],k) for a in reference}
            for key,(a,tau,rotate) in specs.items():
                send,recv=latest[a]
                replaced={t:(max(range(k),key=prev[t].__getitem__)+rotate)%k for t in range(8)
                          if all(q<tau for q in send[t])}
                new=expected(send,recv,k,p,replaced)
                left=expected(send,old_r,k,p,replaced)
                right=expected(old_s,recv,k,p)
                changed=sum(max(range(k),key=send[t].__getitem__)!=action for t,action in replaced.items())
                obs=dict(N=new,S=left,R=right,M=(left+right)/2,W=min(left,right),
                         success=rec["directions"][d][a][-1]["hits"]/5000,restored=len(replaced),changed=changed)
                by_arm[key].append(obs)
                entry=table[i,d,key]
                if entry["base"]!=a or entry["cutoff"]!=tau or (entry["A"],entry["B"])!=(rec["seeds"]["A"],rec["seeds"]["B"]):
                    raise ValueError("Mislabeled readout")
                for m,v in obs.items():
                    compare(entry[m],v)
    pairs={}
    for a,values in by_arm.items():
        pairs[a]={m:[(x[m]+y[m])/2 for x,y in zip(values[::2],values[1::2])] for m in values[0]}
        ref=result["scores"][a]
        for m,seq in pairs[a].items():
            compare(ref[m],fsum(seq)/n)
        poor=[x["W"]<=1/8 for x in values]
        compare(ref["lowDirections"],sum(poor))
        compare(ref["anyLowPairs"],sum(x or y for x,y in zip(poor[::2],poor[1::2])))
        compare(ref["lowPairMeans"],sum(x<=1/8 for x in pairs[a]["W"]))
        compare(ref["minW"],min(x["W"] for x in values))
    if dev:
        # Compare selection on the original unrounded scores. The independent
        # channel calculation can differ by a last bit on algebraic ties.
        scores=result["scores"]
        ranked=[]
        ref=scores["N10"]
        for j,name in enumerate(list(specs)[3:]):
            a,threshold,_=specs[name]
            test=scores[name]
            eligible=(test["N"]>=ref["N"]-.005 and test["N"]>=scores[a]["N"]-.005 and
                      test["W"]>=ref["W"]+.015 and test["lowDirections"]<=ref["lowDirections"] and
                      test["anyLowPairs"]<=ref["anyLowPairs"])
            ranked.append((not eligible,-test["W"],-test["N"],test["restored"],j,name))
        ordered=sorted(ranked)
        valid=[r[-1] for r in ordered if not r[0]]
        pick=result["selection"]
        if ([entry["name"] for entry in pick["all"]]!=[r[-1] for r in ordered] or
                [entry["name"] for entry in pick["all"] if entry["eligible"]]!=valid or
                pick["winner"]!=(valid[0] if valid else None)):
            raise ValueError("Readout selection mismatch")
    else:
        for ref in (*reference,"Rotate"):
            for m in ("N","S","R","M","W","success"):
                delta=[x-y for x,y in zip(pairs["Restore"][m],pairs[ref][m])]
                c=result["vs"][ref][m]
                for field,v in zip(("mean","lo","hi"),ci(delta)):
                    compare(c[field],v)
        scores=result["scores"]
        risk=all(scores["Restore"][q]<=scores["N10"][q] for q in ("lowDirections","anyLowPairs","lowPairMeans"))
        if risk!=result["riskNoWorse"]:
            raise ValueError("Wrong risk flag")
        if plan["block"]=="067" and plan["winner"]:
            checks_ok=[]
            for a,margin in (("N10",-.01),(chosen["base"],-.005)):
                checks_ok.extend([result["vs"][a]["N"]["lo"]>margin,result["vs"][a]["W"]["lo"]>.02])
            if (list(result["tests"].values())!=checks_ok or result["passed"]!=all(checks_ok)
                    or result["recommend"]!=(risk and all(checks_ok))):
                raise ValueError("Wrong readout decision")
        elif result["passed"] is not None:
            raise ValueError("Unexpected gate")
    return {"nDirectionsByArm":len(rows),"values":checks,"maxAbsDifference":error}
