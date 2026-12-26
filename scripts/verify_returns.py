"""Independent verifier for hidden returns. Does not call the learner or task simulator."""
from __future__ import annotations

from base64 import b64encode, b64decode
from math import exp, fsum, sqrt
from struct import unpack

from bilateral_design import initial_state


class Draws:
    """Integer-only stream, also used to reconstruct the hidden segment schedule."""
    def __init__(self, team, d, key):
        self.state=initial_state(31*team[d[0]]+team[d[1]], "unannounced-"+d+"-"+key)

    def raw(self):
        mask=2**32-1
        self.state=(self.state+1831565813) & mask
        a=self.state
        b=((a^(a>>15))*(a|1)) & mask
        c=((b + (b^(b>>7))*(b|61)) & mask) ^ b
        return c^(c>>14)

    def index(self, n):
        while True:
            r=self.raw()
            if r < (2**32//n)*n:
                return r%n

    def uniform(self):
        return self.raw()/2**32


def matrices(text):
    blob=b64decode(text,validate=True)
    if len(blob)!=1024 or b64encode(blob).decode()!=text:
        raise ValueError("Inconsistent binary policy")
    scores=unpack("<128d",blob)
    if not all(-100000<v<100000 for v in scores):
        raise ValueError("Nonfinite policy")
    rows=[scores[i:i+8] for i in range(0,128,8)]
    return rows[:8], rows[8:]


def greedy(matrix):
    return [max(range(8),key=row.__getitem__) for row in matrix]


def sample(row, uniform):
    weights=[exp(v-max(row)) for v in row]
    residual=uniform*fsum(weights)
    for j,p in enumerate(weights):
        residual-=p
        if residual<0:
            return j
    return 7


def independent_events(row,d,lengths):
    raw=row["directions"][d]
    gen=Draws(row["teams"],d,"schedule")
    bit=gen.index(2)
    segments=[]
    for i in range(12):
        segments.append([bit,lengths[0]+gen.index(lengths[1]-lengths[0]+1)])
        bit=1-bit
    if raw["schedule"]!=segments:
        raise ValueError("Altered timing")
    gen=Draws(row["teams"],d,"task")
    s0,frozen_r=matrices(row["originals"][d[0]])
    frozen_s,r0=matrices(row["originals"][d[1]])
    s1,r1=matrices(raw["final"]["logits"])
    s=(greedy(s0),greedy(s1))
    r=(greedy(r0),greedy(r1))
    ticks=[]
    for j,(current,n) in enumerate(segments):
        for i in range(n):
            goal=gen.index(8)
            other=gen.index(8)
            u,v=gen.uniform(),gen.uniform()
            offsets=[]
            for _ in range(2):
                noisy=gen.uniform()<row["noiseP"]
                amount=1+gen.index(7)
                offsets.append(amount if noisy else 0)
            x=sample(frozen_s[other],u)
            incoming=(x+offsets[1])%8
            outcomes=[]
            for bank in range(2):
                message=(s[bank][goal]+offsets[0])%8
                reply=sample(frozen_r[message],v)
                outcomes.append((message if current else incoming,int(reply==goal)))
            ticks.append((j,i,current,goal,other,outcomes))
    return s,r,ticks


def reconstruct(spec,s,r,ticks):
    which=[1,1]
    level=[0,0]
    out=[]
    for j,i,new,goal,other,outcomes in ticks:
        if "identity" in spec:
            which=[new,new]
        elif "fixed" in spec:
            which=[spec["fixed"]]*2
        observed,left=outcomes[which[0]]
        prediction=r[which[1]][observed]
        right=int(prediction==(goal if new else other))
        if new:
            left=right
        out.append((j,i,new,*which,left,right))
        if "sender" not in spec:
            continue
        for side,(role,arg,policy,correct) in enumerate((("sender",goal,s,left),("receiver",observed,r,right))):
            if spec["skip_equal"] and policy[0][arg]==policy[1][arg]:
                continue
            next_level=level[side]+1
            if correct:
                next_level=0 if spec["consecutive"] else max(0,level[side]-1)
            if next_level>=spec[role][which[side]]:
                which[side]=1-which[side]
                next_level=0
            level[side]=next_level
    digits=[a+2*b+4*x+8*y for j,i,n,a,b,x,y in out]+[0]
    data=bytes(lo+16*hi for lo,hi in zip(digits[::2],digits[1::2]))
    return out,b64encode(data).decode()


def independent_score(events):
    def average(values):
        return fsum(values)/len(values)
    new=[x for j,i,n,a,b,x,y in events if n]
    old=[(x,y) for j,i,n,a,b,x,y in events if not n]
    n=average(new)
    s,r=map(average,zip(*old))
    decisions=[(j,i,h) for j,i,k,a,b,x,y in events for h in ([x] if k else [x,y])]
    counters={}
    for label,values in (("",[h for _,_,h in decisions]),
                         ("first",[h for j,i,h in decisions if j and not i]),
                         ("first8",[h for j,i,h in decisions if j and i<8]),
                         ("later",[h for j,i,h in decisions if j and i>=8])):
        counters[label or "total"]=average(values)
        counters[label+"Hits" if label else "hits"]=sum(values)
        counters[label+"Cost" if label else "interactions"]=len(values)
    match=sum(m==k for _,_,k,a,b,x,y in events for m in (a,b))
    wrong=sum(a[t]==a[2] and b[t]!=a[t] for a,b in zip(events,events[1:]) if a[0]==b[0] for t in (3,4))
    return dict(N=n,S=s,R=r,W=min(s,r),floor=min(n,s,r),**counters, ticks=len(events), matched=match,
                bank=match/(2*len(events)), falseFlips=wrong, falseRate=wrong/(2*(len(events)-12)))

def verify(plan,records,report,rows):
    checked=tick_count=0
    lookup={(r["i"],r["direction"],r["arm"]):r for r in rows}
    metrics="N S R W floor total first first8 later bank falseRate".split()
    paired={a:[] for a in plan["methods"]}
    n=len(records)
    if n!=len(plan["samples"]) or len(lookup)!=len(rows) or len(rows)!=2*n*len(paired):
        raise ValueError("Incomplete data")
    for i,raw in enumerate(records):
        scores={}
        for d in ("AB","BA"):
            s,r,ticks=independent_events(raw,d,plan["lengths"])
            for name,spec in plan["methods"].items():
                decoded,proof=reconstruct(spec,s,r,ticks)
                if proof!=raw["directions"][d]["traces"][name]:
                    raise ValueError(f"Reward or bank disagreement at {i}/{d}/{name}")
                tick_count+=len(decoded)
                scores[d,name]=q=independent_score(decoded)
                ref=lookup[i,d,name]
                if any(ref[k]!=v for k,v in q.items()):
                    raise ValueError("Direction data differs")
                checked+=len(q)
        for a,seq in paired.items():
            seq.append({k:sum(scores[d,a][k] for d in ("AB","BA"))/2 for k in metrics})
    err=0
    def same(x,y):
        nonlocal checked,err
        if not abs(x-y)<=1e-12:
            raise ValueError("Different numerical result")
        err=max(err,abs(x-y))
        checked+=1
    def means(key,lo,hi):
        values={}
        for arm,seq in paired.items():
            values[arm]={}
            for metric in metrics:
                value=fsum(x[metric] for x in seq[lo:hi])/(hi-lo)
                same(report[key][arm][metric],value)
                values[arm][metric]=value
        return values
    if plan["block"]=="062":
        groups=[means("clean",0,24),means("noisy",24,48)]
        order=[]
        for j,name in enumerate(plan["candidates"]):
            eligible=True
            score=[]
            for group,limit in zip(groups,(.08,.15)):
                known=group["Known"]
                if group[name]["total"]<group["Current"]["total"]+.1 or group[name]["floor"]<known["floor"]-limit:
                    eligible=False
                score.append(known["total"]-group[name]["total"])
            order.append((not eligible,max(score),sum(score),max(plan["methods"][name]["bits"]),j,name))
        candidates=[x[-1] for x in sorted(order) if not x[0]]
        sel=report["selection"]
        if (sel["winner"]!=(candidates[0] if candidates else None) or len(candidates)!=sel["qualified"] or
                [(not x[0],x[-1]) for x in sorted(order)]!=[(r["eligible"],r["arm"]) for r in sel["all"]]):
            raise ValueError("Invalid screened choice")
    else:
        means("scores",0,n)
        winner=plan["winner"] or "Toggle"
        if report["candidate"]!=winner:
            raise ValueError("Winner changed")
        for ref in ("Known","Current","Original","Toggle"):
            for metric in metrics:
                diff=[x[metric]-y[metric] for x,y in zip(paired[winner],paired[ref])]
                center=fsum(diff)/n
                se=sqrt(fsum((x-center)**2 for x in diff)/((n-1)*n))
                h={80:1.9904502102301285,40:2.022690920036761}[n]*se
                got=report["vs"][ref][metric]
                for k,v in (("lo",center-h),("mean",center),("hi",center+h),
                            ("wins",sum(x>0 for x in diff)),("losses",sum(x<0 for x in diff))):
                    same(got[k],v)
        if n==80 and plan["winner"]:
            lower=-.05 if plan["block"]=="063" else -.08
            rules={"Current":{"total":.10,"W":.10},"Known":{"N":lower,"W":lower,"total":lower}}
            checks={a+"_"+k:report["vs"][a][k]["lo"]>cut for a,terms in rules.items() for k,cut in terms.items()}
            if (rules!=report["thresholds"] or checks!=report["tests"] or
                    report["passed"] is not all(checks.values())):
                raise ValueError("Inconsistent decision")
        elif report["passed"] is not None:
            raise ValueError("Decision on an exploratory set")
    return {"checkedTicks":tick_count,"comparedValues":checked,"maxAbsDifference":err}
