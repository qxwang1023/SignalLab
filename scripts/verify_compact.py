"""Verify the packed learner with the original full counters and a second channel model."""
from __future__ import annotations

import hashlib
from math import fsum, exp

from bilateral_design import initial_state,stream
from verify_bilateral import ci, correct, require, unpack
from verify_conventions import Stream, best, convention, fix, inverse, top

ARMS=("Full","Stop800","Short")
FIELDS=("N","S","R","W","success")


def close(x,y):
    require(type(x) in (float,int) and abs(x-y)<2e-10, "Compact expectation mismatch")


def full_counters(old, scores, length):
    # A reference score row has one of two possible common levels. Recover
    # the excess over the current level without using any compressed code.
    bits=6+(2*length).bit_length()
    result=0
    for i,row in enumerate(scores):
        m=best(scores,i)
        level=row[(i+1)%8] if m==i else row[i]+1
        credit=row[m]-level
        require(0<=credit<=2*length,"Bad counter credit")
        for j,value in enumerate(row):
            if j!=m:
                require(value==level-int((j-i)%8 < (m-i)%8),"Invalid full table shape")
        result += (credit*64+8*m+old[i]) << (i*bits)
    return result.to_bytes(bits,"little").hex()


def check_play(points, data, a, b, length, full=None):
    send=[[0]*8 for _ in range(8)]
    receive=[[0]*8 for _ in range(8)]
    trace=bytearray()
    hits=0
    for t,(goal,offset,stamp) in enumerate(points):
        if t==2*length:
            x=inverse(fix([best(receive,i) for i in range(8)]))
            y=inverse(fix([best(send,i) for i in range(8)]))
            m=convention(a,y,"split")
            n=inverse(convention(x,b,"split"))
            require([m,n]==data["actions"],"Nonlocal choice at handoff")
            require([full_counters(a,send,length),full_counters(b,receive,length)]==data["packed"],
                    "Corrupt packed counters")
            require(data["traceProbe"]==hashlib.sha256(trace).hexdigest() and
                    data["hitsProbe"]==hits and data["stateProbe"]==points[t-1][2],"Probe disagreement")
            if full:
                unknown=[sum(max(row)<=0 for row in matrix) for matrix in (send,receive)]
                require(full["unresolved"]==unknown,"Hidden uncertainty")
                # This is a handoff prior to any gradient updates.
                u,v=unpack(full["afterProbe"],8)
                require(top(u)==m and top(v)==n,"Invalid Full handoff")
                for j,code in enumerate(m+n):
                    for k,value in enumerate((u+v)[j]):
                        close(value,(exp(5) if k==code else 1)/(exp(5)+7))
        signal=a[goal] if t<length else best(send,goal) if t<2*length else m[goal]
        seen=(signal+offset)%8
        choice=best(receive,seen) if t<length else b[seen] if t<2*length else n[seen]
        reward=int(choice==goal)
        if t<length:
            receive[seen][choice]+=3*reward-1
        elif t<2*length:
            send[goal][signal]+=3*reward-1
        trace.extend((goal,signal,seen,choice))
        hits+=reward
        if t==1599:
            require(data["hits1600"]==hits,"Bad mid-point")
    require(data["state"]==points[-1][2] and data["trace"]==hashlib.sha256(trace).hexdigest()
            and hits==data["hits"],"Post-probe play mismatch")
    return m,n,int(x!=a or y!=b),int(n!=inverse(m))


def verify(plan, records, result, table, length, check_stop):
    require(plan["lengths"]=={"Short":length,"Stop800":800} and length==350,"Wrong length")
    gates={"N":-.005,"W":-.005,"success":.01}
    require(plan["gates"]==gates and plan["packedBytes"]=={"Full":131,"Short":16,"Stop800":17},
            "Wrong primary limits or costs")
    require(len(records)==result["n"]==240 and result["length"]==length,"Wrong study size")
    scores={(v["i"],v["direction"],v["arm"]):v for v in table}
    require(len(scores)==len(table)==1440,"Missing or duplicate direction")
    for i,row in enumerate(records):
        check_stop()
        p=0. if i<120 else .2
        require(p==row["noiseP"] and row["i"]==i,"Shifted observation")
        original={tag:unpack(v,8) for tag,v in row["originals"].items()}
        for d in ("AB","BA"):
            ref=row["directions"][d]
            rng=Stream(initial_state(*stream(row["seeds"],d)))
            # With the symmetric channel, sending symbol zero exposes the
            # offset. Draw once, then replay that same environment in each arm.
            points=[(*rng.episode(0,p),rng.state) for _ in range(5000)]
            a=fix(top(original[d[0]][0]))
            b=fix(top(original[d[1]][1]))
            o_s,o_r=original[d[1]][0],original[d[0]][1]
            full=ref["Full"]
            final=full["final"]
            require(final["rng"]==points[-1][2],"Stale full stream")
            baseline=list(map(top,unpack(final["logits"],8)))
            per_arm={"Stop800":check_play(points,ref["Stop800"],a,b,800,full["probe"]),
                     "Short":check_play(points,ref["Short"],a,b,length)}
            per_arm["Full"]=(*baseline,*per_arm["Stop800"][2:])
            for arm,(m,n,error,disagree) in per_arm.items():
                s,r=([[int(j==v) for j in range(8)] for v in codes] for codes in (m,n))
                x,y=correct(s,o_r,p),correct(o_s,r,p)
                val=scores[i,d,arm]
                sm=ref["Stop800"] if arm=="Full" else ref[arm]
                hits=final["hits"] if arm=="Full" else sm["hits"]
                for key,want in dict(S=x,R=y,W=min(x,y),N=correct(s,r,p),success=hits/5000).items():
                    close(val[key],want)
                for key,want in dict(probes=2*length if arm=="Short" else 1600,
                        adaptive={"Full":5000,"Stop800":1600,"Short":2*length}[arm],
                        probeHits=sm["hitsProbe"],hits1600=sm["hits1600"],hits=hits,noiseP=p,
                        A=row["seeds"]["A"],B=row["seeds"]["B"],different=int([m,n]!=baseline),
                        estimateError=error,disagreement=disagree,miss=int(n!=inverse(m))).items():
                    require(val[key]==want,"Wrong direction field "+key)
    success=True
    safe=True
    for label,start in (("clean",0),("noisy",120)):
        group=result["cohorts"][label]
        cases={}
        for arm in ARMS:
            rows=[scores[i,d,arm] for i in range(start,start+120) for d in ("AB","BA")]
            pairs=[rows[i:i+2] for i in range(0,240,2)]
            item=group["scores"][arm]
            for k in FIELDS:
                close(item[k],fsum(v[k] for v in rows)/240)
            close(item["minW"],min(v["W"] for v in rows))
            close(item["first1600"],fsum(v["hits1600"] for v in rows)/384000)
            close(item["duringProbes"],fsum(v["probeHits"] for v in rows)/(240*rows[0]["probes"]))
            for key in ("different","estimateError","disagreement","miss"):
                require(item[key]==sum(v[key] for v in rows),"Incorrect count")
            require(item["pairsWithMiss"]==sum(a["miss"] or b["miss"] for a,b in pairs),"Bad pair count")
            require(item["lowDirections"]==sum(v["W"]<=.125 for v in rows)
                and item["anyLowPairs"]==sum(min(a["W"],b["W"])<=.125 for a,b in pairs)
                and item["lowPairMeans"]==sum(a["W"]+b["W"]<=.25 for a,b in pairs),"Incorrect low counts")
            cases[arm]={k:[(a[k]+b[k])*.5 for a,b in pairs] for k in FIELDS}
        for key,a,b in (("primary","Short","Full"),("freeze","Stop800","Full"),("duration","Short","Stop800")):
            chosen=group["comparisons"][key]
            risk=all(group["scores"][a][v]<=group["scores"][b][v]
                     for v in ("lowDirections","anyLowPairs","lowPairMeans"))
            require(chosen["riskNoWorse"]==risk,"Wrong risk direction")
            conditions={}
            for m in FIELDS:
                delta=[x-y for x,y in zip(cases[a][m],cases[b][m])]
                ref=ci(delta)
                for z,value in zip(("mean","lo","hi"),ref):
                    close(chosen["paired"][m][z],value)
                if key=="primary" and m in gates:
                    conditions[m]=ref[1]>gates[m]
            require(chosen["passed"]==conditions,"Bad interval decision")
            if key=="primary":
                require(chosen["both"]==all(conditions.values()),"Invalid joint test")
                success=success and all(conditions.values())
                safe=safe and risk
    require(result["passed"]==success and result["riskNoWorse"]==safe
            and result["recommend"]==(success and safe and plan["cleanScreen"] and length<800),
            "Wrong recommendation")
    return dict(directions=480,scoreRows=1440,compactInteractions=480*5000*2,
                matchedFullProbeInteractions=480*1600,uniqueEnvironmentSteps=480*5000)
