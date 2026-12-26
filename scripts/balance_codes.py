"""Descriptive whole-cycle alternative on private estimates, after seeing 071."""
from __future__ import annotations

import argparse
from base64 import b64decode
from collections import Counter
import hashlib
import itertools
import json
from statistics import mean

from bilateral_conventions import agreed_map, invert, repair
from bilateral_io import decode
from compact_probes import actions, play
from compact_analysis import unpack
import compact_study as compact
import deployment_study as deploy
from return_studies import stop_check
from signallab_py import compute_analytical_accuracy, softmax_matrix


def rings(left, right):
    remaining=set(range(8))
    groups=[]
    while remaining:
        pos=min(remaining)
        cycle=[]
        while pos in remaining:
            cycle.append(pos)
            remaining.remove(pos)
            pos=left.index(right[pos])
        if len(cycle)>1:
            groups.append(cycle)
    return groups


def matches(a,b):
    return sum(x==y for x,y in zip(a,b))


def balance(sender,decoder):
    """Use own choices and local estimates only. No oracle or reward lookup."""
    right=invert(decoder)
    start=agreed_map(sender,decoder,"split")
    distinct=8-matches(sender,right)
    if distinct%2 or min(matches(start,sender),matches(start,right))==8-distinct//2:
        return start
    groups=rings(sender,right)
    for mask in range(1,1<<len(groups)):
        chosen={i for j,cycle in enumerate(groups) if (mask>>j)&1 for i in cycle}
        if len(chosen)*2==distinct:
            return tuple(right[t] if t in chosen else sender[t] for t in range(8))
    return start


def ideal():
    left=tuple(range(8))
    changed=Counter()
    checked=0
    for right in itertools.permutations(left):
        if checked%1024==0:
            stop_check()
        before=agreed_map(left,invert(right),"split")
        after=balance(left,invert(right))
        prior=min(matches(before,left),matches(before,right))
        post=min(matches(after,left),matches(after,right))
        if sorted(after)!=list(left) or post<prior:
            raise ValueError("Invalid assignment")
        groups=rings(left,right)
        # Independent feasibility using bitsets of reachable subset sizes.
        possible=1
        for group in groups:
            possible |= possible << len(group)
        m=8-matches(left,right)
        best=(16-m)//2-int(not m%2 and not ((possible>>(m//2))&1))
        if post!=best:
            raise ValueError("Did not attain the ideal bound")
        if before!=after:
            key="+".join(str(len(g)) for g in groups)
            if post!=prior+1:
                raise ValueError("Unexpected non-improvement")
            changed[key]+=1
        checked+=1
    return dict(checked=checked, improved=sum(changed.values()),cycles=dict(changed))


def examine(row,d,arm):
    orig=row["originals"]
    mine=actions(orig[d[0]])[0]
    peer=actions(orig[d[1]])[1]
    p=row["noiseP"]
    a,b=repair(mine),repair(peer)
    v=row["directions"][d]
    if arm=="071":
        after=v["arms"]["Split800"]
        logged=actions(after["probe"]["afterProbe"])
        proof,(y,x)=play(row["seeds"],d,mine,peer,p,800,full_horizon=False)
        if (proof["traceProbe"]!=hashlib.sha256(b64decode(v["trace"],validate=True)).hexdigest()
                or logged!=actions(after["final"]["logits"])):
            raise ValueError("071 probe or endpoint mismatch")
    else:
        length={"Short":350,"Stop800":800}[arm]
        y,x=(unpack(q,length) for q in v[arm]["packed"])
        logged=tuple(map(tuple,v[arm]["actions"]))
    if logged!=(agreed_map(a,y,"split"),invert(agreed_map(x,b,"split"))):
        raise ValueError("Local reconstruction differs")
    # Only the local maps enter the new construction. Actual reference
    # teammates are decoded below, after both new actions are finalized.
    revised=balance(a,y),invert(balance(x,b))
    old_s=softmax_matrix(decode(orig[d[1]],8)[0])
    old_r=softmax_matrix(decode(orig[d[0]],8)[1])
    def score(codes):
        s,r=([[float(v==k) for k in range(8)] for v in code] for code in codes)
        first=compute_analytical_accuracy(s,old_r,p)
        second=compute_analytical_accuracy(old_s,r,p)
        return dict(N=compute_analytical_accuracy(s,r,p),S=first,R=second,W=min(first,second))
    return dict(i=row["i"],d=d,cycles=list(map(len,rings(a,invert(b)))),
                duplicate=(a!=mine or b!=peer),changed=revised!=logged,
                original=score(logged),revised=score(revised))


def summarize(rows,arm):
    groups={}
    for condition,p in (("clean",0.),("noisy",.2)):
        values=[]
        for row in rows:
            stop_check()
            if row["noiseP"]==p:
                values.extend(examine(row,d,arm) for d in ("AB","BA"))
        def delta(v,m):
            return v["revised"][m]-v["original"][m]
        results={}
        for metric in ("N","S","R","W"):
            changes=[delta(v,metric) for v in values]
            results[metric]=dict(gains=sum(x>1e-8 for x in changes),losses=sum(x< -1e-8 for x in changes),
                                 meanGap=mean(changes),worst=min(changes),best=max(changes))
        groups[condition]=dict(nDirections=len(values),metrics=results,changes=[x for x in values if x["changed"]])
    return groups


def build(only_previous=False):
    if not deploy.RECEIPT.exists():
        raise ValueError("Requires sealed 071")
    first=deploy.load_rows(deploy.plan_for(),deploy.PATH)
    output={"ideal":ideal(),"071":summarize(first,"071")}
    if not only_previous:
        if not compact.RECEIPT.exists():
            raise ValueError("Requires sealed 072")
        second=compact.load_rows(compact.plan_for(),compact.PATH)
        for arm in ("Stop800","Short"):
            output[arm]=summarize(second,arm)
    return output


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only-071", action="store_true")
    print(json.dumps(build(ap.parse_args().only_071),indent=2,allow_nan=False))
