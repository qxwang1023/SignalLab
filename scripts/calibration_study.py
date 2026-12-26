"""Freeze, collect, replay or audit the independent switch calibration study."""
from __future__ import annotations

import argparse
from time import monotonic

from audit_bilateral_seeds import TAGS, old_seeds
from bilateral_capacity import samples as capacity_samples
from bilateral_design import DIRS, PHASES, PROTOCOL, ROOT, initial_state, seed_row, stream, trainer
from bilateral_io import CONFIG, decode, save, sources
from calibration_analysis import analyze
from calibration_trials import simulate
from return_controller import controls, grid
from return_studies import STUDIES, create, now, samples as hidden_samples, stop_check, stream_id
from selective_studies import BLOCKS, samples as recall_samples
from study_archive import digest, file_digest, read
from verify_calibration import verify

BLOCK="070"
PATH=ROOT/"runs"/BLOCK
LOCK=CONFIG/(BLOCK+".json")
RECEIPT=CONFIG/(BLOCK+".receipt.json")
EXTRA=("calibration_study.py","calibration_analysis.py","calibration_trials.py","verify_calibration.py",
       "verify_returns.py","return_analysis.py","return_trials.py","return_studies.py","return_controller.py",
       "analyze_bilateral.py","bilateral_capacity.py","selective_studies.py","audit_bilateral_seeds.py")


def samples():
    return [{"teams":{"A":start+10*i,"B":start+2000+10*i},"noiseP":p}
            for start,p in [(510001,0.0),(520001,0.2)] for i in range(40)]


def reserve():
    teams,directions,states,_=old_seeds()
    def add(group,x):
        if x in group:
            raise ValueError(f"Initial state or seed reuse: {x}")
        group.add(x)
    def check(row,hidden=False):
        for t,seed in row.items():
            add(teams,seed)
            for tag in TAGS:
                add(states,initial_state(seed,t+"-"+tag))
        for d in DIRS:
            add(directions,stream(row,d)[0])
            for phase in PHASES:
                add(states,initial_state(*stream(row,d,phase)))
            if hidden:
                for sub in ("schedule","task"):
                    add(states,initial_state(*stream_id(row,d,sub)))
    for b,n in [("pilot",PROTOCOL["seeds"]["pilotPairs"])]+[(b,k["n"]) for b,k in PROTOCOL["blocks"].items()]:
        for i in range(n):
            check(seed_row(b,i))
    for b in ("060","061"):
        for x in capacity_samples(b):
            check(x)
    for b in STUDIES:
        for r in hidden_samples(b):
            check(r["teams"],True)
    for b in BLOCKS:
        for x in recall_samples(b):
            check(x)
    for r in samples():
        check(r["teams"],True)
    return {"newPairs":80,"teamSeedsChecked":len(teams),"initialStatesChecked":len(states),"collisions":0}


def definition():
    cases={f"{name}-{train}-{test}":{"lengths":ranges,"train":train/100,"test":test/100}
           for name,ranges in (("long",[64,192]),("short",[8,24])) for train in (0,20) for test in (0,20)}
    fixed={a:rule for a,rule in controls().items() if a!="Original"}
    fixed.update({a:grid()[a] for a in ("Conflict2","Conflict3")})
    bits={a:rule["bits"][0] for a,rule in fixed.items()}
    bits.update(Cal1=52,Track=60)
    return {"schema":"calibrated-switches-1","block":BLOCK,"samples":samples(),"n":80,
            "protocol":file_digest(CONFIG/"calibration.md"),
            "previous":{b:digest(read(CONFIG/(b+".receipt.json"))) for b in STUDIES},
            "controls":fixed,"arms":list(bits),"bits":bits,"cases":cases,"directions":list(DIRS),
            "pretrain":15000,"adapt":5000,"config":trainer("049"),
            "adaptation":read(CONFIG/"059.json")["methods"]["Ease16"],
            "sourceSha256":{**sources("049"),**{f:file_digest(ROOT/"scripts"/f) for f in EXTRA}}}


def plan_for():
    plan=read(LOCK)
    if not plan["registeredUtc"] or digest({k:v for k,v in plan.items() if k!="registeredUtc"})!=digest(definition()):
        raise ValueError("Calibration plan or sources changed")
    if RECEIPT.exists() and digest(plan)!=read(RECEIPT)["plan"]:
        raise ValueError("Calibration receipt references a different plan")
    return plan


def manifest(plan):
    return {"schema":plan["schema"],"n":80,"block":BLOCK,"plan":digest(plan),
            "arms":plan["arms"],"cases":list(plan["cases"]),"perPairBranches":4}


def read_rows(plan,folder,partial=False):
    if (digest(plan)!=digest(read(folder/"config_used.json")) or
            digest(manifest(plan))!=digest(read(folder/"run_manifest.json"))):
        raise ValueError("Different deployment or samples")
    doc=read(folder/"results.json")
    rows=doc["records"]
    if (set(doc)!={"plan","records"} or doc["plan"]!=digest(plan) or type(rows) is not list or
            len(rows)>80 or not partial and len(rows)!=80):
        raise ValueError("Invalid calibration record count or provenance")
    expected=read(RECEIPT)["rows"] if RECEIPT.exists() else None
    for i,row in enumerate(rows):
        values={k:row[k] for k in ("teams","noiseP")}
        sha=digest({k:v for k,v in row.items() if k!="sha256"})
        if (type(row["i"]) is not int or row["i"]!=i or digest(values)!=digest(plan["samples"][i])
                or row["sha256"]!=sha or expected is not None and expected[i]!=sha):
            raise ValueError("Calibration record mismatch")
        if set(row["directions"])!=set(DIRS) or set(row["originals"])!={"A","B"}:
            raise ValueError("Invalid teams")
        for text in row["originals"].values():
            decode(text,8)
        for d,rec in row["directions"].items():
            for k,ep in (("previous",4000),("final",5000)):
                point=rec[k]
                if (type(point["hits"]) is not int or not 0<=point["hits"]<=ep or
                        type(point["ep"]) is not int or point["ep"]!=ep or
                        type(point["rng"]) is not int or not 0<=point["rng"]<2**32):
                    raise ValueError("Invalid adaptation snapshot")
                decode(point["logits"],8)
            diff=rec["final"]["hits"]-rec["previous"]["hits"]
            if not 0<=diff<=1000 or rec["fast"] is not (diff>=900):
                raise ValueError("Inconsistent calibration bit")
            cases={key for key,case in plan["cases"].items() if case["train"]==row["noiseP"]}
            if set(rec["branches"])!=cases or any(set(b["traces"])!=set(plan["arms"]) for b in rec["branches"].values()):
                raise ValueError("Incomplete visits")
    return rows


def retrain(plan,rows):
    for i,row in enumerate(rows):
        stop_check()
        if digest(simulate(plan,i))!=digest(row):
            raise ValueError(f"Fresh calibration training differed at {i}")
        stop_check()
    print("Matched fresh training",len(rows),flush=True)


def run(plan,resume,seconds,limit):
    if not 0<seconds<=120 or limit is not None and limit<1:
        raise ValueError("Invalid batch")
    if RECEIPT.exists() or PATH.is_symlink() or PATH.resolve()!=ROOT.resolve()/"runs"/BLOCK:
        raise ValueError("Output is sealed or redirected")
    start=monotonic()
    if resume:
        rows=read_rows(plan,PATH,partial=True)
        retrain(plan,rows)
    else:
        if PATH.exists() and any(PATH.iterdir()):
            raise ValueError("Use an empty output")
        rows=[]
        save(PATH/"config_used.json",plan,pretty=True)
        save(PATH/"run_manifest.json",manifest(plan),pretty=True)
        save(PATH/"results.json",{"plan":digest(plan),"records":[]})
    n0=len(rows)
    # The verified prefix may cost more than the requested batch on a slow laptop.
    # Always allow one new complete row before yielding again.
    for i in range(n0,80):
        stop_check()
        if i>n0 and monotonic()-start>=seconds or limit is not None and i-n0>=limit:
            break
        row=simulate(plan,i)
        rows.append(row)
        save(PATH/"results.json",{"plan":digest(plan),"records":rows})
        print("070",len(rows),"/ 80",row["sha256"][:12],flush=True)
        if sum(p.stat().st_size for p in PATH.glob("*.json"))>=8_000_000:
            raise ValueError("Calibration data size limit")
        stop_check()
    print("Saved",len(rows),f"in {monotonic()-start:.1f}s")


def audit(seal=False):
    stop_check()
    plan=plan_for()
    rows=read_rows(plan,PATH)
    if seal:
        if RECEIPT.exists():
            raise FileExistsError(RECEIPT)
        retrain(plan,rows)
    result,table=analyze(plan,rows)
    checked=verify(plan,rows,result,table)
    receipt={"plan":digest(plan),"rows":[r["sha256"] for r in rows],
             "result":digest(result),"verification":digest(checked)}
    stop_check()
    if seal:
        create(RECEIPT,{"checkedUtc":now(),**receipt})
    saved=read(RECEIPT)
    if digest({k:v for k,v in saved.items() if k!="checkedUtc"})!=digest(receipt):
        raise ValueError("Unverified calibration result")
    return result,checked,table


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=("reserve","register","run","seal","check","replay"))
    ap.add_argument("--seconds",type=int,default=102)
    ap.add_argument("--resume",action="store_true")
    ap.add_argument("--limit",type=int)
    args=ap.parse_args()
    stop_check()
    if args.action in ("reserve","register"):
        print(reserve())
        if args.action=="register":
            if PATH.exists() and any(PATH.iterdir()):
                raise ValueError("Register before training")
            create(LOCK,{**definition(),"registeredUtc":now()})
            print("Registered 070",digest(plan_for()))
    elif args.action=="run":
        run(plan_for(),args.resume,args.seconds,args.limit)
    elif args.action=="replay":
        if not RECEIPT.exists():
            raise ValueError("Seal before final replay")
        plan=plan_for()
        retrain(plan,read_rows(plan,PATH))
    else:
        result,checked,_=audit(args.action=="seal")
        for case,s in result["cases"].items():
            print(case,s["fastDirections"],*(f"{arm}={100*x['total']:.3f}" for arm,x in s["scores"].items()))
        print("Checked",checked,"gates",result["decisions"])
    stop_check()


if __name__=="__main__":
    main()
