"""Register, run, audit and deterministically replay unannounced returns."""
from __future__ import annotations

import argparse
from base64 import b64decode
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic

from audit_bilateral_seeds import TAGS, old_seeds
from bilateral_capacity import SEEDS, samples as capacity_samples
from bilateral_design import DIRS, PHASES, PROTOCOL, ROOT, initial_state, seed_row, stream, trainer
from bilateral_io import CONFIG, decode, save, sources
from return_analysis import analyze
from return_controller import controls, grid
from return_trials import run_pair, stream_id
from study_archive import digest, file_digest, read
from verify_returns import verify

STUDIES = {"062":(300001,48), "063":(310001,80), "064":(320001,80), "065":(330001,40), "066":(340001,40)}
STOP = ROOT / "STOP_REQUESTED"
EXTRA = ("analyze_bilateral.py","return_controller.py","return_trials.py","return_analysis.py",
         "verify_returns.py","return_studies.py")
SCHEMA = "unannounced-returns-1"


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def stop_check():
    if STOP.exists():
        raise InterruptedError("STOP_REQUESTED")


def samples(block):
    start,n=STUDIES[block]
    return [{"teams":{"A":start+10*i,"B":start+2000+10*i},
             "noiseP":.2 if block in ("064","066") or (block=="062" and i>=24) else 0.0}
            for i in range(n)]


def reserve():
    seen,directions,states,_=old_seeds()
    def add(items,v):
        if v in items:
            raise ValueError(f"Seed collision {v}")
        items.add(v)
    def add_sample(row,new=False):
        for t,seed in row.items():
            add(seen,seed)
            for tag in TAGS:
                add(states,initial_state(seed,f"{t}-{tag}"))
        for d in DIRS:
            add(directions,stream(row,d)[0])
            if new:
                for name in ("schedule","task"):
                    add(states,initial_state(*stream_id(row,d,name)))
            for phase in PHASES:
                add(states,initial_state(*stream(row,d,phase)))
    for b,n in [("pilot",PROTOCOL["seeds"]["pilotPairs"])]+[(b,p["n"]) for b,p in PROTOCOL["blocks"].items()]:
        for i in range(n):
            add_sample(seed_row(b,i))
    for b in SEEDS:
        for teams in capacity_samples(b):
            add_sample(teams)
    for b in STUDIES:
        for spec in samples(b):
            add_sample(spec["teams"],True)
    return {"newPairs":sum(n for start,n in STUDIES.values()),"collisions":0,
            "totalCheckedTeamSeeds":len(seen),"totalCheckedInitialStates":len(states)}


def definition(block):
    control=controls()
    candidates=grid()
    code={**sources("049"), **{name:file_digest(ROOT/"scripts"/name) for name in EXTRA}}
    design={"schema":SCHEMA, "block":block, "allSamples":digest({k:samples(k) for k in STUDIES}),
            "samples":samples(block), "observations":"local input, own banks, own reward",
            "pretrain":15000,"adapt":5000,"directions":list(DIRS),
            "lengths":[8,24] if block in ("065","066") else [64,192],
            "segments":12, "config":trainer("049"),"adaptation":read(CONFIG/"059.json")["methods"]["Ease16"],
            "protocol":file_digest(CONFIG/"returns.md"),"sourceSha256":code,
            "adaptationSource":digest(read(CONFIG/"059.receipt.json"))}
    if block=="062":
        design.update(methods={**control, **candidates},candidates=list(candidates),winner=None)
    else:
        proof=read(CONFIG/"062.receipt.json")
        screen=plan_for("062")
        if proof["plan"]!=digest(screen):
            raise ValueError("Invalid development reference")
        winner=proof["winner"]
        if winner:
            control[winner]=candidates[winner]
        design.update(methods=control,candidates=[],winner=winner,selection=digest(proof))
    return design


def plan_for(block):
    plan=read(CONFIG/f"{block}.json")
    actual={k:v for k,v in plan.items() if k!="registeredUtc"}
    if digest(actual)!=digest(definition(block)) or not plan["registeredUtc"]:
        raise ValueError("Modified return plan or implementation")
    receipt=CONFIG/f"{block}.receipt.json"
    if receipt.exists() and read(receipt)["plan"]!=digest(plan):
        raise ValueError("Return plan disagrees with its archive")
    return plan


def create(path, obj):
    import json
    with path.open("x",encoding="utf-8",newline="\n") as f:
        f.write(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n")


def manifest(plan):
    return {"schema":SCHEMA,"block":plan["block"],"plan":digest(plan),"arms":list(plan["methods"]),
            "n":len(plan["samples"]),"record":"Each byte covers two ticks. Low nibble first. See returns.md."}


def validate_row(row,plan,i):
    if set(row)!={"i","teams","noiseP","originals","directions","sha256"}:
        raise ValueError("Extra or missing record field")
    if type(row["i"]) is not int or row["i"]!=i or digest({k:row[k] for k in ("teams","noiseP")})!=digest(plan["samples"][i]):
        raise ValueError("Invalid sample identity")
    if digest({k:v for k,v in row.items() if k!="sha256"})!=row["sha256"]:
        raise ValueError("Altered return record")
    if set(row["originals"])!={"A","B"} or set(row["directions"])!=set(DIRS):
        raise ValueError("Incomplete teams or directions")
    for code in row["originals"].values():
        decode(code,8)
    for d in DIRS:
        series=row["directions"][d]
        if set(series)!={"final","schedule","traces"} or set(series["traces"])!=set(plan["methods"]):
            raise ValueError("Incomplete traces")
        final=series["final"]
        if (set(final)!={"ep","hits","rng","logits"} or type(final["ep"]) is not int or final["ep"]!=5000
                or type(final["hits"]) is not int or not 0<=final["hits"]<=5000
                or type(final["rng"]) is not int or not 0<=final["rng"]<2**32):
            raise ValueError("Invalid pre-swap joint record")
        decode(final["logits"],8)
        seg=series["schedule"]
        lo,hi=plan["lengths"]
        if len(seg)!=12 or any(type(bit) is not int or bit not in (0,1) or type(n) is not int or
                               not lo<=n<=hi or (j and seg[j-1][0]==bit) for j,(bit,n) in enumerate(seg)):
            raise ValueError("Invalid segment schedule")
        ticks=sum(n for _,n in seg)
        for trace in series["traces"].values():
            packed=b64decode(trace,validate=True)
            if len(packed)!=(ticks+1)//2 or ticks%2 and packed[-1]>>4:
                raise ValueError("Invalid trace")


def read_run(folder,plan,partial=False):
    if digest(read(folder/"config_used.json"))!=digest(plan):
        raise ValueError("Settings changed")
    if digest(read(folder/"run_manifest.json"))!=digest(manifest(plan)):
        raise ValueError("Run index changed")
    data=read(folder/"results.json")
    if set(data)!={"plan","records"} or data["plan"]!=digest(plan):
        raise ValueError("Different return study")
    rows=data["records"]
    n=len(plan["samples"])
    if type(rows) is not list or len(rows)>n or len(rows)<n and not partial:
        raise ValueError("Invalid number of records")
    lock=CONFIG/f"{plan['block']}.receipt.json"
    hashes=read(lock)["rows"] if lock.exists() else None
    for i,row in enumerate(rows):
        validate_row(row,plan,i)
        if hashes is not None and row["sha256"]!=hashes[i]:
            raise ValueError("Record disagrees with archive")
    return data

def run(plan, folder, resume, seconds, limit=None):
    if not 0<seconds<=145 or limit is not None and limit<=0:
        raise ValueError("Invalid batch limits")
    if (CONFIG/f"{plan['block']}.receipt.json").exists():
        raise ValueError("Archive is sealed")
    if folder.is_symlink() or folder.resolve().parent!=(ROOT/"runs").resolve():
        raise ValueError("Invalid output directory")
    if resume:
        data=read_run(folder,plan,partial=True)
    else:
        if folder.exists() and any(folder.iterdir()):
            raise ValueError("Nonempty directory")
        data={"plan":digest(plan),"records":[]}
        save(folder/"config_used.json",plan,pretty=True)
        save(folder/"run_manifest.json",manifest(plan),pretty=True)
        save(folder/"results.json",data)
    start=monotonic()
    rows=data["records"]
    n0=len(rows)
    for i in range(n0,len(plan["samples"])):
        stop_check()
        if monotonic()-start>=seconds or limit is not None and i-n0>=limit:
            break
        row=run_pair(plan,i)
        validate_row(row,plan,i)
        rows.append(row)
        save(folder/"results.json",data)
        stop_check()
        print(plan["block"],len(rows),"/",len(plan["samples"]),row["sha256"][:12],flush=True)
        size=sum(p.stat().st_size for b in STUDIES for p in (ROOT/"runs"/b).glob("*.json"))
        if size>=22_000_000:
            raise ValueError("Return data cap reached")
    print(f"Saved {len(rows)} of {len(plan['samples'])} in {monotonic()-start:.1f}s")


def audit(plan, folder, seal=False):
    rows=read_run(folder,plan)["records"]
    summary,table=analyze(plan,rows)
    check=verify(plan,rows,summary,table)
    receipt={"plan":digest(plan),"rows":[r["sha256"] for r in rows],"result":digest(summary),
             "verification":digest(check),"winner":summary.get("selection",{}).get("winner",plan["winner"])}
    path=CONFIG/f"{plan['block']}.receipt.json"
    if seal:
        stop_check()
        if folder.resolve()!=(ROOT/"runs"/plan["block"]).resolve():
            raise ValueError("Unexpected run directory")
        create(path,{"checkedUtc":now(),**receipt})
    if path.exists():
        stored=read(path)
        if digest({k:v for k,v in stored.items() if k!="checkedUtc"})!=digest(receipt):
            raise ValueError("Return study disagrees with receipt")
    return summary,check,table


def replay(plan):
    lock=read(CONFIG/f"{plan['block']}.receipt.json")
    if len(lock["rows"])!=len(plan["samples"]):
        raise ValueError("Incomplete receipt")
    for i,expected in enumerate(lock["rows"]):
        stop_check()
        row=run_pair(plan,i)
        if row.pop("sha256")!=expected or digest(row)!=expected:
            raise ValueError(f"Trajectory replay failed at {i}")
        stop_check()
    print("Matched full retraining",plan["block"],len(lock["rows"]))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("reserve","register","run","check","seal","replay"))
    parser.add_argument("block",nargs="?",choices=tuple(STUDIES))
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--seconds",type=int,default=100)
    parser.add_argument("--limit",type=int)
    args=parser.parse_args()
    stop_check()
    if args.action=="reserve":
        print(reserve())
        return
    block=args.block
    if block is None:
        parser.error("Study number required")
    folder=ROOT/"runs"/block
    if args.action=="register":
        print(reserve())
        if folder.exists() and any(folder.iterdir()):
            raise ValueError("Register before collecting data")
        design=definition(block)
        create(CONFIG/f"{block}.json",{**design,"registeredUtc":now()})
        print("Registered",block,digest(plan_for(block)))
        return
    plan=plan_for(block)
    if args.action=="run":
        run(plan,folder,args.resume,args.seconds,args.limit)
    elif args.action=="replay":
        replay(plan)
    else:
        summary,check,_=audit(plan,folder,seal=args.action=="seal")
        print("Verified",block,check,"winner",summary.get("selection",{}).get("winner",plan["winner"]))
        if block=="062":
            for group in ("clean","noisy"):
                for arm,x in summary[group].items():
                    print(group,arm," ".join(f"{k}={100*x[k]:.2f}" for k in ("total","N","W","floor")))
        else:
            for arm,x in summary["scores"].items():
                print(arm," ".join(f"{k}={100*v:.2f}" for k,v in x.items()))
            print("Gates",summary.get("tests"))
    stop_check()


if __name__=="__main__":
    main()
