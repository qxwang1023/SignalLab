"""Register, run and check frozen selective sender recall on fresh team seeds."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone

from audit_bilateral_seeds import TAGS, old_seeds
from bilateral_capacity import plan_for as capacity_plan, samples as capacity_samples
from bilateral_design import DIRS, ROOT, PROTOCOL, PHASES, initial_state, seed_row, stream, trainer
import bilateral_io as io
from return_studies import create, samples as hidden_samples, stream_id, STUDIES as HIDDEN, stop_check
from run_bilateral import execute, run_pair
from selective_analysis import BASES, analyze, choices
from study_archive import read, file_digest, digest
from verify_selective import verify

BLOCKS={"067":(410001,120,4,0.0),"068":(420001,40,4,0.2),"069":(430001,40,8,0.0)}
PLAN=io.CONFIG/"recall.design.json"
SELECTION=io.CONFIG/"recall.selection.json"


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def samples(block):
    base,n,_,_=BLOCKS[block]
    return [{"A":base+i*10,"B":base+2000+i*10} for i in range(n)]


def reserve():
    teams,directions,states,_=old_seeds()
    def enter(group,code):
        if code in group:
            raise ValueError(f"Unexpected seed reuse {code}")
        group.add(code)
    def add(values,hidden=False):
        for t,seed in values.items():
            enter(teams,seed)
            for tag in TAGS:
                enter(states,initial_state(seed,t+"-"+tag))
        for d in DIRS:
            enter(directions,stream(values,d)[0])
            for key in PHASES:
                enter(states,initial_state(*stream(values,d,key)))
            if hidden:
                for name in ("schedule","task"):
                    enter(states,initial_state(*stream_id(values,d,name)))
    for b,n in [("pilot",PROTOCOL["seeds"]["pilotPairs"])]+[(b,p["n"]) for b,p in PROTOCOL["blocks"].items()]:
        for i in range(n):
            add(seed_row(b,i))
    for b in ("060","061"):
        for item in capacity_samples(b):
            add(item)
    for b in HIDDEN:
        for spec in hidden_samples(b):
            add(spec["teams"],True)
    for b in BLOCKS:
        for item in samples(b):
            add(item)
    return {"freshPairs":sum(len(samples(k)) for k in BLOCKS),"teamSeedsChecked":len(teams),
            "initialStatesChecked":len(states),"collisions":0}


def design():
    extra=("analyze_bilateral.py","verify_bilateral.py","selective_analysis.py","verify_selective.py",
           "selective_studies.py","return_studies.py","bilateral_capacity.py")
    code={**io.sources("049"),**{n:file_digest(ROOT/"scripts"/n) for n in extra}}
    return {"schema":"selective-sender-1","protocol":file_digest(io.CONFIG/"selective_recall.md"),
            "sourceSha256":code,"conditions":{b:list(dim) for b,dim in BLOCKS.items()},
            "grid":choices(),"development":"060","earlierEvidence":digest(read(io.CONFIG/"060.receipt.json"))}


def checked_design():
    lock=read(PLAN)
    if digest({k:v for k,v in lock.items() if k!="registeredUtc"})!=digest(design()):
        raise ValueError("Selective recovery design changed")
    return lock


def screen(seal=False):
    lock=checked_design()
    prior=capacity_plan("060")
    records=io.load(ROOT/"runs/060",prior)["records"]
    result,rows=analyze(prior,records,development=True)
    verdict=verify(prior,records,result,rows)
    selection={"design":digest(lock),"result":digest(result),"checked":digest(verdict),"selection":result["selection"]}
    if seal:
        stop_check()
        create(SELECTION,{**selection,"checkedUtc":now()})
    saved=read(SELECTION)
    if digest({k:v for k,v in saved.items() if k!="checkedUtc"})!=digest(selection):
        raise ValueError("Selective recall choice changed")
    return result,verdict,rows


def definition(block):
    lock=checked_design()
    selected=read(SELECTION)
    if selected["design"]!=digest(lock):
        raise ValueError("Invalid locked choice")
    winner=selected["selection"]["winner"]
    spec=choices()[winner or "UL10@75"]
    _,n,k,p=BLOCKS[block]
    base=read(io.CONFIG/"049.json")
    return {"schema":io.FORMAT,"block":block,"protocol":digest(lock),"prior":digest(selected),
            "winner":winner,"selected":spec,"n":n,"config":dict(trainer("049"),K=k,noiseP=p),
            "seeds":samples(block),"directions":list(DIRS),"steps":[0,500,2000,5000],
            "pretrain":15000,"sourceSha256":lock["sourceSha256"],"arms":list(BASES),
            "methods":{a:base["methods"][a] for a in BASES}}


def plan_for(block):
    plan=read(io.CONFIG/f"{block}.json")
    if digest({k:v for k,v in plan.items() if k!="registeredUtc"})!=digest(definition(block)):
        raise ValueError(f"Incorrect selective plan {block}")
    path=io.CONFIG/f"{block}.receipt.json"
    if path.exists() and read(path)["plan"]!=digest(plan):
        raise ValueError("Selective plan reference mismatch")
    return plan


def audit(block,seal=False):
    plan=plan_for(block)
    data=io.load(ROOT/"runs"/block,plan)
    result,rows=analyze(plan,data["records"])
    checked=verify(plan,data["records"],result,rows)
    receipt={"plan":digest(plan),"rows":[r["sha256"] for r in data["records"]],
             "result":digest(result),"verification":digest(checked)}
    path=io.CONFIG/f"{block}.receipt.json"
    if seal:
        stop_check()
        create(path,{**receipt,"checkedUtc":now()})
    proof=read(path)
    if digest({k:v for k,v in proof.items() if k!="checkedUtc"})!=digest(receipt):
        raise ValueError("Selective receipt mismatch")
    return result,checked,rows


def replay(block):
    plan=plan_for(block)
    proof=read(io.CONFIG/f"{block}.receipt.json")
    if len(proof["rows"])!=plan["n"]:
        raise ValueError("Invalid replay reference")
    for i,expected in enumerate(proof["rows"]):
        stop_check()
        obs=run_pair(plan,i)
        if obs.pop("sha256")!=expected or digest(obs)!=expected:
            raise ValueError(f"Selective replay failed at {i}")
        stop_check()
    print("Full training replay matched",block,plan["n"])


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=("reserve","freeze","select","register","run","seal","check","replay"))
    ap.add_argument("block",nargs="?",choices=tuple(BLOCKS))
    ap.add_argument("--seconds",type=int,default=105)
    ap.add_argument("--resume",action="store_true")
    ap.add_argument("--limit",type=int)
    args=ap.parse_args()
    stop_check()
    if args.action in ("reserve","freeze"):
        print(reserve())
        if args.action=="freeze":
            create(PLAN,{**design(),"registeredUtc":now()})
            print("Locked design",digest(checked_design()))
        return
    if args.action=="select":
        result,check,_=screen(True)
        print("Selection",result["selection"]["winner"],result["selection"]["qualified"],check)
        for name,score in result["scores"].items():
            print(name,*[round(100*score[k],3) for k in ("N","S","R","W")],score["lowDirections"])
        return
    b=args.block
    if not b:
        ap.error("Study number required")
    folder=ROOT/"runs"/b
    if args.action=="register":
        if folder.exists() and any(folder.iterdir()):
            raise ValueError("Must register before training")
        screen()
        create(io.CONFIG/f"{b}.json",{**definition(b),"registeredUtc":now()})
        print("Registered",b,digest(plan_for(b)))
    elif args.action=="run":
        if (io.CONFIG/f"{b}.receipt.json").exists() or folder.is_symlink():
            raise ValueError("Cannot train into a sealed or redirected directory")
        execute(folder,plan_for(b),resume=args.resume,seconds=args.seconds,max_pairs=args.limit)
        if sum(f.stat().st_size for k in BLOCKS for f in (ROOT/"runs"/k).glob("*.json"))>=12_000_000:
            raise ValueError("Raw size cap reached")
    elif args.action=="replay":
        replay(b)
    else:
        result,check,_=audit(b,args.action=="seal")
        for key,r in result["scores"].items():
            print(key,*[f"{k}={r[k]*100:.3f}" for k in ("N","S","R","W","success")],"low",r["lowDirections"])
        print("Verified",check,result.get("tests"),"risk",result["riskNoWorse"])
    stop_check()


if __name__=="__main__":
    main()
