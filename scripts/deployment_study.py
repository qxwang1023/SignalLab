"""Prospectively locked 071. Fresh pairs, fixed schedules, deployment changes only."""
from __future__ import annotations

import argparse
from time import monotonic

from audit_bilateral_seeds import TAGS, old_seeds
from bilateral_capacity import samples as capacity_samples
from bilateral_design import DIRS, PHASES, PROTOCOL, ROOT, initial_state, seed_row, stream
from bilateral_io import CONFIG, save, sources
from calibration_study import samples as calibrated_samples
from deployment_analysis import analyze
from deployment_trials import simulate, validate
from return_studies import STUDIES, create, now, samples as hidden_samples, stop_check, stream_id
from selective_studies import BLOCKS, samples as recall_samples
from study_archive import digest, file_digest, read
from verify_deployment import verify

BLOCK = "071"
PATH = ROOT / "runs" / BLOCK
LOCK = CONFIG / "071.json"
RECEIPT = CONFIG / "071.receipt.json"
EXTRA = ("deployment_study.py", "deployment_analysis.py", "deployment_trials.py", "verify_deployment.py",
         "verify_conventions.py", "verify_bilateral.py", "analyze_bilateral.py", "audit_bilateral_seeds.py",
         "return_studies.py", "calibration_study.py", "selective_studies.py", "bilateral_capacity.py")


def samples():
    return [dict(teams={"A":base+10*i, "B":base+2000+10*i}, noiseP=p)
            for base,p in ((610001,0.), (620001,.2)) for i in range(80)]


def reserve():
    teams, directions, states, _ = old_seeds()
    def add(group, value):
        if value in group:
            raise ValueError(f"Reuse of seed or starting state {value}")
        group.add(value)
    def check(row, hidden=False):
        for t, seed in row.items():
            add(teams, seed)
            for tag in TAGS:
                add(states, initial_state(seed, t+"-"+tag))
        for d in DIRS:
            add(directions, stream(row, d)[0])
            for phase in PHASES:
                add(states, initial_state(*stream(row, d, phase)))
            if hidden:
                for sub in ("schedule", "task"):
                    add(states, initial_state(*stream_id(row, d, sub)))
    for b,n in [("pilot",PROTOCOL["seeds"]["pilotPairs"])]+[(b,k["n"]) for b,k in PROTOCOL["blocks"].items()]:
        for i in range(n):
            check(seed_row(b,i))
    for b in ("060","061"):
        for row in capacity_samples(b):
            check(row)
    for b in STUDIES:
        for r in hidden_samples(b):
            check(r["teams"], True)
    for b in BLOCKS:
        for r in recall_samples(b):
            check(r)
    for r in calibrated_samples():
        check(r["teams"], True)
    for r in samples():
        check(r["teams"])
    return dict(newPairs=160, teamSeedsChecked=len(teams), initialStatesChecked=len(states), collisions=0)


def definition():
    source = read(CONFIG/"056.json")
    arms = ["N10", "Keep65", "Ease16", "Whole", "Split800"]
    return dict(schema="signallab-active-deployment-1", block=BLOCK, n=160, samples=samples(),
                pretrain=15000, steps=[0,5000], directions=list(DIRS), config=source["config"],
                arms=arms, readouts=["sampled","sender","receiver","both"],
                methods={a:source["methods"][a] for a in arms},
                memory={a:source["memory"][a] for a in arms},
                details=dict(players={a:source["details"]["players"][a] for a in ("Split800","Whole")}),
                references=dict(method="Ease16/both", readout="Split800/sampled", allocation="Whole/both",
                                keep="Keep65/both", norm="N10/both"),
                gates=dict(method={"N":-.01,"W":.02,"success":.10}, readout={"N":.01,"W":-.01}),
                previous={b:digest(read(CONFIG/(b+".receipt.json"))) for b in ("056","057","059","070")},
                protocol=file_digest(CONFIG/"deployment.md"),
                sourceSha256={**sources("056"),**{name:file_digest(ROOT/"scripts"/name) for name in EXTRA}})


def plan_for():
    plan=read(LOCK)
    if not plan["registeredUtc"] or digest({k:v for k,v in plan.items() if k!="registeredUtc"})!=digest(definition()):
        raise ValueError("Deployment plan or implementation changed")
    if RECEIPT.exists() and digest(plan)!=read(RECEIPT)["plan"]:
        raise ValueError("Receipt mismatch")
    return plan


def manifest(plan):
    return dict(schema=plan["schema"], block=BLOCK, plan=digest(plan), n=160, arms=plan["arms"],
                readouts=plan["readouts"], interactions=5000, fixedOriginals=True)


def load_rows(plan, folder, partial=False):
    if (digest(read(folder/"config_used.json"))!=digest(plan)
            or digest(read(folder/"run_manifest.json"))!=digest(manifest(plan))):
        raise ValueError("Deployment metadata mismatch")
    doc=read(folder/"results.json")
    rows=doc["records"]
    if (set(doc)!={"records","plan"} or doc["plan"]!=digest(plan) or type(rows) is not list
            or len(rows)>160 or not partial and len(rows)!=160):
        raise ValueError("Invalid sample list")
    expected=read(RECEIPT)["rows"] if RECEIPT.exists() else None
    for i,row in enumerate(rows):
        validate(plan,row,i)
        if expected is not None and row["sha256"]!=expected[i]:
            raise ValueError(f"Changed data at {i}")
    return rows


def retrain(plan, rows):
    # Keep a single numerical stream. Check the stop file at both ends of every pair.
    for i,row in enumerate(rows):
        stop_check()
        if digest(simulate(plan,i))!=digest(row):
            raise ValueError(f"Fresh replay mismatch at {i}")
        stop_check()
        if (i+1)%10 == 0 or i+1==len(rows):
            print("071 matched fresh training",i+1,flush=True)


def write_rows(path, plan, rows):
    # Some Windows readers may briefly hold the previous file across a replace.
    for attempt in range(3):
        stop_check()
        try:
            save(path/"results.json",dict(plan=digest(plan),records=rows))
            return
        except PermissionError:
            if attempt==2:
                raise
            if (path/"results.json").exists():
                old=load_rows(plan,path,partial=True)
                if digest(old)!=digest(rows[:-1]):
                    raise ValueError("Committed prefix changed")


def run(plan, resume=False, seconds=100, limit=None, continue_batches=False):
    if RECEIPT.exists():
        raise ValueError("Study already sealed")
    if not 10<=seconds<=135 or limit is not None and limit<1:
        raise ValueError("Invalid batch limits")
    if resume:
        rows=load_rows(plan,PATH,partial=True)
        retrain(plan,rows)
    else:
        if PATH.exists() and any(PATH.iterdir()):
            raise ValueError("Use an empty study folder")
        rows=[]
        save(PATH/"config_used.json",plan,pretty=True)
        save(PATH/"run_manifest.json",manifest(plan),pretty=True)
        write_rows(PATH,plan,rows)
    done=len(rows)
    while len(rows)<160:
        start=monotonic()
        first=len(rows)
        for i in range(first,160):
            stop_check()
            if i>first and monotonic()-start>=seconds:
                break
            if limit is not None and i-done>=limit:
                break
            rows.append(simulate(plan,i))
            write_rows(PATH,plan,rows)
            print("071",len(rows),"/ 160",rows[-1]["sha256"][:12],flush=True)
            stop_check()
        if (PATH/"results.json").stat().st_size>=10_000_000:
            raise ValueError("Deployment file too large")
        if digest(rows)!=digest(load_rows(plan,PATH,partial=True)):
            raise ValueError("Checkpoint differs from training")
        print(f"071 saved {len(rows)-first} new pairs in {monotonic()-start:.1f}s",flush=True)
        if not continue_batches or limit is not None and len(rows)-done>=limit:
            break


def audit(seal=False):
    stop_check()
    plan=plan_for()
    rows=load_rows(plan,PATH)
    if seal:
        if RECEIPT.exists():
            raise FileExistsError(RECEIPT)
        retrain(plan,rows)
    table_result,table=analyze(plan,rows)
    proof=verify(plan,rows,table_result,table)
    content=dict(plan=digest(plan),rows=[row["sha256"] for row in rows],result=digest(table_result),
                 verification=digest(proof),table=digest(table))
    stop_check()
    if seal:
        create(RECEIPT,dict(checkedUtc=now(),**content))
    accepted=read(RECEIPT)
    if not accepted.get("checkedUtc") or digest({k:v for k,v in accepted.items() if k!="checkedUtc"})!=digest(content):
        raise ValueError("Unverified deployment evidence")
    return table_result,proof,table


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=("reserve","register","run","seal","check","replay"))
    ap.add_argument("--seconds",type=int,default=100)
    ap.add_argument("--resume",action="store_true")
    ap.add_argument("--limit",type=int)
    ap.add_argument("--continue-batches",action="store_true")
    args=ap.parse_args()
    stop_check()
    if args.action in ("reserve","register"):
        print(reserve())
        if args.action=="register":
            if PATH.exists() and any(PATH.iterdir()) or RECEIPT.exists():
                raise ValueError("Register before training")
            create(LOCK,{**definition(),"registeredUtc":now()})
            print("071 registered",digest(plan_for()))
    elif args.action=="run":
        run(plan_for(),args.resume,args.seconds,args.limit,args.continue_batches)
    elif args.action=="replay":
        if not RECEIPT.exists():
            raise ValueError("No checked receipt")
        plan=plan_for()
        retrain(plan,load_rows(plan,PATH))
    else:
        result,proof,_=audit(args.action=="seal")
        print(result["decisions"],proof)
    stop_check()


if __name__=="__main__":
    main()
