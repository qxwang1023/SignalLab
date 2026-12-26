"""Independent confirmation of the fixed, shorter demonstration schedule."""
from __future__ import annotations

import argparse
from time import monotonic

from audit_bilateral_seeds import TAGS, old_seeds
from bilateral_capacity import samples as capacity_samples
from bilateral_design import DIRS, PHASES, PROTOCOL, ROOT, initial_state, seed_row, stream
from bilateral_io import CONFIG, save
from calibration_study import samples as calibrated_samples
from compact_analysis import analyze
import compact_screen as screen
from compact_trials import ARMS, simulate, validate
from deployment_study import samples as active_samples
from return_studies import STUDIES, create, now, samples as hidden_samples, stop_check, stream_id
from selective_studies import BLOCKS, samples as recall_samples
from study_archive import digest, file_digest, read
from verify_compact import verify

BLOCK = "072"
PATH = ROOT / "runs" / BLOCK
LOCK = CONFIG / "072.json"
RECEIPT = CONFIG / "072.receipt.json"
EXTRA = ("compact_study.py","compact_analysis.py","compact_trials.py","verify_compact.py")


def samples():
    return [dict(teams={"A":base+10*i,"B":base+2000+10*i}, noiseP=p)
            for base,p in ((710001,0.),(720001,.2)) for i in range(120)]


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
    for r in active_samples():
        check(r["teams"])
    for r in samples():
        check(r["teams"])
    return dict(newPairs=240, teamSeedsChecked=len(teams), initialStatesChecked=len(states), collisions=0)


def definition():
    stamp=screen.validate_lock()
    selected=read(screen.SELECTION)
    source=read(CONFIG/"071.json")
    length=selected["selected"]
    if selected["screen"]!=stamp or length!=350 or not selected["cleanScreen"]:
        raise ValueError("Register only the frozen selection")
    return dict(schema="signallab-compact-trials-1",block=BLOCK,n=240,samples=samples(),
                pretrain=15000,steps=[0,5000],directions=list(DIRS),config=source["config"],
                arms=list(ARMS),lengths=dict(Stop800=800,Short=length),
                cleanScreen=selected["cleanScreen"],screen=stamp,selection=digest(selected),
                packedBytes=dict(Full=131,Stop800=17,Short=6+(2*length).bit_length()),
                gates=dict(N=-.005,W=-.005,success=.01),
                methods={"Split800":source["methods"]["Split800"]},
                details=dict(players={"Split800":source["details"]["players"]["Split800"]}),
                protocol=file_digest(CONFIG/"compact.md"),
                sourceSha256={**read(screen.LOCK)["sourceSha256"],
                              **{name:file_digest(ROOT/"scripts"/name) for name in EXTRA}})


def plan_for():
    plan=read(LOCK)
    if not plan["registeredUtc"] or digest({k:v for k,v in plan.items() if k!="registeredUtc"})!=digest(definition()):
        raise ValueError("Compact plan or implementation changed")
    if RECEIPT.exists() and digest(plan)!=read(RECEIPT)["plan"]:
        raise ValueError("Receipt mismatch")
    return plan


def manifest(plan):
    return dict(schema=plan["schema"], block=BLOCK, plan=digest(plan), n=240, arms=plan["arms"],
                activities=["train","freeze","freezeShort"], interactions=5000, fixedOriginals=True)


def load_rows(plan, folder, partial=False):
    if (digest(read(folder/"config_used.json"))!=digest(plan)
            or digest(read(folder/"run_manifest.json"))!=digest(manifest(plan))):
        raise ValueError("Compact metadata mismatch")
    doc=read(folder/"results.json")
    rows=doc["records"]
    if (set(doc)!={"records","plan"} or doc["plan"]!=digest(plan) or type(rows) is not list
            or len(rows)>240 or not partial and len(rows)!=240):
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
            print("072 matched fresh training",i+1,flush=True)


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
    while len(rows)<240:
        start=monotonic()
        first=len(rows)
        for i in range(first,240):
            stop_check()
            if i>first and monotonic()-start>=seconds:
                break
            if limit is not None and i-done>=limit:
                break
            rows.append(simulate(plan,i))
            write_rows(PATH,plan,rows)
            print("072",len(rows),"/ 240",rows[-1]["sha256"][:12],flush=True)
            stop_check()
        if (PATH/"results.json").stat().st_size>=10_000_000:
            raise ValueError("Compact file too large")
        if digest(rows)!=digest(load_rows(plan,PATH,partial=True)):
            raise ValueError("Checkpoint differs from training")
        print(f"072 saved {len(rows)-first} new pairs in {monotonic()-start:.1f}s",flush=True)
        if not continue_batches or limit is not None and len(rows)-done>=limit:
            break


def audit(seal=False):
    stop_check()
    plan=plan_for()
    rows=load_rows(plan,PATH)
    development=screen.verify()
    if seal:
        if RECEIPT.exists():
            raise FileExistsError(RECEIPT)
        retrain(plan,rows)
    result, table=analyze(plan,rows)
    proof=verify(plan,rows,result,table,development["selected"],stop_check)
    content=dict(plan=digest(plan),rows=[row["sha256"] for row in rows],result=digest(result),
                 verification=digest(proof),table=digest(table),development=digest(development))
    stop_check()
    if seal:
        create(RECEIPT,dict(checkedUtc=now(),**content))
    accepted=read(RECEIPT)
    if not accepted.get("checkedUtc") or digest({k:v for k,v in accepted.items() if k!="checkedUtc"})!=digest(content):
        raise ValueError("Unverified compact study")
    return result,proof,table,development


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
        print(reserve(),flush=True)
        if args.action=="register":
            if PATH.exists() and any(PATH.iterdir()) or RECEIPT.exists():
                raise ValueError("Register before training")
            screen.verify()
            stop_check()
            create(LOCK,{**definition(),"registeredUtc":now()})
            print("072 registered",digest(plan_for()))
    elif args.action=="run":
        run(plan_for(),args.resume,args.seconds,args.limit,args.continue_batches)
    elif args.action=="replay":
        if not RECEIPT.exists():
            raise ValueError("No checked receipt")
        plan=plan_for()
        retrain(plan,load_rows(plan,PATH))
    else:
        result,proof,_,_=audit(args.action=="seal")
        print({k:result[k] for k in ("passed","riskNoWorse","recommend")},proof)
    stop_check()


if __name__=="__main__":
    main()
