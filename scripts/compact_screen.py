"""Lock the length search before using 071, then select a single compact schedule."""
from __future__ import annotations

import argparse
from base64 import b64decode
import hashlib

from bilateral_conventions import repair
from bilateral_io import CONFIG
from compact_probes import actions, play
import deployment_study as previous
from return_studies import create, now, stop_check
from study_archive import digest, file_digest, read, ROOT

LENGTHS = (50,75,100,125,150,175,200,225,250,300,350,400,500,600,800)
LOCK = CONFIG/"compact.screen.json"
SELECTION = CONFIG/"compact.selected.json"


def definition():
    return dict(schema="compact-probes-screen-1", study="071", lengths=list(LENGTHS),
                criterion="Every direction correct in both cohorts, also at all longer listed lengths",
                plannedPairs=240, protocol=file_digest(CONFIG/"compact.md"),
                development=digest(read(previous.RECEIPT)),
                sourceSha256={**previous.plan_for()["sourceSha256"],
                              **{f:file_digest(ROOT/"scripts"/f) for f in ("compact_probes.py","compact_screen.py")}})


def validate_lock():
    record = read(LOCK)
    if not record["createdUtc"] or digest({k:v for k,v in record.items() if k!="createdUtc"}) != digest(definition()):
        raise ValueError("Screen differs from lock")
    return digest(record)


def select():
    identity = validate_lock()
    rows = previous.load_rows(previous.plan_for(), previous.PATH)
    results = []
    for length in LENGTHS:
        cohort = {tag:dict(directions=0,wrong=0,disagree=0,different=0,changedLater=0,probeHits=0)
                  for tag in ("clean","noisy")}
        for row in rows:
            stop_check()
            p = row["noiseP"]
            cell = cohort["noisy" if p else "clean"]
            original = {k:actions(v) for k,v in row["originals"].items()}
            for d in ("AB","BA"):
                sender,receiver = original[d[0]][0],original[d[1]][1]
                observed = row["directions"][d]
                full = observed["arms"]["Split800"]
                base = full["probe"]
                before = actions(base["afterProbe"])
                after = actions(full["final"]["logits"])
                item, estimates = play(row["seeds"],d,sender,receiver,p,length,full_horizon=False)
                a,b = map(tuple,item["actions"])
                if length == 800:
                    if (item["traceProbe"] != hashlib.sha256(b64decode(observed["trace"],validate=True)).hexdigest()
                            or item["hitsProbe"] != base["hitsAfter"] or item["stateProbe"] != base["rngAfter"]
                            or (a,b) != before):
                        raise ValueError("Compressed learner did not reproduce the logged play")
                cell["directions"] += 1
                cell["probeHits"] += item["hitsProbe"]
                cell["wrong"] += int(estimates != (repair(receiver),repair(sender)))
                cell["disagree"] += int(any(b[m] != t for t,m in enumerate(a)))
                cell["different"] += int((a,b) != before)
                cell["changedLater"] += int(before != after)
        eligible = all(not (v["wrong"] or v["disagree"] or v["different"]) for v in cohort.values())
        results.append(dict(length=length, clean=cohort["clean"], noisy=cohort["noisy"], eligible=eligible))
    selected = None
    for item in reversed(results):
        if not item["eligible"]:
            break
        selected = item["length"]
    return dict(screen=identity, results=results, selected=selected or 800,
                cleanScreen=selected is not None, archivedInteractionsChecked=320*1600)


def verify():
    result = select()
    stored = read(SELECTION)
    if not stored["dateUtc"] or digest(result)!=digest({k:v for k,v in stored.items() if k!="dateUtc"}):
        raise ValueError("Invalid compact screen selection")
    return result


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=("freeze","select","verify"))
    args=ap.parse_args()
    stop_check()
    if args.action=="freeze":
        if SELECTION.exists():
            raise ValueError("Cannot refreeze")
        create(LOCK,dict(definition(),createdUtc=now()))
        print("Frozen screen",validate_lock())
    else:
        if args.action=="select":
            if SELECTION.exists():
                raise ValueError("Cannot overwrite selected length")
            result=select()
            stop_check()
            create(SELECTION,dict(result,dateUtc=now()))
        else:
            result=verify()
        for row in result["results"]:
            print(row["length"],*(str(x)+": "+str({k:z for k,z in row[x].items() if k!="directions"})
                                  for x in ("clean","noisy")))
        print("Selected",result["selected"],"clean",result["cleanScreen"])
