"""Read the calibration traces and summarize per pair, never across reused branches."""
from __future__ import annotations

from statistics import mean

from analyze_bilateral import interval
from bilateral_design import DIRS
from return_analysis import METRICS, measure

CONTRASTS=(("Cal1","Toggle"),("Cal1","Conflict3"),("Cal1","Conflict2"),
           ("Track","Cal1"),("Track","Toggle"),("Track","Conflict3"),("Track","Conflict2"))


def decisions(result):
    primary={}
    def check(key, reference, metric, threshold):
        c=result[key]["comparisons"]["Cal1-"+reference][metric]
        primary[key+"/"+reference+"/"+metric]=c["lo"]>threshold
    check("long-0-0","Conflict3","total",.005)
    check("long-0-0","Conflict3","first8",.15)
    check("long-20-20","Toggle","total",.05)
    for key,ref in (("long-0-0","Toggle"),("long-20-20","Conflict3")):
        for metric in ("total","N","W"):
            check(key,ref,metric,-.01)
    track={key:result[key]["comparisons"]["Track-Cal1"]["total"]["lo"]>cut for key,cut in (
        ("long-0-0",-.01), ("long-20-20",-.01), ("long-0-20",.05), ("long-20-0",.005))}
    return {"Cal1":{"tests":primary,"passed":all(primary.values())},
            "Track":{"tests":track,"passed":all(track.values())}}


def analyze(plan, records):
    table=[]
    results={}
    for key,case in plan["cases"].items():
        rows=[row for row in records if row["noiseP"]==case["train"]]
        if len(rows)!=40:
            raise ValueError("Wrong cell size")
        paired={a:[] for a in plan["arms"]}
        fast=0
        for row in rows:
            by_direction={}
            for d in DIRS:
                current=row["directions"][d]
                series=current["branches"][key]
                fast+=current["fast"]
                for arm in plan["arms"]:
                    values=measure(series["schedule"],series["traces"][arm])
                    by_direction[d,arm]=values
                    table.append(dict(block="070",i=row["i"],**row["teams"],noiseP=case["test"],
                                      direction=d,arm=arm,case=key,trainNoise=case["train"],
                                      fast=int(current["fast"]),**values))
            for arm,items in paired.items():
                items.append({k:mean(by_direction[d,arm][k] for d in DIRS) for k in METRICS})
        scores={a:{k:mean(x[k] for x in seq) for k in METRICS} for a,seq in paired.items()}
        comparisons={f"{a}-{b}":{k:interval([x[k]-y[k] for x,y in zip(paired[a],paired[b],strict=True)])
                               for k in METRICS} for a,b in CONTRASTS}
        results[key]={**case,"n":len(rows),"fastDirections":fast,"scores":scores,"comparisons":comparisons}
    summary={"block":"070","n":len(records),"cases":results,"decisions":decisions(results),
             "arms":plan["arms"],"bits":plan["bits"]}
    return summary,table
