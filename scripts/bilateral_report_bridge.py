"""Validated offline publication of the registered partner studies.

The ordinary report path verifies raw, source and derived files before staging
anything. The four cold builders generate the derived contents from raw policies
and receipts without trusting the published cache.
"""
from __future__ import annotations

from pathlib import Path

from bilateral_charts import chart
from study_archive import digest, file_digest, read

RELEASE = "137f4b548a0bb69382ad77134c676f225397238e33f4ddd718b3c1297ca83f66"
STANDARD = tuple(f"{i:03d}" for i in range(46,62))
RETURNS = tuple(f"{i:03d}" for i in range(62,67))
SELECTIVE = ("067","068","069")
CALIBRATION = ("070",)
DEPLOYMENT = ("071","072")
OUTPUTS = (
    "reports/v080_bilateral.json","reports/v080_directions.csv","reports/v080_switches.csv",
    "data/bilateral_data.js","reports/v080_returns.json","reports/v080_returns.csv","data/returns_data.js",
    "reports/v080_selective.json","reports/v080_selective.csv","data/selective_data.js",
    "reports/v080_deployment.json","reports/v080_deployment.csv","data/deployment_data.js","reports/v080_compact.csv",
)
CHARTS = ("v080_partner_tradeoff.svg","v080_partner_tradeoff_en.svg")


def validate_release(root: Path) -> None:
    doc = read(root/"configs/v080_release.json")
    if digest(doc)!=RELEASE or doc.get("schema")!="verified-partner-release-1":
        raise ValueError("Unrecognized partner release")
    expected = {f"runs/{b}/{file}" for b in STANDARD+RETURNS+SELECTIVE+CALIBRATION+DEPLOYMENT
                for file in ("results.json","config_used.json","run_manifest.json")}
    if (set(doc["raw"])!=expected or set(doc["outputs"])!=set(OUTPUTS)
            or not doc["sources"] or not doc["plans"]):
        raise ValueError("Incomplete partner release inventory")
    for kind in ("plans","sources","raw","outputs"):
        for name,pin in doc[kind].items():
            path=root/name
            if not path.is_file() or file_digest(path)!=pin:
                raise ValueError(f"Invalid partner {kind} file {name}")


def study_guide(blocks, recall, calibration, deployment, compact):
    """Small data-backed examples for the original offline training page."""
    guide = {}
    def add(name, n, data, a, b, fields=("N","W","success")):
        values = {k:[data[b][k],data[a][k]] for k in fields}
        if not all(type(x) in (float,int) and 0<=x<=1 for v in values.values() for x in v):
            raise ValueError(f"Invalid guide entry {name}")
        guide[name] = {"n":n, "reference":b, "candidate":a, "measures":values}
    for name,a,b in (("049","Keep65","N10"),("059","Ease16","Keep65")):
        result=blocks[name]["result"]
        add(name,result["n"],result["steps"]["5000"],a,b)
    small=recall["blocks"]["067"]["result"]
    add("067",small["n"],small["scores"],"Restore","N10")
    switch=calibration["cases"]["long-0-20"]
    add("070",switch["n"],switch["scores"],"Track","Cal1",("total","first8","later"))
    readout=deployment["cohorts"]["clean"]
    add("071",readout["n"],readout["scores"],"Split800/both","Ease16/both")
    speed=compact["cohorts"]["clean"]
    add("072",speed["n"],speed["scores"],"Short","Full")
    return guide


def read_index(root):
    base=read(root/OUTPUTS[0])
    returns=read(root/OUTPUTS[4])
    blocks=base["blocks"]
    hidden=returns["blocks"]
    recall=read(root/OUTPUTS[7])
    if tuple(recall["blocks"])!=("060",*SELECTIVE) or recall["reservation"]["collisions"]:
        raise ValueError("Invalid selective study inventory")
    if (tuple(blocks)!=STANDARD or tuple(hidden)!=RETURNS or base["newSeedCollisions"] or
            returns["reservation"]["collisions"]):
        raise ValueError("Incorrect partner study inventory")
    studies={}
    for label,entry in blocks.items():
        s=entry["result"]
        if s["block"]!=label or s["n"]<=0:
            raise ValueError("Inconsistent partner label or count")
        last="3" if label=="054" else ("15000" if label=="050" else "5000")
        line={"n":s["n"],"arms":s["arms"],"endpoint":int(last),
              "kind":"cycles" if label=="054" else "chain" if label=="053" else s["purpose"]}
        if "selection" in s:
            line["selection"]=s["selection"]["winner"]
        studies[label]=line
    for label,entry in hidden.items():
        s=entry["result"]
        if s["block"]!=label:
            raise ValueError("Incorrect unannounced return label")
        studies[label]={"n":s["n"],"kind":"unannounced",
                        "candidate":s.get("candidate",s.get("selection",{}).get("winner")),
                        "passed":s.get("passed")}
    for label in SELECTIVE:
        s=recall["blocks"][label]["result"]
        if s["block"]!=label:
            raise ValueError("Incorrect selective readout label")
        studies[label]={"n":s["n"],"kind":"selective","selected":s["selected"],
                        "passed":s["passed"],"recommend":s["recommend"]}
    cal=returns["calibration"]
    c=cal["result"]
    if c["block"]!="070" or c["n"]!=80 or cal["reservation"]["collisions"] or len(c["cases"])!=8:
        raise ValueError("Incorrect calibration block")
    studies["070"]={"n":c["n"],"kind":"calibration","arms":c["arms"],"decisions":c["decisions"],
                    "cells":len(c["cases"]),"repeatedBranchesPerPair":4}
    deployment=read(root/OUTPUTS[10])
    app=deployment["blocks"]["071"]
    d=app["result"]
    if (d["block"]!="071" or d["n"]!=160 or deployment["reservation"]["collisions"] or
            not deployment["activeReadoutOnly"] or app["verification"]["scoreRows"]!=6400 or
            set(d["cohorts"])!={"clean","noisy"} or any(c["n"]!=80 for c in d["cohorts"].values())):
        raise ValueError("Incomplete active-readout study")
    studies["071"]={"n":160,"kind":"activeDeployment","candidate":d["candidate"],"arms":d["arms"],
                    "readouts":d["readouts"],"decisions":d["decisions"],"cohorts":2}
    short=deployment["blocks"]["072"]
    test=short["result"]
    if (test["block"]!="072" or test["n"]!=240 or test["length"]!=350
            or short["screen"]["selected"]!=350 or short["reservation"]["collisions"]
            or short["verification"]["scoreRows"]!=1440 or test["packedBytes"]["Short"]!=16
            or set(test["cohorts"])!={"clean","noisy"} or any(v["n"]!=120 for v in test["cohorts"].values())):
        raise ValueError("Incomplete compact probe comparison")
    studies["072"]={"n":240,"kind":"compact","arms":test["arms"],"length":test["length"],
                    "passed":test["passed"],"recommend":test["recommend"],"cohorts":2}
    primary=blocks["049"]["result"]
    endpoint=primary["steps"]["5000"]
    cmp=primary["comparisons"]["5000"]["Keep65-N10"]
    primary_summary={"study":"049","n":primary["n"],"metric":"W = mean of within-direction min(S,R)",
                     "scores":{m:endpoint[m] for m in ("N10","Keep65")},
                     "paired":{m:cmp["paired"][m] for m in ("N","W","success")},
                     "thresholds":cmp["thresholds"],"both":cmp["both"],"riskNoWorse":cmp["riskNoWorse"]}
    return ({"studies":studies,"primary":primary_summary,
             "guide":study_guide(blocks,recall,c,d,test),
             "speed":blocks["059"]["verification"]["acceleration"],
             "returnScreen":hidden["062"]["result"]["selection"]["winner"],
             "links":["partners.html","returns.html",*OUTPUTS]}, blocks)


def build_bundle(root, reports_dir, data_dir):
    validate_release(root)
    index,blocks=read_index(root)
    files=[]
    for rel in OUTPUTS:
        dest=data_dir if rel.startswith("data/") else reports_dir
        files.append((dest/Path(rel).name,(root/rel).read_text(encoding="utf-8")))
    for name,english in zip(CHARTS,(False,True)):
        files.append((reports_dir/"charts"/name,chart(blocks,english)))
    return index,files
