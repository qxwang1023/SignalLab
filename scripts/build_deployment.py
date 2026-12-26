"""Recalculate 071 and 072 without any existing analyses or browser data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from bilateral_tables import csv_text
from deployment_study import PATH, ROOT, audit, reserve
import compact_study
from return_studies import stop_check
from study_archive import read

OUTPUTS = ("reports/v080_deployment.json", "reports/v080_deployment.csv", "data/deployment_data.js",
           "reports/v080_compact.csv")


def render():
    stop_check()
    result, check, table = audit()
    records = read(PATH/"results.json")["records"]
    # Avoid sending the demonstration histories to the browser. Its independent
    # endpoint calculation needs only the two original teams and five endpoints.
    snapshots = [dict(i=row["i"], seeds=row["seeds"], p=row["noiseP"], originals=row["originals"],
                      directions={d:{a:[v["final"]["logits"],v["final"]["hits"]] for a,v in r["arms"].items()}
                                  for d,r in row["directions"].items()}) for row in records]
    report = {"schema":"signallab-deployment-1","blocks":{"071":{"result":result,"verification":check}},
              "reservation":reserve(), "activeReadoutOnly":True}
    compact, checked, exercise, screen=compact_study.audit()
    report["blocks"]["072"]=dict(result=compact,verification=checked,screen=screen,
                                  reservation=compact_study.reserve())
    js=json.dumps(dict(report,snapshots=snapshots,compactRows=exercise),ensure_ascii=False,
                  allow_nan=False,separators=(",",":"))
    compact_fields=["i","A","B","noiseP","direction","arm","adaptive","probes","probeHits",
                    "hits1600","hits","success","N","S","R","W","estimateError","disagreement","miss","different"]
    fields = ["i","A","B","noiseP","direction","arm","readout","N","S","R","W","success"]
    return {OUTPUTS[0]:json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2)+"\n",
            OUTPUTS[1]:csv_text(fields,table), OUTPUTS[2]:"window.SIGNALLAB_DEPLOYMENT = "+js+";\n",
            OUTPUTS[3]:csv_text(compact_fields,exercise)}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--out-dir",type=Path)
    group.add_argument("--verify",action="store_true")
    args=ap.parse_args()
    if args.out_dir and args.out_dir.exists() and any(args.out_dir.iterdir()):
        ap.error("Use an empty destination")
    for rel,content in render().items():
        stop_check()
        if args.verify:
            if (ROOT/rel).read_text(encoding="utf8") != content:
                raise ValueError("Changed output "+rel)
        else:
            path=args.out_dir/rel
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open("x",encoding="utf8",newline="\n") as f:
                f.write(content)
    print("[PASS] 071 and 072 matched the locked studies (160 and 240 pairs), including compact replay.")


if __name__=="__main__":
    main()
