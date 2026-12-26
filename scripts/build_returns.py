"""Create the independent returns report, CSV and offline timeline from saved trials."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic

from bilateral_tables import csv_text
import calibration_study
from return_analysis import METRICS, COUNTS
from return_studies import STUDIES, ROOT, CONFIG, audit, reserve, plan_for, stop_check, read_run

TABLES = ("reports/v080_returns.json","reports/v080_returns.csv","data/returns_data.js")


def render():
    blocks,details,rows={}, {}, []
    reservation=reserve()
    for block in STUDIES:
        stop_check()
        start=monotonic()
        plan=plan_for(block)
        if not (CONFIG/f"{block}.receipt.json").exists():
            raise ValueError(f"Missing receipt for {block}")
        folder=ROOT/"runs"/block
        result,check,table=audit(plan,folder)
        rows.extend(table)
        blocks[block]={"result":result,"verification":check}
        if block!="062":
            # Only policy-free evidence is needed to inspect the timeline.
            # Do not feed true partner labels to any local controller.
            records=read_run(folder,plan)["records"]
            details[block]={"rules":plan["methods"],"samples":[{
                "teams":r["teams"],
                "directions":{d:{"schedule":s["schedule"],"traces":s["traces"]}
                              for d,s in r["directions"].items()}
            } for r in records]}
        print(f"[{block}] {len(table)} directions by method in {monotonic()-start:.2f}s",flush=True)
    stop_check()
    start=monotonic()
    allocation=calibration_study.reserve()
    body,proof,extra=calibration_study.audit()
    rows.extend(extra)
    cal={"result":body,"verification":proof,"reservation":allocation}
    print(f"[070] {len(extra)} direction-method-branch rows in {monotonic()-start:.2f}s",flush=True)
    report={"schema":"return-deployment-1","calibration":cal,"reservation":reservation,"blocks":blocks,
            "unit":"Pair average over AB and BA. W is the within-direction minimum of old-role hit rates.",
            "cost":"Old ticks have two interactions, new ticks one. Initial training is excluded from test rates."}
    browser={**report,"details":details}
    return {TABLES[0]:json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n",
            TABLES[1]:csv_text(["block","i","A","B","noiseP","direction","arm",*METRICS,*COUNTS,"case","trainNoise","fast"],rows),
            TABLES[2]:"window.SIGNALLAB_RETURNS = "+
                json.dumps(browser,separators=(",",":"),allow_nan=False,ensure_ascii=False)+";\n"}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--out-dir",type=Path)
    group.add_argument("--verify",action="store_true")
    args=ap.parse_args()
    if args.out_dir and args.out_dir.exists() and any(args.out_dir.iterdir()):
        ap.error("Use an empty destination")
    for rel,content in render().items():
        if args.verify:
            if (ROOT/rel).read_text(encoding="utf8")!=content:
                raise ValueError(f"Changed report {rel}")
        else:
            target=args.out_dir/rel
            target.parent.mkdir(parents=True,exist_ok=True)
            with target.open("x",encoding="utf8",newline="\n") as f:
                f.write(content)
    print("[PASS] Unannounced returns recomputed and compared to an independent interpreter.")


if __name__=="__main__":
    main()
