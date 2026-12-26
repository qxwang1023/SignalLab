"""Cold rebuild of local confidence-based preference recall from frozen policies."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from math import exp

from bilateral_io import decode
from time import monotonic

from bilateral_tables import csv_text
from return_studies import stop_check
from study_archive import read
from selective_studies import BLOCKS, ROOT, audit, screen, reserve

TABLES=("reports/v080_selective.json","reports/v080_selective.csv","data/selective_data.js")


def target_diagnostics(result,records):
    """Descriptive post hoc split only. It never feeds a target label to the learner."""
    k,p=result["K"],result["noiseP"]
    selected=result["selected"]
    def matrices(blob):
        s,r=decode(blob,k)
        def normalize(row):
            mx=max(row)
            weights=[exp(x-mx) for x in row]
            denominator=sum(weights)
            return [x/denominator for x in weights]
        return [[normalize(row) for row in m] for m in (s,r)]
    def prob(row,receiver,i):
        return sum(((1-p)*x+(1-x)*p/(k-1))*receiver[j][i] for j,x in enumerate(row))
    def top(row):
        return row.index(max(row))
    group={a:{"targets":0,"restored":0,"changedFavorite":0,"oldCodeExact":0,
              "contributionN":0.0,"contributionS":0.0} for a in ("represented","absent")}
    checks=0
    for r in records:
        for d in ("AB","BA"):
            original,prior=matrices(r["originals"][d[0]])
            sender,receiver=matrices(r["directions"][d][selected["base"]][-1]["logits"])
            represented={top(x) for x in receiver}
            for i,row in enumerate(sender):
                dest=group["represented" if i in represented else "absent"]
                dest["targets"]+=1
                checks+=1
                if max(row)>=selected["cutoff"]:
                    continue
                j=top(original[i])
                restored=[float(s==j) for s in range(k)]
                dest["restored"]+=1
                dest["changedFavorite"]+=int(top(row)!=j)
                dest["oldCodeExact"]+=int(top(prior[j])==i)
                dest["contributionN"]+=prob(restored,receiver,i)-prob(row,receiver,i)
                dest["contributionS"]+=prob(restored,prior,i)-prob(row,prior,i)
    for field in ("N","S"):
        name="contribution"+field
        for g in group.values():
            g[name]/=checks
        delta=result["vs"][selected["base"]][field]["mean"]
        if abs(sum(g[name] for g in group.values())-delta)>1e-12:
            raise ValueError("Per-target decomposition failed")
    for col,m in (("restored","restored"),("changedFavorite","changed")):
        if sum(x[col] for x in group.values())!=round(result["scores"]["Restore"][m]*2*len(records)):
            raise ValueError("Recall counts differ from the study")
    return {"scope":"Descriptive after confirmation. Absent means no received symbol has this target as its top reply.",
            "targets":checks,"groups":group}


def render():
    stop_check()
    reservation=reserve()
    result,check,rows=screen()
    groups={"060":{"result":result,"verification":check}}
    snapshots={}
    for block in BLOCKS:
        start=monotonic()
        stop_check()
        result,check,table=audit(block)
        groups[block]={"result":result,"verification":check}
        rows.extend(table)
        # Keep lossless inputs for each deployment-only counterfactual in the browser.
        # No trials are resampled and no training step is rerun by this display.
        source=read(ROOT/"runs"/block/"results.json")["records"]
        groups[block]["targetDiagnostics"]=target_diagnostics(result,source)
        snapshots[block]=[{"seeds":r["seeds"],"originals":r["originals"],
            "directions":{d:{arm:[seq[-1]["logits"],seq[-1]["hits"]] for arm,seq in group.items()}
                          for d,group in r["directions"].items()}} for r in source]
        print(block,"readouts",len(table),f"{monotonic()-start:.2f}s",flush=True)
    report={"schema":"selective-release-1","blocks":groups,"reservation":reservation,
            "note":"060 is reused development only. 067 is primary. Score after selective recall at deployment."}
    return {TABLES[0]:json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2)+"\n",
            TABLES[1]:csv_text(list(rows[0]),rows),
            TABLES[2]:"window.SIGNALLAB_SELECTIVE = "+
                json.dumps({**report,"snapshots":snapshots},ensure_ascii=False,allow_nan=False,separators=(",",":"))+";\n"}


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
                raise ValueError(f"Changed output {rel}")
        else:
            target=args.out_dir/rel
            target.parent.mkdir(parents=True,exist_ok=True)
            with target.open("x",encoding="utf8",newline="\n") as f:
                f.write(content)
    print("[PASS] Selective readouts independently reconstructed.")


if __name__=="__main__":
    main()
