"""Measure browser retraining drift against all viewer checkpoints for supported samples.

Run separately from numerical acceptance. Floating-point differences can change
later samples. Archived statistics remain authoritative and are never updated.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic

from qa_browser_v041 import CDPSession, find_browser
from qa_partners import ready
from replay_effects import replay_effects

ROOT = Path(__file__).resolve().parents[1]
MEASURE = """
([b,first,last])=>{
  const data=window.SIGNALLAB_PARTNERS, item=data.details[b];
  const study=data.blocks[b].result;
  const methods=study.arms;
  let info=[];
  for(let i=first;i<last;i++) for (const [index,direction] of ['AB','BA'].entries()){
    const seeds=item.seeds[i];
    const run=window.SignalLab.replayBilateral({seedA:seeds.A,seedB:seeds.B,direction,
              steps:item.steps, methods:item.methods,config:item.config, originals:item.originals[i]});
    for (const [armno,arm] of methods.entries()){
      let worst=0, firstDifference=null, hits=0, at=null, affected=0;
      const points=run.output[arm], endpoints={};
      let largest=null;
      if (points.length!==item.steps.length) throw Error('Wrong trajectory length');
      for (const [j,point] of points.entries()){
        const target=item.points[i][index][armno][j];
        const saved=Object.fromEntries(item.fields.map((field,k)=>[field,target[k]]));
        saved.W=Math.min(saved.S,saved.R);
        if (point.ep!==item.steps[j]) throw Error('Wrong clock');
        if (Object.hasOwn(study.comparisons,String(point.ep))) {
          const {N,S,R,success}=point;
          endpoints[point.ep]={N,S,R,success};
        }
        for (const key of ['N','S','R','W','success']) {
          if (key==='success' && !point.ep) continue;
          const err=Math.abs(saved[key]-point[key]);
          if(!Number.isFinite(err))throw Error('Non-finite difference');
          if(err>worst){
            worst=err;at=[point.ep,key];
            largest={local:point[key],saved:saved[key]};
          }
          if(err>.00005){affected++;if(!firstDifference) firstDifference=[point.ep,key];}
        }
        if(point.ep && Math.round(saved.success*point.ep)!==Math.round(point.success*point.ep))hits++;
      }
      info.push({i,direction,arm,worst,at,hits,affected,firstDifference,largest,endpoints});
    }
  }
  return info;
}
"""


def run(path):
    start=monotonic()
    out={}
    official=json.loads((ROOT/"reports/v080_bilateral.json").read_text(encoding="utf8"))["blocks"]
    with CDPSession(find_browser(),(ROOT/"partners.html").as_uri()) as page:
        ready(page)
        version=page.call("Browser.getVersion")["product"]
        sizes=page.eval_js("""Object.entries(window.SIGNALLAB_PARTNERS.details)
            .filter(([name,item])=>item.originals).map(([name,item])=>[name,item.seeds.length,Object.keys(item.methods).length])""")
        if {b for b,n,m in sizes}!={"046","049","050","051","052","059","061"}:
            raise ValueError("Incomplete replay list")
        for b,n,m in sizes:
            rows=[]
            for i in range(0,n,4):
                if (ROOT/"STOP_REQUESTED").exists():
                    raise InterruptedError("STOP_REQUESTED")
                rows.extend(page.eval_js("("+MEASURE+")("+json.dumps([b,i,min(i+4,n)])+")"))
            if len(rows)!=2*n*m:
                raise ValueError("Incomplete replay")
            sensitivity=replay_effects(official[b]["result"],rows)
            for row in rows:
                del row["endpoints"]
            worst=max(rows,key=lambda r:r["worst"])
            warnings=[row for row in rows if row["affected"]]
            counts=sum(row["hits"]>0 for row in rows)
            out[b]={"trials":len(rows),"worst":worst,"withHitCountDifference":counts,"aboveDisplayLimit":warnings,
                    "sensitivity":sensitivity}
            print(b,len(rows),"trials",len(warnings),"over 0.005 pp",counts,"reward differences",worst,flush=True)
        if page.exceptions or page.console_errors:
            raise ValueError("Browser errors during replay")
    comparisons = [c for study in out.values() for end in study["sensitivity"].values()
                   for c in end["comparisons"].values()]
    print("Paired contrasts",len(comparisons),
          "with changed N or W gates",sum(bool(c["changedGates"]) for c in comparisons),
          "with changed low-count decision",sum(c["changedRiskDecision"] for c in comparisons))
    if path:
        with path.open("x",encoding="utf8",newline="\n") as f:
            json.dump(dict(browser=version,studies=out),f,indent=2)
    print(f"Finished in {monotonic()-start:.1f}s using {version}")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json-out",type=Path)
    run(ap.parse_args().json_out)
