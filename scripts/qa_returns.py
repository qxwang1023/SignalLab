"""Offline browser comparisons against the return CSV, saved traces and study decisions."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

from qa_browser_v041 import CDPSession, find_browser
from qa_partners import change, fit, percentages, text
from return_analysis import decode_log, measure

ROOT=Path(__file__).resolve().parents[1]
URL=(ROOT/"returns.html").as_uri()


def ready(p, broken=False):
    for _ in range(160):
        result=p.eval_js("""document.readyState==='complete'&&document.getElementById('error')&&
          (!document.getElementById('error').hidden?'error':document.querySelector('#scenario')?'ok':'')""")
        if result:
            assert result==("error" if broken else "ok"),text(p,"#error")
            return
        time.sleep(.1)
    raise RuntimeError("Timeline failed to initialize")


def verify_event(p, rec, arm, i, en):
    saved=decode_log(rec["traces"][arm],sum(n for ctx,n in rec["schedule"]))
    observed=p.eval_js("""Array.from(document.querySelectorAll('#observations article:first-child .choice-line'),
        row=>[row.children[1].className, row.children[2].className, row.children[1].innerText])""")
    expected=[]
    for k in (0,1):
        bank=(saved[i]>>k)&1
        success=(saved[i]>>(k+2))&1
        expected.append(["new-bank" if bank else "old-bank","correct" if success else "incorrect",
                         ("New code" if bank else "Old code") if en else ("新表" if bank else "旧表")])
    assert observed==expected,(observed,expected)
    assert p.eval_js("document.querySelector('#clock').value")==str(i)


def verify_recovery(p, records, arm, ref, side):
    """Compare every displayed tick with the raw traces, including separate old and new visits."""
    totals=[[0.0]*8 for _ in range(2)]
    for sample in records:
        for d in ("AB","BA"):
            rec=sample["directions"][d]
            length=sum(n for _,n in rec["schedule"])
            for method,key in enumerate((arm,ref)):
                values=decode_log(rec["traces"][key],length)
                earned=[0]*8
                denom=at=0
                for j,(current,n) in enumerate(rec["schedule"]):
                    if j and side in ("all", "new" if current else "old"):
                        for k,event in enumerate(values[at:at+8]):
                            earned[k]+=int(bool(event&4))+(int(bool(event&8)) if not current else 0)
                        denom+=1 if current else 2
                    at+=n
                for k,hits in enumerate(earned):
                    totals[method][k]+=hits/denom/(len(records)*2)
    p.eval_js(f"""document.querySelector('#recovery [data-side="{side}"]').click()""")
    visible=p.eval_js("""Array.from(document.querySelectorAll('#recovery tbody tr'),
      r=>Array.from(r.querySelectorAll('td'),cell=>cell.textContent))""")
    assert len(visible)==8
    for k,fields in enumerate(visible):
        for method in range(2):
            percentages(fields[method],totals[method][k])
    p.eval_js("""document.querySelector('#recovery [data-tick="7"]').click()""")
    assert p.eval_js("""document.querySelector('#recovery [data-tick="7"]').ariaPressed""")=="true"
    for method in range(2):
        percentages(text(p,f"#tick-result span:nth-of-type({method+1}) b"),totals[method][7])


def run(p, mobile, studies, csv_index, calibration):
    def click(id):
        p.click_selector(id,use_touch=mobile)
    if mobile:
        click("#language")
    assert p.eval_js("document.querySelector('#screening tbody').rows.length")==20
    for block in ("063","064","065","066"):
        change(p,"scenario",block)
        body=studies[block]["result"]
        arm=body["candidate"]
        assert text(p,"#arm option:checked").find(arm)>=0
        for field in ("total","N","W","first8"):
            percentages(text(p,f'[data-amount="{field}"] .value'),body["scores"][arm][field])
        if body["passed"] is not None:
            expected=(("All five" if body["passed"] else "At least one") if mobile else
                      ("五项均通过" if body["passed"] else "五项未全部通过"))
            assert expected in text(p,"#decision")
        data=json.loads((ROOT/f"runs/{block}/results.json").read_bytes())
        for side in ("all","old","new"):
            verify_recovery(p,data["records"],arm,"Current",side)
        for ix,d in ((0,"AB"),(body["n"]-1,"BA")):
            change(p,"pair",ix)
            p.eval_js(f"document.querySelector('#dir-{d}').click()")
            rec=data["records"][ix]["directions"][d]
            row=csv_index[block,ix,d,arm]
            measured=measure(rec["schedule"],rec["traces"][arm])
            for key,value in measured.items():
                assert float(row[key])==value
            first=rec["schedule"][0][1]
            verify_event(p,rec,arm,first,mobile)
            assert "1–" in text(p,"#tick-window")
            for idx in (0,first+1,first+4,measured["ticks"]-1):
                change(p,"clock",idx,"input")
                verify_event(p,rec,arm,idx,mobile)
            click("#next-switch")
            verify_event(p,rec,arm,0,mobile)
            click("#next")
            verify_event(p,rec,arm,1,mobile)
            click("#next-switch")
            verify_event(p,rec,arm,first,mobile)
            p.eval_js("document.querySelector('[data-section=\"9\"]').click()")
            verify_event(p,rec,arm,sum(n for _,n in rec["schedule"][:9]),mobile)
        change(p,"arm","Known")
        change(p,"ref",arm)
        for field in ("total","N","W","first8"):
            percentages(text(p,f'[data-amount="{field}"] .value'),body["scores"]["Known"][field])
        fit(p)
        print("Timeline",block,"mobile" if mobile else "desktop","passed")
    for span in ("long","short"):
        change(p,"exposure-length",span)
        for train in ("0","20"):
            change(p,"exposure-train",train)
            for test in ("0","20"):
                change(p,"exposure-test",test)
                case=calibration["cases"][f"{span}-{train}-{test}"]
                rows=p.eval_js("""Array.from(document.querySelectorAll('#calibration tbody')[0].rows,
                    row=>Array.from(row.cells,cell=>cell.textContent))""")
                assert len(rows)==7
                for name,total,n,w,*_ in rows:
                    for v,k in ((total,"total"),(n,"N"),(w,"W")):
                        percentages(v,case["scores"][name][k])
                assert p.eval_js("document.querySelector('#arm').value")=="Known"
                fit(p)
    click("#language")
    assert p.eval_js("document.querySelector('#exposure-length').value")=="short"
    assert p.eval_js("document.querySelector('#scenario').value")=="066"
    assert p.eval_js("document.querySelector('#arm').value")=="Known"
    fit(p)
    assert not p.console_errors and not p.exceptions,(p.console_errors,p.exceptions)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--screenshots",action="store_true")
    args=ap.parse_args()
    evidence=json.loads((ROOT/"reports/v080_returns.json").read_bytes())
    studies=evidence["blocks"]
    with (ROOT/"reports/v080_returns.csv").open(encoding="utf-8",newline="") as f:
        csv_index={(r["block"],int(r["i"]),r["direction"],r["arm"]):r for r in csv.DictReader(f)}
    browser=find_browser()
    for mobile in (False,True):
        with CDPSession(browser,URL) as p:
            ready(p)
            p.set_viewport(390 if mobile else 1440,844 if mobile else 940,mobile=mobile)
            if args.screenshots:
                p.screenshot(ROOT/("assets/screenshot_v080_returns_mobile.png" if mobile else "assets/screenshot_v080_returns.png"))
            run(p,mobile,studies,csv_index,evidence["calibration"]["result"])
            for width in (320,768):
                p.set_viewport(width,834,mobile=mobile)
                fit(p)
    for mutation in ["x.blocks['064'].result.vs.Known.W.lo+=0.001",
                     "x.details['066'].samples[7].teams.A+=10",
                     "x.calibration.result.decisions.Track.passed=!x.calibration.result.decisions.Track.passed",
                     "delete x.details['064']", "x.blocks['063'].result.scores.Current.total=0",
                     "x.details['063'].samples[0].directions.AB.traces.Known='A'"]:
        with CDPSession(browser,"about:blank") as p:
            p.call("Page.addScriptToEvaluateOnNewDocument",{"source":
                """Object.defineProperty(window,'SIGNALLAB_RETURNS',{set(x){"""+mutation+
                """;this.hdata=x;},get(){return this.hdata;}});"""})
            p.call("Page.navigate",{"url":URL})
            ready(p,True)
            assert p.eval_js("document.getElementById('timeline').hidden")
            assert not p.console_errors and not p.exceptions
    print("[PASS] Hidden partner timeline in both languages including six corruptions.")


if __name__=="__main__":
    main()
