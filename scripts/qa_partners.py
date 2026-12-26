"""Real, offline tests of the partner study explorer. Requires local Chrome and websocket-client."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

from qa_browser_v041 import CDPSession, find_browser
from joint_outcomes import joint_counts

ROOT = Path(__file__).resolve().parents[1]
URL = (ROOT / "partners.html").as_uri()
BLOCKS = [f"{i:03d}" for i in range(46, 62)]


def ready(page, fail=False):
    for _ in range(120):
        state = page.eval_js("""document.readyState==='complete' && document.getElementById('error') &&
          (!document.getElementById('error').hidden?'error':document.getElementById('block')?'ok':'')""")
        if state:
            assert state == ("error" if fail else "ok"), page.eval_js("document.getElementById('error').innerText")
            return
        time.sleep(.1)
    raise RuntimeError("Partner page timed out")


def change(page, name, value, event="change"):
    return page.eval_js(f"""(() => {{
        const e=document.getElementById({json.dumps(name)});
        e.value={json.dumps(str(value))};
        if(e.value!=={json.dumps(str(value))}) throw Error('Invalid option');
        e.dispatchEvent(new Event({json.dumps(event)},{{bubbles:true}}));
        return true;
    }})()""")


def text(page, selector):
    return page.eval_js(f"document.querySelector({json.dumps(selector)}).textContent")


def fit(page):
    state = page.eval_js(r"""(() => {
      const w=document.documentElement.scrollWidth, t=document.body.innerText;
      return [w-document.documentElement.clientWidth, /NaN|undefined|Infinity|\[object Object\]/.test(t), document.querySelector('#error').hidden];
    })()""")
    assert state == [0, False, True], state


def percentages(shown, real):
    assert shown.endswith("%") and abs(float(shown[:-1])-100*real) < .005002, (shown, real)


def rows(root):
    out = {}
    for name in ("directions", "switches"):
        with (root / f"reports/v080_{name}.csv").open(encoding="utf8", newline="") as f:
            for r in csv.DictReader(f):
                key = (r["block"], int(r["i"]), r["direction"], r["arm"], int(r.get("time", r.get("ep"))))
                if key in out:
                    raise ValueError("Duplicate exported observation")
                out[key] = r
    return out


def check_overlap(page, ident, n, read):
    counts = joint_counts(n, read)
    seen = page.eval_js(f"""Object.fromEntries(Array.from(document.querySelectorAll('#{ident} button[data-joint]'),
        e=>[e.dataset.joint, Number(e.dataset.count)]))""")
    expected = {k:len(v) for k,v in counts.items()}
    assert seen == expected, (seen, expected)
    return counts


def verify_page(page, blocks, observations, mobile):
    touch = lambda sel: page.click_selector(sel, use_touch=mobile)
    assert page.eval_js("document.querySelector('#block').length") == 16
    if mobile:
        touch("#language")
        assert page.eval_js("document.documentElement.lang") == "en"
    lang="en" if mobile else "zh"
    for name in ("#home","#returns-link"):
        assert page.eval_js(f"new URL(document.querySelector('{name}').href).searchParams.get('lang')")==lang
    for block in BLOCKS:
        change(page, "block", block)
        r = blocks[block]["result"]
        end = list(r["steps"])[-1]
        cand = page.eval_js("document.querySelector('#candidate').value")
        assert page.eval_js("document.querySelectorAll('#method-table tbody tr').length") == len(r["arms"])
        keys = (["N2", "Wrecent", "Wall", "originalA"] if block == "053" else
                ["endN", "old1000", "cycleSuccess", "oldBefore"] if block == "054" else
                ["N", "W", "success", "lowDirections"])
        for k in keys:
            shown = text(page, f'[data-amount="{k}"] .value')
            value = r["steps"][end][cand][k]
            if k == "lowDirections":
                assert shown == f"{value} / {r['n']*2}"
            else:
                percentages(shown, value)
        table_keys = (["N2", "originalA", "previousB", "freshC", "Wrecent", "Wall"] if block=="053" else
                      ["oldBefore", "oldReady", "old200", "old1000", "endN", "endW"] if block=="054" else
                      ["N", "S", "R", "W", "success"])
        for i,d in ((0, "AB"), (r["n"]-1, "BA")):
            change(page,"pair",i)
            page.eval_js(f"document.getElementById('dir-{int(d=='BA')}').click()")
            obs=observations[block,i,d,cand,int(end)]
            actual=page.eval_js("Array.from(document.querySelectorAll('#point-table tbody tr:first-child td'),e=>e.textContent)")
            assert len(actual)==len(table_keys)
            for displayed, metric in zip(actual, table_keys):
                percentages(displayed, float(obs[metric]))
        fit(page)
        other = page.eval_js("document.querySelector('#reference').value")
        if block not in ("053", "054"):
            check_overlap(page,"joint",r["n"],lambda i,d: [observations[block,i,d,a,int(end)] for a in (cand,other)])
        change(page, "clock", 0, "input")
        start = list(r["steps"])[0]
        percentages(text(page,f'[data-amount="{keys[0]}"] .value'),r["steps"][start][cand][keys[0]])
        if block not in ("053","054"):
            assert text(page,'[data-amount="success"] .value') == "—"
        fit(page)
        # Test a non-default comparison with the same training set.
        third = next(a for a in r["arms"] if a not in (cand, other))
        change(page, "candidate", third)
        change(page, "reference", cand)
        percentages(text(page,f'[data-amount="{keys[1]}"] .value'),r["steps"][end][third][keys[1]])
        fit(page)
    print("16 studies, 32 CSV samples, 2 directions and 16 changed comparisons passed", flush=True)
    change(page, "block", "049")
    assert "95" in text(page,"#counts") and "25" in text(page,"#counts")
    assert page.eval_js("document.querySelectorAll('.bar-hit').length")==120
    page.eval_js("document.querySelector('.bar-hit').dispatchEvent(new MouseEvent('click',{bubbles:true}))")
    selected=int(page.eval_js("document.querySelector('#pair').value"))
    def paired_gain(i):
        return sum(float(observations["049",i,d,"Keep65",5000]["W"])-
                   float(observations["049",i,d,"N10",5000]["W"]) for d in ("AB","BA"))
    assert selected==min(range(120),key=paired_gain)
    counted=check_overlap(page,"joint",120,lambda i,d: [observations["049",i,d,a,5000] for a in ("Keep65","N10")])
    touch("#joint summary")
    for key in ("both","trade","roles","earned","limits","loss"):
        if counted[key]:
            touch("#joint-"+key)
            assert page.eval_js("document.getElementById('joint').open")
            assert int(page.eval_js("document.getElementById('pair').value")) in counted[key]
    fit(page)
    touch("#joint summary")
    with (ROOT/"reports/v080_selective.json").open(encoding="utf-8") as f:
        readout=json.load(f)["blocks"]
    with (ROOT/"reports/v080_selective.csv").open(encoding="utf8",newline="") as handle:
        recall_fields={(r["block"],int(r["i"]),r["direction"],r["arm"]):r for r in csv.DictReader(handle)}
    for b in ("067","068","069"):
        change(page,"confidence-study",b)
        s=readout[b]["result"]["scores"]
        got=page.eval_js("Array.from(document.querySelectorAll('#confidence-table tbody tr'),tr=>Array.from(tr.querySelectorAll('td'),c=>c.textContent))")
        assert len(got)==5
        for row,name in zip(got,["UL10","N10","Keep65","Restore","Rotate"]):
            for value,metric in zip(row[:4],("N","S","R","W")):
                percentages(value,s[name][metric])
            assert row[4].startswith(str(s[name]["lowDirections"])+" /")
        stats=readout[b]["result"]
        overlap=check_overlap(page,"recall-joint",stats["n"],
                              lambda i,d: [recall_fields[b,i,d,a] for a in ("Restore","N10")])
        if b=="067":
            touch("#recall-joint summary")
            touch("#recall-joint-both")
            idx=int(page.eval_js("document.getElementById('recall-pair').value"))
            assert idx//2 in overlap["both"]
            touch("#recall-joint summary")
            print("Joint gain panels match saved pairs and preserve row selection",flush=True)
        touch("#recall-low")
        assert page.eval_js(r"""[...document.querySelectorAll('.recall-scores small')].every(
          e=>!/^[-+]0\.00\s/.test(e.textContent))""")
        percentages(text(page,".recall-scores div:last-child strong"),s["Restore"]["minW"])
        selected=page.eval_js("document.querySelector('#recall-pair').value")
        assert int(selected) in range(2*stats["n"])
        change(page,"recall-pair",2*stats["n"]-1)
        expected=recall_fields[b,stats["n"]-1,"BA","Restore"]
        def match_panel(r):
            for j,key in enumerate(("N","S","R","W"),1):
                percentages(text(page,f".recall-scores div:nth-child({j}) strong"),float(r[key]))
        match_panel(expected)
        count=page.eval_js("document.querySelectorAll('[data-recall-row][aria-pressed=true]').length")
        assert count==int(expected["restored"])
        captured=text(page,"#confidence-decision")
        touch("#recall-none")
        match_panel(recall_fields[b,stats["n"]-1,"BA",stats["selected"]["base"]])
        touch("#recall-all")
        assert page.eval_js("document.querySelectorAll('[data-recall-row][aria-pressed=true]').length")==8
        touch('[data-recall-row="4"]')
        assert page.eval_js("document.querySelectorAll('[data-recall-row][aria-pressed=true]').length")==7
        percentages(text(page,".recall-scores div:nth-child(3) strong"),float(expected["R"]))
        assert text(page,"#confidence-decision")==captured
        touch("#recall-reset")
        match_panel(expected)
        fit(page)
    summary=json.loads((ROOT/"reports/v080_deployment.json").read_bytes())["blocks"]["071"]["result"]
    assert page.eval_js("document.getElementById('deploy-mode').value")=="both"
    for cohort,c in summary["cohorts"].items():
        change(page,"deploy-noise",cohort)
        for mode in ("sampled","sender","receiver","both"):
            change(page,"deploy-mode",mode)
            table=page.eval_js("""Array.from(document.querySelectorAll('#deploy-table tbody tr'),
                tr=>Array.from(tr.querySelectorAll('td'),td=>td.textContent))""")
            assert len(table)==5
            for idx,method in enumerate(("Split800","Ease16","Keep65","N10","Whole")):
                v=c["scores"][method+"/"+mode]
                for value,key in zip(table[idx],("N","S","R","W","success")):
                    percentages(value,v[key])
                assert table[idx][5]==f"{v['lowDirections']} / 160"
            fit(page)
        prior=text(page,"#deploy-tests")
        for ref,tag in (("Whole","allocation"),("Keep65","keep"),("N10","norm"),("sampled","readout"),("Ease16","method")):
            change(page,"deploy-ref",ref)
            stats=c["comparisons"][tag]
            counts=text(page,"#deploy-counts")
            for k in ("jointGains","sameOrBetterNAndHigherW"):
                assert f"{stats[k]} / 80" in counts
            assert text(page,"#deploy-tests")==prior
        touch("#deploy-limit summary")
        assert page.eval_js("document.getElementById('deploy-limit').open")
        for i,arm,d in ((1,"Keep65","AB"),(79,"Split800","BA")):
            change(page,"limit-dir",d)
            change(page,"limit-arm",arm)
            change(page,"limit-pair",i)
            assert text(page,"#limit-gap")
            assert text(page,"#deploy-tests")==prior
            bench=page.eval_js("document.querySelector('.limit-map code:last-child').textContent")
            assert sorted(bench.split())==list("12345678")
            fit(page)
        touch("#limit-case")
        expected_gap="12.474" if cohort=="clean" else "19.208"
        assert expected_gap in text(page,"#limit-gap")
        assert "→" in text(page,"#limit-extra")
        assert page.eval_js("document.getElementById('limit-arm').value")=="Split800"
        touch("#deploy-limit summary")
        touch("#deploy-shift summary")
        assert page.eval_js("document.getElementById('deploy-shift').open")
        for test in (0,7,20,40):
            change(page,"shift-noise",test,"input")
            assert text(page,"#shift-value")==str(test)+"%"
            display=page.eval_js("""Array.from(document.querySelectorAll('#shift-table [data-projected]'),
                                   el=>el.textContent)""")
            assert len(display)==4
            for q,method in enumerate(("Split800","Ease16")):
                stats=c["scores"][method+"/both"]
                for offset,key in enumerate(("N","W")):
                    raw=(stats[key]-c["noiseP"]/7)/(1-c["noiseP"]*8/7)
                    expected=raw*(1-test/100)+(1-raw)*test/700
                    percentages(display[2*q+offset],expected)
            assert text(page,"#deploy-tests")==prior
            fit(page)
        touch("#deploy-shift summary")
        touch("#deploy-tests summary")
        assert page.eval_js("document.getElementById('deploy-tests').open")
        fit(page)
        touch("#deploy-tests summary")
    print("071 both noise conditions, four readouts, five methods and both fixed verdicts passed",flush=True)
    compact=json.loads((ROOT/"reports/v080_deployment.json").read_bytes())["blocks"]["072"]
    with (ROOT/"reports/v080_compact.csv").open(encoding="utf8") as f:
        lookup={(int(row["i"]),row["direction"],row["arm"]):row for row in csv.DictReader(f)}
    assert len(lookup)==1440
    for level,group in compact["result"]["cohorts"].items():
        change(page,"compact-cohort",level)
        table=page.eval_js("""Array.from(document.querySelectorAll('#compact-scores tbody tr'),
              tr=>Array.from(tr.querySelectorAll('td'),td=>td.textContent))""")
        assert len(table)==3
        for i,arm in enumerate(("Full","Stop800","Short")):
            item=group["scores"][arm]
            for j,k in enumerate(("first1600","success","N","W")):
                percentages(table[i][j],item[k])
            assert table[i][4:]==[str(item[k])+" / 240" for k in ("miss","lowDirections")]
        touch("#compact-tests summary")
        assert page.eval_js("document.querySelectorAll('#compact-ci tbody tr').length")==3
        fit(page)
        touch("#compact-tests summary")
        touch("#compact-pairs summary")
        offset=120 if level=="noisy" else 0
        candidates=[(i,d) for i in range(offset,offset+120) for d in ("AB","BA")]
        def individual(i,d):
            desc=text(page,"#compact-identity")
            head=lookup[i,d,"Short"]
            assert f"{i+1} " in desc and f'{d} ' in desc and f'{head["A"]} / {head["B"]}' in desc
            obs=page.eval_js("""Array.from(document.querySelectorAll('#compact-individual tbody tr'),
                  r=>Array.from(r.querySelectorAll('td'),t=>t.textContent))""")
            assert len(obs)==3
            for values,name in zip(obs,("Full","Stop800","Short")):
                expect=lookup[i,d,name]
                assert values[0:2]==[expect["hits1600"],expect["hits"]]
                for k,value in zip("NSRW",values[2:],strict=True):
                    percentages(value,float(expect[k]))
            fit(page)
        change(page,"compact-pair",119)
        change(page,"compact-dir","BA")
        individual(offset+119,"BA")
        touch("#compact-weak")
        individual(*min(candidates,key=lambda key:float(lookup[(*key,"Short")]["W"])))
        def cost(key):
            return int(lookup[(*key,"Short")]["hits"])-int(lookup[(*key,"Stop800")]["hits"])
        worst=min(candidates,key=cost)
        if cost(worst)<0:
            touch("#compact-cost")
            individual(*worst)
        else:
            assert not page.eval_js("!!document.getElementById('compact-cost')")
        touch("#compact-pairs summary")
    touch("#compact-lengths summary")
    for i,item in enumerate(compact["screen"]["results"]):
        change(page,"compact-time",i,"input")
        assert text(page,"#compact-value")==str(item["length"])
        values=page.eval_js("Array.from(document.querySelectorAll('#compact-screen td'),e=>e.textContent)")
        assert values==[str(item[k][m])+" / 160" for k in ("clean","noisy") for m in ("wrong","disagree","different")]
    touch("#compact-demo summary")
    for name in ("hit","miss","miss","miss"):
        touch("#compact-"+name)
    assert text(page,"#compact-row .selected span")=="2"
    assert text(page,"#compact-row div:first-child strong")=="-1"
    for _ in range(7):
        touch("#compact-miss")
    assert text(page,"#compact-row .selected span")=="1"
    touch("#compact-reset")
    assert page.eval_js("Array.from(document.querySelectorAll('#compact-row strong')).every(s=>s.textContent==='0')")
    fit(page)
    print("072 both cohorts, fifteen screening lengths, packed decisions and reset passed",flush=True)
    touch("#case-loss")
    assert page.eval_js("document.getElementById('case-loss').getAttribute('aria-pressed')") == "true"
    before = text(page,"#point-table")
    touch("#train")
    assert text(page, "#point-table") == before
    assert page.eval_js("document.querySelectorAll('#local-table tbody tr').length") == 2
    touch("#language")
    assert page.eval_js("document.querySelectorAll('#local-table tbody tr').length") == 2
    assert page.eval_js("document.querySelector('#confidence-study').value")=="069"
    touch("#case-benefit")
    assert not page.eval_js("Boolean(document.querySelector('#local-table'))")
    change(page,"candidate","UL10")
    change(page,"pair",14)
    touch("#dir-0")
    touch("#train")
    # This seed exposes a rounding difference on some JS engines. The warning
    # must follow the observed difference, not a hard-coded sample index.
    assert page.eval_js("Boolean(document.getElementById('comparison'))")
    print("Real browser replay, pair 15 AB",text(page,"#comparison"))
    page.eval_js("""(() => {
        const original=window.SignalLab.replayBilateral;
        window.SignalLab.replayBilateral=args=>{
          const result=original(args);
          result.output.UL10.at(-2).N=0;
          return result;
        };
    })()""")
    saved = text(page,"#point-table")
    touch("#train")
    assert page.eval_js("document.getElementById('comparison').classList.contains('warn')")
    assert text(page, "#point-table") == saved
    assert "UL10" in text(page,"#gap-detail") and "0.0000%" in text(page,"#gap-detail")
    last=int(page.eval_js("document.getElementById('clock').value"))
    touch("#jump-gap")
    assert int(page.eval_js("document.getElementById('clock').value"))==last-1
    assert page.eval_js("document.getElementById('pair').value")=="14"
    assert text(page,"#local-table tbody td")=="0.00%"
    assert text(page,"#point-table tbody td")!="0.00%"
    touch("#jump-gap")
    assert int(page.eval_js("document.getElementById('clock').value"))==last
    assert text(page,"#point-table")==saved
    change(page,"pair",15)
    assert not page.eval_js("Boolean(document.getElementById('gap-detail'))")
    fit(page)
    assert not page.exceptions and not page.console_errors, (page.exceptions,page.console_errors)


def verify_fault(browser, mutation, variable='SIGNALLAB_PARTNERS'):
    with CDPSession(browser,"about:blank") as page:
        page.call("Page.addScriptToEvaluateOnNewDocument",{"source":
            """Object.defineProperty(window,'"""+variable+"""',{
              set(x){""" + mutation + """; this.qData=x;},get(){return this.qData;}
            });"""})
        page.call("Page.navigate",{"url":URL})
        ready(page, fail=True)
        assert page.eval_js("document.getElementById('summary').hidden")
        assert not page.exceptions and not page.console_errors


def verify_guide(browser, blocks):
    """Follow each example back to its own cohort and original report."""
    def load(part):
        return json.loads((ROOT / f"reports/v080_{part}.json").read_bytes())
    simple=("N","W","success")
    four=load("selective")["blocks"]["067"]["result"]
    long_visit=load("returns")["calibration"]["result"]["cases"]["long-0-20"]
    active=load("deployment")["blocks"]["071"]["result"]["cohorts"]["clean"]
    short=load("deployment")["blocks"]["072"]["result"]["cohorts"]["clean"]
    examples={
        "049":(blocks["049"]["result"]["steps"]["5000"],"N10","Keep65",simple,"partners.html?study=049&lang={lang}"),
        "059":(blocks["059"]["result"]["steps"]["5000"],"Keep65","Ease16",simple,"partners.html?study=059&lang={lang}"),
        "067":(four["scores"],"N10","Restore",simple,"partners.html?study=052&lang={lang}#confidence"),
        "070":(long_visit["scores"],"Cal1","Track",("total","first8","later"),"returns.html?test=20&lang={lang}#calibration"),
        "071":(active["scores"],"Ease16/both","Split800/both",simple,"partners.html?study=056&lang={lang}#deployment"),
        "072":(short["scores"],"Full","Short",simple,"partners.html?study=056&lang={lang}#compact")
    }
    for lang,width in [("zh",1360),("en",390)]:
        with CDPSession(browser,(ROOT / "index.html").as_uri()+"?lang="+lang) as page:
            page.set_viewport(width,880,mobile=width<500)
            page.wait_ui_ready()
            page.click_selector("#tab-v080")
            for k,(scores,ref,cand,fields,url) in examples.items():
                change(page,"guide-case",k)
                panel=page.eval_js("""(() => {
                    const el=document.querySelector('#partner-guide');
                    return {link:el.querySelector('a').getAttribute('href'),
                        focus:document.activeElement.id,
                        overflow:el.scrollWidth-el.clientWidth,
                        rows:Array.from(el.querySelectorAll('[data-guide-measure]'),
                            d=>[d.dataset.guideMeasure,d.querySelector('span').textContent,d.querySelector('strong').textContent])};
                })()""")
                assert panel["link"]==url.format(lang=lang) and panel["focus"]=="guide-case",panel
                assert panel["overflow"]==0 and [v[0] for v in panel["rows"]]==list(fields),panel
                for field,x,y in panel["rows"]:
                    percentages(x,scores[ref][field])
                    percentages(y,scores[cand][field])
            # Local mutations are confined to an isolated, disposable browser profile.
            for change_entry in ("v.n*=2", "v.candidate=v.reference", "v.measures.N[1]=NaN", "delete v.measures.W"):
                page.eval_js("""(() => {
                    const g=window.SIGNALLAB_EXPERIMENTS.v080PartnerStudies.guide;
                    const v=g['072'], copy=JSON.stringify(v);
                    """+change_entry+""";
                    document.getElementById('tab-v080').click();
                    g['072']=JSON.parse(copy);
                })()""")
                assert not page.eval_js("!!document.querySelector('#guide-link')")
                page.click_selector("#tab-v080")
                assert page.eval_js("document.getElementById('guide-case').value")=="072"
            assert not page.console_errors and not page.exceptions,(page.console_errors,page.exceptions)
    print("Six training examples checked in both languages against saved scores, links and malformed input.",flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--screenshots", action="store_true")
    args=ap.parse_args()
    blocks=json.loads((ROOT/"reports/v080_bilateral.json").read_text(encoding="utf-8"))["blocks"]
    observations=rows(ROOT)
    browser=find_browser()
    for mobile in [False,True]:
        with CDPSession(browser,URL) as page:
            ready(page)
            page.set_viewport(390 if mobile else 1440,844 if mobile else 900,mobile=mobile)
            fit(page)
            if args.screenshots:
                page.screenshot(ROOT / ("assets/screenshot_v080_mobile.png" if mobile else "assets/screenshot_v080_partners.png"))
            verify_page(page,blocks,observations,mobile)
            for width in [320, 768]:
                page.set_viewport(width,844,mobile=mobile)
                fit(page)
    for mutation in ["delete x.details['049']",
                     "x.blocks['049'].result.comparisons['5000']['Keep65-N10'].both=false",
                     "x.details['049'].points[0][0][0][2][0]=.31"]:
        verify_fault(browser,mutation)
    for mutation in ["x.blocks['067'].result.recommend=false", "x.snapshots['068'][0].directions.BA.UL10[0]='A'"]:
        verify_fault(browser,mutation,"SIGNALLAB_SELECTIVE")
    for mutation in ["x.blocks['071'].result.decisions.method.passed=!x.blocks['071'].result.decisions.method.passed",
                     "x.snapshots[95].directions.AB.Keep65=x.snapshots[95].directions.AB.Whole",
                     "x.activeReadoutOnly=false", "x.compactRows[17].probes=0",
                     "x.blocks['072'].screen.selected=400", "x.blocks['072'].result.packedBytes.Short=4"]:
        verify_fault(browser,mutation,"SIGNALLAB_DEPLOYMENT")
    verify_guide(browser,blocks)
    print("[PASS] Offline bilingual partner studies, replay, layout, eleven data faults and four guide faults.")


if __name__=="__main__":
    main()
