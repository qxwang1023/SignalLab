"""
SignalLab v0.6.0 Discriminative Real-Browser QA & Regression Suite (Q39: R6-R8, N5 + 11 Fault Meta-Checks).

Covers BOTH offline `file://` AND temporary `127.0.0.1` HTTP static server,
at BOTH Desktop `1440x900` AND Touch Mobile `390x844`,
testing BOTH `p=0` and `p=0.875` forced flip in ZH and EN, real downloads & `<input type="file">` uploads,
per-round Tab focus + AXTree + independent score tally + history clear & page-reload persistence,
R6 pinned history during BOTH normal training AND AB/BA readaptation + 80-cp thinning,
R7 last-checkpoint matrix conflict + duplicate checkpoints + 1.15 MB normalized >2 MiB rejection + valid earlier-cp acceptance,
R8 live vs last-checkpoint identical eval stream + zero-noise K-change cancellation + pending notice + speed-invariant eval,
N5 dynamic per-checkpoint 20-pair details (all 7 arms incl. F), honest 15k unprobed gradient notice, dataset switcher (no hardcoded 99.27%/16.4%),
real CDP `Fetch.failRequest` Worker recovery, AND 10 isolated fault-injection meta-checks using the EXACT SAME normal assertions!
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from qa_browser_v041 import CDPSession, LocalStaticServer, find_browser
from qa_browser_v050 import (
    _run_blind_quiz_and_verify,
    assert_q27_tab_matches_summary,
    assert_r6_pinned_checkpoint_stable_across_thinning,
    assert_r8_readapt_to_train_pause_sync,
    assert_readapt_exact_milestones,
)


def assert_r6_readapt_pinned_single_episode_stable(cdp: CDPSession) -> tuple[bool, str]:
    """Q39 R6: During active AB readaptation, pinning historical checkpoint 1 (ep=500) keeps single-episode target/symbol/explain frozen!"""
    cdp.click_selector("#btn-load-canonical")
    cdp.click_selector('[data-pairing="AB"]')
    # Start at 'slow' (2 batches / 240ms) so readaptation never finishes 5000 ep before pinning checkpoint 1!
    cdp.eval_js("document.getElementById('ctrl-speed').value='slow'; document.getElementById('ctrl-speed').dispatchEvent(new Event('change'));")
    cdp.click_selector("#btn-readapt")
    for _ in range(40):
        if cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().readaptEpisodes") >= 50:
            break
        time.sleep(0.05)
    # Pin checkpoint index 1 (ep=500) WHILE background readaptation is active (< 5000 ep), record baseline snap, then ramp to 'fast'!
    cdp.eval_js("(() => { const sl = document.getElementById('checkpoint-slider'); sl.value='1'; sl.dispatchEvent(new Event('input', {bubbles:true})); })()")
    snap_js = """(() => {
        const st = window.__SIGNALLAB_UI__.getStateSummary();
        return {
            raEp: st.readaptEpisodes,
            shownEp: document.getElementById('val-episodes').textContent.trim(),
            sampled: document.getElementById('val-sampled').textContent.trim(),
            target: document.getElementById('sender-target-stage').textContent.trim(),
            channel: document.getElementById('channel-stage').textContent.trim(),
            explain: document.getElementById('explain-text').textContent.trim()
        };
    })()"""
    snaps = [cdp.eval_js(snap_js)]
    cdp.eval_js("document.getElementById('ctrl-speed').value='fast'; document.getElementById('ctrl-speed').dispatchEvent(new Event('change'));")
    for _ in range(6):
        time.sleep(0.12)
        snaps.append(cdp.eval_js(snap_js))
    cdp.click_selector("#btn-pause")
    ra_progressed = snaps[-1]["raEp"] > snaps[0]["raEp"]
    ep_fixed = all(s["shownEp"] == snaps[0]["shownEp"] for s in snaps)
    sampled_fixed = len({s["sampled"] for s in snaps}) == 1
    target_fixed = len({s["target"] for s in snaps}) == 1
    channel_fixed = len({s["channel"] for s in snaps}) == 1
    explain_fixed = len({s["explain"] for s in snaps}) == 1
    ok = ra_progressed and ep_fixed and sampled_fixed and target_fixed and channel_fixed and explain_fixed
    return ok, (
        f"raProg={ra_progressed}({snaps[0]['raEp']}->{snaps[-1]['raEp']}), "
        f"epFixed={ep_fixed}, sampledFixed={sampled_fixed}, targetFixed={target_fixed}, channelFixed={channel_fixed}, explainFixed={explain_fixed}"
    )


def assert_r8_live_vs_last_cp_identical_eval(cdp: CDPSession) -> tuple[bool, str]:
    """Q39 R8: Live ep=15000 and last historical checkpoint ep=15000 (identical matrices, AA) MUST yield identical sampled accuracy!"""
    cdp.click_selector("#btn-load-canonical")
    live = cdp.eval_js("""({
        ep: document.getElementById('val-episodes').textContent.trim(),
        analytic: document.getElementById('val-analytic').textContent.trim(),
        sampled: document.getElementById('val-sampled').textContent.trim()
    })""")
    # Move slider to last checkpoint (max - 1, which is ep=15000 in canonical snapshot!)
    hist = cdp.eval_js("""(() => {
        const sl = document.getElementById('checkpoint-slider');
        sl.value = String(Number(sl.max) - 1);
        sl.dispatchEvent(new Event('input', {bubbles:true}));
        return {
            ep: document.getElementById('val-episodes').textContent.trim(),
            analytic: document.getElementById('val-analytic').textContent.trim(),
            sampled: document.getElementById('val-sampled').textContent.trim(),
            badge: document.getElementById('mode-badge').textContent.trim()
        };
    })()""")
    ok = (
        live["ep"] == "15000"
        and hist["ep"] == "15000"
        and live["analytic"] == hist["analytic"]
        and live["sampled"] == hist["sampled"]
    )
    return ok, f"live={live}, histLastCp={hist}"


def assert_r8_k_change_stops_zero_noise_readapt(cdp: CDPSession) -> tuple[bool, str]:
    """Q39 R8: Changing ctrl-k from 8 to 2 during zero-noise AB readaptation MUST cancel active K=8 compute immediately!"""
    cdp.click_selector("#btn-load-canonical")
    cdp.click_selector('[data-pairing="AB"]')
    cdp.eval_js("document.getElementById('ctrl-speed').value='slow'; document.getElementById('ctrl-speed').dispatchEvent(new Event('change'));")
    cdp.click_selector("#btn-readapt")
    for _ in range(40):
        if cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().readaptEpisodes") >= 50:
            break
        time.sleep(0.05)
    cdp.eval_js("(() => { const el = document.getElementById('ctrl-k'); el.value='2'; el.dispatchEvent(new Event('change', {bubbles:true})); })()")
    ep_right_after = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().readaptEpisodes")
    time.sleep(0.35)
    after = cdp.eval_js("""({
        st: window.__SIGNALLAB_UI__.getStateSummary(),
        toast: document.getElementById('json-toast').textContent.trim()
    })""")
    ok = (
        (not after["st"]["isReadapting"])
        and (not after["st"]["isTraining"])
        and after["st"]["readaptEpisodes"] == ep_right_after
        and after["st"]["readaptEpisodes"] == 0
        and ("K=2" in after["toast"])
    )
    return ok, f"epRightAfter={ep_right_after}, afterEp={after['st']['readaptEpisodes']}, isRA={after['st']['isReadapting']}, toast={after['toast']!r}"


def assert_n5_mechanisms_traceable_ui(cdp: CDPSession, summary_doc: dict) -> tuple[bool, str]:
    """
    Q39 N5 check:
    - Dynamic per-checkpoint 20-pair details (updates on 1000 vs 5000, includes Arm F!)
    - Selecting 15000 shows honest '#mech-grad-not-probed' instead of falling back to 1000!
    - oneShotMultiplier shown, zero hardcoded 99.27% when switching to runs/013 replication dataset!
    - All 7 arm means at 5,000 and 15,000 match summary.json!
    """
    fm = summary_doc["forgettingMechanisms"]
    repl = summary_doc["forgettingExtensions"]["replication"]
    cdp.eval_js("document.querySelector('#batch-tabs [data-tab=\"mechanisms\"]').click();")
    time.sleep(0.2)

    # Ensure main011 selected
    cdp.eval_js("(() => { const b = document.querySelector('.mech-ds-btn[data-ds=\"main011\"]'); if (b) b.click(); })()")

    # Check ep=5000
    cdp.eval_js("document.querySelector('.mech-ep-btn[data-ep=\"5000\"]').click();")
    s5 = cdp.eval_js("""(() => {
        const body = document.getElementById('batch-panel-body');
        const det = document.getElementById('mech-pair-details');
        const headers = det ? Array.from(det.querySelectorAll('thead th')).map(x => x.textContent.trim()) : [];
        const firstRow = det && det.querySelector('tbody tr') ? det.querySelector('tbody tr').textContent : '';
        const rows = det ? det.querySelectorAll('tbody tr').length : 0;
        const imgs = Array.from(body.querySelectorAll('img')).map(i => ({ complete: i.complete, nw: i.naturalWidth }));
        return { text: body.textContent, headers, firstRow, rows, imgs };
    })()""")

    # Check ep=1000 -> 20-pair details table MUST update from 5000 to 1000!
    cdp.eval_js("document.querySelector('.mech-ep-btn[data-ep=\"1000\"]').click();")
    s1 = cdp.eval_js("""(() => {
        const det = document.getElementById('mech-pair-details');
        const headers = det ? Array.from(det.querySelectorAll('thead th')).map(x => x.textContent.trim()) : [];
        const firstRow = det && det.querySelector('tbody tr') ? det.querySelector('tbody tr').textContent : '';
        return { headers, firstRow };
    })()""")

    # Check ep=15000 -> MUST show honest unprobed notice (NOT fallback to probe Ep 1000!)
    cdp.eval_js("document.querySelector('.mech-ep-btn[data-ep=\"15000\"]').click();")
    s15 = cdp.eval_js("""(() => {
        const body = document.getElementById('batch-panel-body');
        const np = document.getElementById('mech-grad-not-probed');
        return {
            hasNotProbed: Boolean(np && np.textContent.trim().length > 10),
            text: body.textContent,
            hasFallback1000Probe: body.textContent.includes('Probe Ep 1000') || body.textContent.includes('探针回合 1000')
        };
    })()""")

    # Switch dataset to replication (runs/013) -> verify dynamic ep=0 start retention (NOT hardcoded 99.27%!)
    cdp.eval_js("document.querySelector('.mech-ds-btn[data-ds=\"replication\"]').click();")
    cdp.eval_js("document.querySelector('.mech-ep-btn[data-ep=\"5000\"]').click();")
    s_repl = cdp.eval_js("document.getElementById('batch-panel-body').textContent")
    # Restore main011 @ 5000
    cdp.eval_js("document.querySelector('.mech-ds-btn[data-ds=\"main011\"]').click();")
    cdp.eval_js("document.querySelector('.mech-ep-btn[data-ep=\"5000\"]').click();")

    i5k = fm["checkpoints"].index(5000)
    i15k = fm["checkpoints"].index(15000)
    all7_5k = all(f"{fm['byArm'][a][i5k]['mean']*100:.1f}%" in s5["text"] for a in fm["arms"])
    all7_15k = all(f"{fm['byArm'][a][i15k]['mean']*100:.1f}%" in s15["text"] for a in fm["arms"])
    has_f_5k = "F@5000" in s5["headers"]
    has_f_1k = "F@1000" in s1["headers"]
    table_updates = ("A@5000" in s5["headers"]) and ("A@1000" in s1["headers"]) and (s5["firstRow"] != s1["firstRow"])
    imgs_ok = len(s5["imgs"]) >= 3 and all(im["complete"] and im["nw"] > 0 for im in s5["imgs"])
    repl_start0 = f"{repl['returnToOriginal']['E']['meanRetention'][0]['mean']*100:.2f}%"
    repl_eb5 = f"{repl['primaryDiffEB5000']['mean']*100:+.2f}"
    dynamic_no_hardcode = (repl_start0 in s_repl) and (repl_eb5 in s_repl) and ("99.27%" not in s_repl)
    osm_ok = f"{fm['oneShotMultiplier']:.6f}" in s5["text"]

    ok = (
        imgs_ok and s5["rows"] == 20 and all7_5k and all7_15k
        and has_f_5k and has_f_1k and table_updates
        and s15["hasNotProbed"] and (not s15["hasFallback1000Probe"])
        and dynamic_no_hardcode and osm_ok
    )
    return ok, (
        f"rows={s5['rows']}, all7(5k={all7_5k},15k={all7_15k}), hasF(5k={has_f_5k},1k={has_f_1k}), "
        f"tableUpdates={table_updates}, notProbed15k={s15['hasNotProbed']}(noFallback={not s15['hasFallback1000Probe']}), "
        f"dynamicRepl={dynamic_no_hardcode}({repl_start0}), osm={osm_ok}"
    )


def assert_r7_import_guards(cdp: CDPSession) -> tuple[bool, str]:
    """Q39 R7: Closed round-trip + valid earlier cp + reject last-cp matrix conflict, dup cp, 1.15MB norm >2MiB, A=15k/B=25, swapped IDs."""
    cdp.click_selector("#btn-load-canonical")
    base_snap = json.loads(cdp.eval_js("window.__SIGNALLAB_UI__.exportJSON()"))

    # 3a: Omitted teamA.seed normalizes & closes round-trip
    omit_seed = json.loads(json.dumps(base_snap))
    del omit_seed["teamA"]["seed"]
    omit_file = Path(cdp.tmp_dir) / "omit_teamA_seed.json"
    omit_file.write_text(json.dumps(omit_seed), encoding="utf-8")
    cdp.upload_file("#input-import-file", omit_file)
    re_exported = cdp.eval_js("window.__SIGNALLAB_UI__.exportJSON()")
    re_file = Path(cdp.tmp_dir) / "re_exported_seed.json"
    re_file.write_text(re_exported, encoding="utf-8")
    cdp.upload_file("#input-import-file", re_file)
    rt_ok = ("toast-ok" in cdp.eval_js("document.getElementById('json-toast').className"))

    # 3b: Valid earlier checkpoint (lastCp.ep < liveEp) MUST pass
    earlier = json.loads(json.dumps(base_snap))
    earlier["checkpoints"] = [earlier["checkpoints"][0]]
    earlier_file = Path(cdp.tmp_dir) / "valid_earlier_cp.json"
    earlier_file.write_text(json.dumps(earlier), encoding="utf-8")
    cdp.upload_file("#input-import-file", earlier_file)
    earlier_ok = ("toast-ok" in cdp.eval_js("document.getElementById('json-toast').className"))

    # 3c: All bad snapshots MUST be rejected with zero state mutation!
    cdp.click_selector("#btn-load-canonical")
    fp_pre_r7 = cdp.eval_js("window.__SIGNALLAB_UI__.getIsolationFingerprint()")
    bad_r7 = []

    cp_conflict = json.loads(json.dumps(base_snap))
    cp_conflict["checkpoints"][-1]["teamASenderLogits"] = cp_conflict["checkpoints"][0]["teamASenderLogits"]
    bad_r7.append(("last_cp_15000_ep0_matrix_conflict", json.dumps(cp_conflict)))

    dup_cp = json.loads(json.dumps(base_snap))
    dup_cp["checkpoints"].append(json.loads(json.dumps(dup_cp["checkpoints"][-1])))
    bad_r7.append(("duplicate_cp_ep", json.dumps(dup_cp)))

    big_seed = json.loads(json.dumps(base_snap))
    big_seed["seedA"] = "S" * 1100000
    del big_seed["teamA"]["seed"]
    bad_r7.append(("long_seed_exceeds_2MiB_after_norm", json.dumps(big_seed)))

    m_prog = json.loads(json.dumps(base_snap))
    m_prog["teamB"]["episodes"] = 25
    m_prog["teamB"]["batches"] = 1
    m_prog["checkpoints"] = []
    bad_r7.append(("mixed_progress_15000_25", json.dumps(m_prog)))

    sw_ab = json.loads(json.dumps(base_snap))
    sw_ab["teamA"]["teamId"] = "B"
    sw_ab["teamB"]["teamId"] = "A"
    bad_r7.append(("swapped_AB_ids", json.dumps(sw_ab)))

    bad_r7_ok = True
    bad_r7_fail = ""
    for bname, btxt in bad_r7:
        bf = Path(cdp.tmp_dir) / f"r7_{bname}.json"
        bf.write_text(btxt, encoding="utf-8")
        cdp.upload_file("#input-import-file", bf)
        t_cls = cdp.eval_js("document.getElementById('json-toast').className")
        if "toast-err" not in t_cls or cdp.eval_js("window.__SIGNALLAB_UI__.getIsolationFingerprint()") != fp_pre_r7:
            bad_r7_ok = False
            bad_r7_fail = bname
            break

    return (
        rt_ok and earlier_ok and bad_r7_ok,
        f"rt={rt_ok}, earlierOk={earlier_ok}, allBadRejected={bad_r7_ok}" + (f" failed={bad_r7_fail}" if bad_r7_fail else ""),
    )


def run_qa(save_screenshots: bool = True) -> int:
    browser = find_browser()
    index_uri = (ROOT / "index.html").as_uri()
    summary_doc = json.loads((ROOT / "reports" / "summary.json").read_text(encoding="utf-8"))
    checks: list[tuple[str, bool, str]] = []

    def record(name: str, ok: bool, detail: str = "") -> None:
        checks.append((name, ok, detail))
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {name}" + (f" — {detail}" if detail else ""))
        if not ok:
            raise AssertionError(f"QA FAILED: {name} | {detail}")

    print("=== Part A: Offline file:// Desktop 1440x900 & Touch Mobile 390x844 (Q39 v0.6.0) ===")
    with CDPSession(browser, index_uri, 1440, 900) as cdp:
        cdp.set_viewport(1440, 900, mobile=False)
        cdp.wait_ui_ready()

        # A1: Canonical snapshot + Q19 & Q27 exact summary numeric verification
        st0 = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary()")
        cdp.eval_js("document.querySelector('#batch-tabs [data-tab=\"forgetting\"]').click();")
        fg_html = cdp.eval_js("document.getElementById('batch-panel-body').innerHTML")
        q27_ok, q27_det = assert_q27_tab_matches_summary(cdp, summary_doc)
        record(
            "A1 Canonical snapshot + Q19 & Q27 tabs match reports/summary.json numerically",
            st0["episodesA"] == 15000 and "forgetting_paired.svg" in fg_html and q27_ok,
            f"AA={st0['cross']['AA']*100:.2f}%, {q27_det}",
        )

        # A2: R6 — Pinned historical checkpoint across fast training, 80-cp thinning, AND AB readaptation!
        r6_train_ok, r6_train_det = assert_r6_pinned_checkpoint_stable_across_thinning(cdp)
        r6_ra_ok, r6_ra_det = assert_r6_readapt_pinned_single_episode_stable(cdp)
        record(
            "A2 Q39 R6 Historical checkpoint pinned across fast training, 80-cp thinning, AND AB readaptation",
            r6_train_ok and r6_ra_ok,
            f"train: {r6_train_det} | readapt: {r6_ra_det}",
        )

        # A3: R7 — Closed JSON round-trip + reject last-cp matrix conflict, duplicate cp, 1.15MB normalized >2MiB, A=15000/B=25, swapped IDs; accept valid earlier cp!
        r7_ok, r7_det = assert_r7_import_guards(cdp)
        record(
            "A3 Q39 R7 Closed round-trip + accept earlier cp + reject last-cp conflict, dup cp, 1.15MB norm >2MiB, A=15k/B=25",
            r7_ok,
            r7_det,
        )

        # A4: R8 — Live vs last-cp identical eval + zero-noise K-change cancels readapt + speed-invariant eval + readapt->train pause sync
        r8_live_cp_ok, r8_live_cp_det = assert_r8_live_vs_last_cp_identical_eval(cdp)
        r8_k_ok, r8_k_det = assert_r8_k_change_stops_zero_noise_readapt(cdp)
        r8_sync_ok, r8_sync_det = assert_r8_readapt_to_train_pause_sync(cdp)

        def run_ab_5k(speed_name: str) -> dict:
            cdp.click_selector("#btn-load-canonical")
            cdp.click_selector('[data-pairing="AB"]')
            cdp.eval_js(f"document.getElementById('ctrl-speed').value='{speed_name}'; document.getElementById('ctrl-speed').dispatchEvent(new Event('change'));")
            cdp.click_selector("#btn-readapt")
            for _ in range(220):
                st = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary()")
                if not st["isReadapting"] and st["readaptEpisodes"] >= 5000:
                    break
                time.sleep(0.08)
            return cdp.eval_js("""({
                readaptFp: JSON.stringify(JSON.parse(window.__SIGNALLAB_UI__.getIsolationFingerprint()).readapt),
                evalRng: window.__SIGNALLAB_UI__.getStateSummary().evalRngState,
                sampledText: document.getElementById('val-sampled').textContent.trim(),
                ep: window.__SIGNALLAB_UI__.getStateSummary().readaptEpisodes
            })""")

        ra_fast = run_ab_5k("fast")
        ra_norm = run_ab_5k("normal")
        speed_ok = (ra_fast == ra_norm and ra_fast["ep"] == 5000)

        record(
            "A4 Q39 R8 Live==LastCp eval + zero-noise K-change stops readapt + speed-invariant 5k + readapt->train sync",
            r8_live_cp_ok and r8_k_ok and r8_sync_ok and speed_ok,
            f"liveVsCp: {r8_live_cp_det} | kChange: {r8_k_det} | speedOk={speed_ok} | {r8_sync_det}",
        )

        # A5: N5 — Dynamic 7-arm mechanisms tab (all 7 arms + F in per-cp 20-pair table, honest 15k unprobed, dynamic dataset switch)
        n5_ok, n5_det = assert_n5_mechanisms_traceable_ui(cdp, summary_doc)
        record("A5 Q39 N5 Mechanisms tab: per-cp 20-pair + F, honest 15k unprobed, dynamic dataset/multiplier", n5_ok, n5_det)

        # A5b: v0.6.0 Retention & Return tab (Q40 + Q42 + Q43 + Q44 + X1-X3, 3 new SVGs, bilingual ZH/EN, exact numbers)
        v6_sum = summary_doc.get("v060RetentionStudies") or {}
        if v6_sum.get("q42") and v6_sum.get("q43") and v6_sum.get("q44"):
            cdp.eval_js("document.querySelector('#batch-tabs [data-tab=\"retention\"]').click();")
            time.sleep(0.25)
            v6_zh = cdp.eval_js("""(() => {
                const imgs = Array.from(document.querySelectorAll('#batch-panel-body img'));
                return {
                    text: document.getElementById('batch-panel-body').textContent,
                    imgsLoaded: imgs.map(i => ({ src: i.getAttribute('src'), ok: i.complete && i.naturalWidth > 100 })),
                    banner: (document.getElementById('v060-headline-banner') || {}).textContent || ''
                };
            })()""")
            exp_g1 = f"{v6_sum['q43']['dualGatesAt5000']['gate1_origMeanGainVsE']['mean']*100:+.2f}"
            exp_g2 = f"{v6_sum['q43']['dualGatesAt5000']['gate2_newPartnerDiffVsE']['mean']*100:+.2f}"
            exp_rb = f"{v6_sum['q43']['bilateralDisclosureAt5000']['candidate_receiverBack']['mean']*100:.1f}%"
            exp_sb = f"{v6_sum['q43']['bilateralDisclosureAt5000']['candidate_senderBack']['mean']*100:.1f}%"
            exp_q44_b = f"{v6_sum['q44']['byArm']['B']['meanReturnCurveSoft'][-1]['mean']*100:.1f}%"
            if save_screenshots:
                cdp.eval_js("document.getElementById('tab-retention').scrollIntoView({block:'start'});")
                time.sleep(0.15)
                cdp.screenshot(ROOT / "assets" / "screenshot_v060_retention.png")
                cdp.eval_js("window.scrollTo(0, 0);")
            # Switch to EN and confirm translated retention tab still shows exact numbers & caveat
            cdp.click_selector("#btn-lang")
            time.sleep(0.15)
            v6_en_txt = cdp.eval_js("document.getElementById('batch-panel-body').textContent")
            cdp.click_selector("#btn-lang")
            time.sleep(0.1)
            imgs_ok = len(v6_zh["imgsLoaded"]) == 3 and all(x["ok"] for x in v6_zh["imgsLoaded"])
            nums_ok = (
                exp_g1 in v6_zh["banner"] and exp_g2 in v6_zh["banner"]
                and "SINGLE_SIDE_PROTECTED_ONLY" in v6_zh["banner"]
                and exp_rb in v6_zh["banner"] and exp_sb in v6_zh["banner"]
                and exp_q44_b in v6_zh["text"]
                and "640 / 640" in v6_zh["text"]
                and "MANDATORY CAVEAT" in v6_en_txt and exp_g1 in v6_en_txt
            )
            record(
                "A5b v0.6.0 Retention & Return tab: 3 new SVGs loaded, Q40/Q42/Q43/Q44 exact match + bilingual caveat",
                imgs_ok and nums_ok,
                f"imgs={v6_zh['imgsLoaded']}, g1={exp_g1}, g2={exp_g2}, R={exp_rb}, S={exp_sb}, q44B={exp_q44_b}",
            )

        # A6: Desktop 1440x900 download/upload + p=0(ZH) & p=0.875(EN) blind quiz + page-reload history persistence!
        cdp.click_selector("#btn-load-canonical")
        if save_screenshots:
            cdp.click_selector('[data-pairing="AB"]')
            cdp.eval_js("window.scrollTo(0, 0);")
            time.sleep(0.15)
            cdp.screenshot(ROOT / "assets" / "screenshot_lab_swapped.png")
            cdp.click_selector('[data-pairing="AA"]')

        cdp.clear_downloads()
        pol_fp_expr = "(() => { const x = JSON.parse(window.__SIGNALLAB_UI__.getIsolationFingerprint()); return JSON.stringify({seedA:x.seedA,seedB:x.seedB,config:x.config,teamA:x.teamA,teamB:x.teamB}); })()"
        d_fp0 = cdp.eval_js(pol_fp_expr)
        cdp.click_selector("#btn-export-json")
        d_dl = cdp.wait_for_download()
        cdp.click_selector("#btn-apply-reset")
        cdp.upload_file("#input-import-file", d_dl)
        d_rt = (cdp.eval_js(pol_fp_expr) == d_fp0)

        dq0_ok, dq0_det = _run_blind_quiz_and_verify(cdp, noise_val=0.0, lang_target="zh", use_touch=False, check_help_modal=True)
        dq8_ok, dq8_det = _run_blind_quiz_and_verify(cdp, noise_val=0.875, lang_target="en", use_touch=False, check_help_modal=True)
        cdp.click_selector("#btn-lang")
        cdp.eval_js("(() => { const el = document.getElementById('ctrl-noise'); el.value='0'; el.dispatchEvent(new Event('input', {bubbles:true})); })()")

        # Reload persistence check for quiz history (save -> reload -> persists -> clear -> reload -> empty)
        cdp.eval_js("window.localStorage.setItem('signallab_guess_session_v1', JSON.stringify([{ts:'12:00',pairing:'AA',K:8,score:7,total:10}]));")
        cdp.call("Page.reload")
        cdp.wait_ui_ready()
        reloaded_len = cdp.eval_js("JSON.parse(window.localStorage.getItem('signallab_guess_session_v1') || '[]').length")
        cdp.eval_js("window.localStorage.setItem('signallab_guess_session_v1', '[]');")
        cdp.call("Page.reload")
        cdp.wait_ui_ready()
        cleared_reload_len = cdp.eval_js("JSON.parse(window.localStorage.getItem('signallab_guess_session_v1') || '[]').length")

        record(
            "A6 Desktop 1440x900 download/upload + p=0(ZH) & p=0.875(EN) blind quiz + reload history persistence",
            d_rt and dq0_ok and dq8_ok and reloaded_len == 1 and cleared_reload_len == 0,
            f"dlRT={d_rt}, reloadHist={reloaded_len}->{cleared_reload_len} | p0: {dq0_det} | p0.875: {dq8_det}",
        )

        # A7: Touch Mobile 390x844 full workflow (p=0 ZH & p=0.875 EN + download/upload)
        cdp.set_viewport(390, 844, mobile=True)
        cdp.click_selector("#btn-load-canonical", use_touch=True)
        cdp.eval_js("window.scrollTo(0, 0);")
        time.sleep(0.15)
        mob_geom = cdp.eval_js("""(() => {
            const g = id => document.getElementById(id).getBoundingClientRect();
            return { sw: document.documentElement.scrollWidth, iw: window.innerWidth, explainBottom: g('explain-box').bottom };
        })()""")
        if save_screenshots:
            cdp.screenshot(ROOT / "assets" / "screenshot_mobile_lab.png")

        cdp.clear_downloads()
        m_fp0 = cdp.eval_js(pol_fp_expr)
        cdp.click_selector("#btn-export-json", use_touch=True)
        m_dl = cdp.wait_for_download()
        mq0_ok, mq0_det = _run_blind_quiz_and_verify(cdp, noise_val=0.0, lang_target="zh", use_touch=True, check_help_modal=False)
        mq8_ok, mq8_det = _run_blind_quiz_and_verify(cdp, noise_val=0.875, lang_target="en", use_touch=True, check_help_modal=False)
        cdp.click_selector("#btn-lang", use_touch=True)
        cdp.upload_file("#input-import-file", m_dl)
        m_rt = (cdp.eval_js(pol_fp_expr) == m_fp0)
        record(
            "A7 Touch Mobile 390x844 workflow: first-screen fit, download/upload, p=0(ZH) & p=0.875(EN) blind quiz",
            mob_geom["sw"] <= mob_geom["iw"] and mob_geom["explainBottom"] <= 844 and mq0_ok and mq8_ok and m_rt,
            f"sw={mob_geom['sw']}/{mob_geom['iw']}, explainBot={mob_geom['explainBottom']:.0f}px, rt={m_rt}",
        )

        # A8: localStorage QuotaExceededError fallback + zero offline console/exception errors
        cdp.set_viewport(1440, 900, mobile=False)
        cdp.eval_js("""(() => {
            window.__origSetItem = Storage.prototype.setItem;
            Storage.prototype.setItem = function() { throw new DOMException('QuotaExceededError', 'QuotaExceededError'); };
            document.querySelector('#batch-tabs [data-tab="browser-batch"]').click();
            document.getElementById('btn-bb-clear').click();
            document.getElementById('btn-bb-start').click();
        })()""")
        bb_done = None
        for _ in range(180):
            bb_done = cdp.eval_js("window.__SIGNALLAB_UI__.getBrowserBatchStatus()")
            if not bb_done["running"] and bb_done["completedCount"] >= 6:
                break
            time.sleep(0.1)
        cdp.eval_js("if (window.__origSetItem) { Storage.prototype.setItem = window.__origSetItem; }")
        record(
            "A8 localStorage fallback completes 6 tasks + zero offline console/exception errors",
            bb_done is not None and bb_done["completedCount"] == 6 and bb_done["runsExecuted"] == 6 and bb_done["storageMode"] == "memory"
            and len(cdp.console_errors) == 0 and len(cdp.exceptions) == 0,
            f"bb={bb_done}, console={cdp.console_errors}, exc={cdp.exceptions}",
        )

    print("\n=== Part B: Temporary 127.0.0.1 HTTP Web Worker Verification ===")
    with LocalStaticServer(ROOT) as base_url:
        http_url = f"{base_url}/index.html"
        with CDPSession(browser, http_url, 1440, 900) as cdp:
            cdp.set_viewport(1440, 900, False)
            cdp.wait_ui_ready()
            w_mode = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().workerMode")
            cdp.click_selector("#btn-scratch")
            for _ in range(40):
                if cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().episodesA") > 0:
                    break
                time.sleep(0.08)
            cdp.click_selector("#btn-apply-reset")
            time.sleep(0.35)
            ep_reset = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().episodesA")

            cdp.click_selector("#btn-load-canonical")
            cdp.click_selector('[data-pairing="AB"]')
            cdp.click_selector("#btn-readapt")
            time.sleep(0.08)
            cdp.click_selector('[data-pairing="BA"]')
            time.sleep(0.35)
            st_swap = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary()")

            cdp.click_selector("#btn-readapt")
            time.sleep(0.08)
            cdp.eval_js("(() => { const el = document.getElementById('ctrl-noise'); el.value='0.5'; el.dispatchEvent(new Event('input', {bubbles:true})); })()")
            time.sleep(0.35)
            st_noise = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary()")

            record(
                "B1 HTTP Web Worker drops stale messages on Reset, mid-run direction swap & mid-run noise change",
                w_mode == "web-worker" and ep_reset == 0
                and st_swap["activePairing"] == "BA" and not st_swap["isReadapting"] and st_swap["readaptEpisodes"] == 0
                and not st_noise["isReadapting"] and st_noise["readaptEpisodes"] == 0
                and len(cdp.console_errors) == 0 and len(cdp.exceptions) == 0,
                f"mode={w_mode}, epReset={ep_reset}, swapEp={st_swap['readaptEpisodes']}, noiseEp={st_noise['readaptEpisodes']}",
            )

        with CDPSession(browser, "about:blank", 1440, 900) as cdp:
            cdp.set_viewport(1440, 900, False)
            cdp.fail_worker_requests = True
            cdp.call("Fetch.enable", {"patterns": [{"urlPattern": "*train-worker.js"}]})
            cdp.call("Page.navigate", {"url": http_url})
            cdp.wait_ui_ready()
            cdp.click_selector("#btn-scratch")
            for _ in range(60):
                if cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().episodesA") >= 200:
                    break
                time.sleep(0.1)
            cdp.click_selector("#btn-pause")
            rec_st = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary()")
            record(
                "B2 REAL CDP Fetch.failRequest on train-worker.js recovers onto main-thread fallback (>=200 ep)",
                cdp.worker_requests_failed >= 1 and rec_st["episodesA"] >= 200 and "fallback" in rec_st["workerMode"]
                and len(cdp.exceptions) == 0,
                f"intercepted={cdp.worker_requests_failed}, ep={rec_st['episodesA']}, mode={rec_st['workerMode']}",
            )

    print("\n=== Part C: 11 Isolated Fault-Injection Meta-Checks (Exact Same Normal Assertions MUST Fail!) ===")
    with CDPSession(browser, index_uri, 1440, 900) as cdp:
        cdp.set_viewport(1440, 900, False)
        cdp.wait_ui_ready()

        # Meta 1-5 (from v0.5.0)
        cdp.click_selector('[data-pairing="AB"]')
        cdp.eval_js("window.__SIGNALLAB_QA_FAULT_STOP_FIRST_STEP__ = true; document.getElementById('btn-readapt').click();")
        time.sleep(0.35)
        m1_ok, m1_det = assert_readapt_exact_milestones(cdp)
        cdp.eval_js("window.__SIGNALLAB_QA_FAULT_STOP_FIRST_STEP__ = false;")
        record("C1 Meta-Fault: 1st-step stop caught by normal milestone assertion", not m1_ok, m1_det)

        cdp.eval_js("window.__SIGNALLAB_QA_FAULT_THINNING_DRIFT__ = true;")
        m2_ok, m2_det = assert_r6_pinned_checkpoint_stable_across_thinning(cdp)
        cdp.eval_js("window.__SIGNALLAB_QA_FAULT_THINNING_DRIFT__ = false;")
        record("C2 Meta-Fault: thinning checkpoint drift caught by normal R6 assertion", not m2_ok, m2_det)

        cdp.eval_js("window.__SIGNALLAB_QA_FAULT_STALE_LIVE_EP__ = true;")
        m3_ok, m3_det = assert_r8_readapt_to_train_pause_sync(cdp)
        cdp.eval_js("window.__SIGNALLAB_QA_FAULT_STALE_LIVE_EP__ = false;")
        record("C3 Meta-Fault: stale single-episode after readapt->train caught by normal R8 assertion", not m3_ok, m3_det)

        cdp.click_selector("#btn-load-canonical")
        cdp.eval_js("window.__SIGNALLAB_QA_FAULT_WRONG_SCORE__ = true;")
        m4_ok, m4_det = _run_blind_quiz_and_verify(cdp, noise_val=0.0, lang_target="zh", use_touch=False, check_help_modal=False)
        cdp.eval_js("window.__SIGNALLAB_QA_FAULT_WRONG_SCORE__ = false;")
        record("C4 Meta-Fault: wrong quiz score caught by normal independent score assertion", not m4_ok, m4_det)

        cdp.eval_js("window.__origFF5k = window.SIGNALLAB_EXPERIMENTS.forgettingFactorial.primaryInteraction5000.mean; window.SIGNALLAB_EXPERIMENTS.forgettingFactorial.primaryInteraction5000.mean = 0.1234;")
        m5_ok, m5_det = assert_q27_tab_matches_summary(cdp, summary_doc)
        cdp.eval_js("window.SIGNALLAB_EXPERIMENTS.forgettingFactorial.primaryInteraction5000.mean = window.__origFF5k;")
        record("C5 Meta-Fault: altered Q27 number caught by normal numeric assertion", not m5_ok, m5_det)

        # Meta 6-10 (NEW for v0.6.0 Q39!)
        cdp.eval_js("window.__SIGNALLAB_QA_FAULT_READAPT_PINNED_JUMP__ = true;")
        m6_ok, m6_det = assert_r6_readapt_pinned_single_episode_stable(cdp)
        cdp.eval_js("window.__SIGNALLAB_QA_FAULT_READAPT_PINNED_JUMP__ = false;")
        record("C6 Meta-Fault (Q39 R6): pinned single-episode jump during AB readapt caught by normal R6-readapt assertion", not m6_ok, m6_det)

        cdp.eval_js("window.__SIGNALLAB_QA_FAULT_EVAL_MODE_SPLIT__ = true;")
        m7_ok, m7_det = assert_r8_live_vs_last_cp_identical_eval(cdp)
        cdp.eval_js("window.__SIGNALLAB_QA_FAULT_EVAL_MODE_SPLIT__ = false;")
        record("C7 Meta-Fault (Q39 R8): live vs last-cp eval stream split caught by normal R8 assertion", not m7_ok, m7_det)

        cdp.eval_js("window.__SIGNALLAB_QA_FAULT_FIXED_5K_TABLE__ = true;")
        m8_ok, m8_det = assert_n5_mechanisms_traceable_ui(cdp, summary_doc)
        cdp.eval_js("window.__SIGNALLAB_QA_FAULT_FIXED_5K_TABLE__ = false;")
        record("C8 Meta-Fault (Q39 N5): hardcoded 5k-only 20-pair details caught by normal N5 assertion", not m8_ok, m8_det)

        cdp.eval_js("window.__SIGNALLAB_QA_FAULT_OMIT_F__ = true;")
        m9_ok, m9_det = assert_n5_mechanisms_traceable_ui(cdp, summary_doc)
        cdp.eval_js("window.__SIGNALLAB_QA_FAULT_OMIT_F__ = false;")
        record("C9 Meta-Fault (Q39 N5): omitted Arm F column caught by normal N5 assertion", not m9_ok, m9_det)

        cdp.eval_js("window.__SIGNALLAB_QA_FAULT_15K_FALLBACK__ = true;")
        m10_ok, m10_det = assert_n5_mechanisms_traceable_ui(cdp, summary_doc)
        cdp.eval_js("window.__SIGNALLAB_QA_FAULT_15K_FALLBACK__ = false;")
        record("C10 Meta-Fault (Q39 N5): silent fallback to 1000 probe at ep 15000 caught by normal N5 assertion", not m10_ok, m10_det)

        cdp.eval_js("window.__SIGNALLAB_QA_FAULT_ACCEPT_BAD_IMPORT__ = true;")
        m11_ok, m11_det = assert_r7_import_guards(cdp)
        cdp.eval_js("window.__SIGNALLAB_QA_FAULT_ACCEPT_BAD_IMPORT__ = false;")
        record("C11 Meta-Fault (Q39 R7): wrongly accepting conflicting last-cp import caught by normal R7 assertion", not m11_ok, m11_det)

    failed = [c for c in checks if not c[1]]
    if failed:
        print(f"\n[QA v0.6.0 FAIL] {len(checks) - len(failed)}/{len(checks)} passed, {len(failed)} failed!")
        return 1
    print(f"\n[QA v0.6.0 PASS] All {len(checks)}/{len(checks)} checks passed (incl. 11/11 fault-injection meta-checks)!")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_qa(save_screenshots=("--no-screenshots" not in sys.argv)))
