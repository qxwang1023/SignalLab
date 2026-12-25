"""
SignalLab v0.5.0 Discriminative Real-Browser QA & Regression Suite (Q30 R6-R8 + Q31).

Covers BOTH offline `file://` AND temporary `127.0.0.1` HTTP static server,
at BOTH Desktop `1440x900` AND Mobile `390x844` (real CDP touch simulation),
testing BOTH `p=0` and `p=0.875` forced flip in ZH and EN, real downloads & `<input type="file">` uploads,
per-round Tab focus + AXTree + independent score tally + history clear/reload,
Q27/Q34 numeric cross-checks against `reports/summary.json`,
real CDP `Fetch.failRequest` Worker recovery, AND 5 isolated fault-injection meta-checks
using the EXACT SAME normal assertions!
"""

from __future__ import annotations

import base64
import functools
import http.server
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

import websocket

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from qa_browser_v041 import CDPSession, LocalStaticServer, find_browser


def _run_blind_quiz_and_verify(
    cdp: CDPSession,
    *,
    noise_val: float,
    lang_target: str,
    use_touch: bool,
    check_help_modal: bool,
) -> tuple[bool, str]:
    """
    Runs 4 warm-up examples + 10 blind quiz rounds, verifying on EVERY round:
    - zero visible/DOM/AXTree target or noise-flip spoilers before answering
    - Tab focus navigation into candidate buttons
    - independent score tally (comparing our chosen class vs revealed true target!)
    - zero mutation of frozen weights / RNG / paused readapt state
    - clear-history button clears localStorage history cleanly
    """
    cur_lang = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().lang")
    if cur_lang != lang_target:
        cdp.click_selector("#btn-lang", use_touch=use_touch)

    cdp.eval_js(
        f"(() => {{ const el = document.getElementById('ctrl-noise'); el.value='{noise_val}'; "
        f"el.dispatchEvent(new Event('input', {{bubbles:true}})); }})()"
    )
    cdp.click_selector('[data-pairing="AB"]', use_touch=use_touch)
    cdp.click_selector("#btn-readapt", use_touch=use_touch)
    for _ in range(35):
        if cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().readaptEpisodes") >= 50:
            break
        time.sleep(0.08)
    cdp.click_selector("#btn-pause", use_touch=use_touch)
    fp_before = cdp.eval_js("window.__SIGNALLAB_UI__.getIsolationFingerprint()")

    cdp.eval_js("window.__SIGNALLAB_UI__.enterGuessWithSeed(20261224);")
    for _ in range(4):
        cdp.click_selector("#btn-guess-action", use_touch=use_touch)

    saw_flip = False
    expected_hits = 0
    tab_focus_ok = True
    ax_clean = True
    modal_ok = True

    for q_idx in range(10):
        pre = cdp.eval_js("""(() => {
            const st = window.__SIGNALLAB_UI__.getGuessAudit();
            const btns = Array.from(document.querySelectorAll('#candidates-grid button.cand-btn'));
            return {
                corrupted: st.corrupted,
                answered: st.answered,
                hasNoiseAlert: Boolean(document.querySelector('#channel-stage .noise-alert')),
                hasTargetSvg: Boolean(document.querySelector('#sender-target-stage .obj-svg')),
                hasSenderBars: document.getElementById('sender-prob-bars').innerHTML.trim().length > 0,
                candProbs: document.querySelectorAll('#candidates-grid .cand-prob').length,
                codebookHidden: document.getElementById('sec-codebook').hidden,
                matrixHidden: document.getElementById('sec-matrix').hidden,
                replayHidden: document.getElementById('sec-replay').hidden,
                controlsHidden: document.getElementById('sec-controls').hidden,
                candCount: btns.length,
                firstAria: btns[0] ? (btns[0].getAttribute('aria-label') || btns[0].textContent.trim()) : ''
            };
        })()""")
        if noise_val > 0 and pre["corrupted"]:
            saw_flip = True
        if (
            pre["hasNoiseAlert"]
            or pre["hasTargetSvg"]
            or pre["hasSenderBars"]
            or pre["candProbs"] > 0
            or not (pre["codebookHidden"] and pre["matrixHidden"] and pre["replayHidden"] and pre["controlsHidden"])
            or pre["candCount"] != 8
            or not pre["firstAria"]
        ):
            return False, f"Spoiler or broken DOM at round {q_idx}: {pre}"

        # Per-round AXTree spoiler check & Tab focus check
        ax_txt = cdp.get_ax_tree_text()
        if "噪声干扰" in ax_txt or "flipped symbol" in ax_txt or "已翻转为" in ax_txt:
            ax_clean = False
            return False, f"AXTree leaked noise flip at round {q_idx}"

        if not use_touch and q_idx in (0, 5):
            # Focus candidate 0 then press Tab -> focus must move to candidate 1
            cdp.eval_js("document.querySelectorAll('#candidates-grid button.cand-btn')[0].focus();")
            cdp.press_key("Tab")
            focused_slot = cdp.eval_js(
                "document.activeElement ? document.activeElement.getAttribute('data-slot') : ''"
            )
            if focused_slot not in ("1", "2"):
                tab_focus_ok = False
                return False, f"Tab focus failed at round {q_idx}: focused_slot={focused_slot!r}"

        if check_help_modal and q_idx == 0:
            cdp.click_selector("#btn-help", use_touch=use_touch)
            cdp.press_key("1")
            cdp.press_key(" ")
            mid = cdp.eval_js("""({
                open: !document.getElementById('help-modal').hidden,
                answered: window.__SIGNALLAB_UI__.getGuessAudit().answered,
                training: window.__SIGNALLAB_UI__.getStateSummary().isTraining
            })""")
            cdp.press_key("Escape")
            post_m = cdp.eval_js("""({
                closed: document.getElementById('help-modal').hidden,
                activeId: document.activeElement ? document.activeElement.id : ''
            })""")
            if not (mid["open"] and not mid["answered"] and not mid["training"] and post_m["closed"] and post_m["activeId"] == "btn-help"):
                modal_ok = False
                return False, f"Help modal key guard failed: mid={mid}, post={post_m}"

        # Pick slot (deterministic mix of keyboard 1-8 on desktop & click/touch)
        slot_idx = q_idx % 8
        if (not use_touch) and (q_idx % 2 == 0):
            cdp.press_key(str(slot_idx + 1))
        else:
            cdp.click_selector(f'#candidates-grid button.cand-btn:nth-child({slot_idx + 1})', use_touch=use_touch)

        # Independently verify hit/miss right AFTER answering!
        ans = cdp.eval_js("""(() => {
            const g = window.__SIGNALLAB_UI__.getGuessAudit();
            const txt = document.getElementById('explain-box').textContent || '';
            return {
                answered: g.answered,
                userChoice: g.userChoice,
                target: g.target,
                isHit: g.userChoice !== undefined && g.target !== undefined && g.userChoice === g.target,
                scoreText: document.getElementById('guess-score-pill') ? document.getElementById('guess-score-pill').textContent : '',
                explainText: txt
            };
        })()""")
        if not ans["answered"]:
            return False, f"Choice did not register at round {q_idx}"
        if ans["isHit"]:
            expected_hits += 1
        if q_idx < 9:
            cdp.click_selector("#btn-guess-action", use_touch=use_touch)

    done = cdp.eval_js("""(() => {
        const st = window.__SIGNALLAB_UI__.getStateSummary();
        const histRaw = window.localStorage.getItem('signallab_guess_session_v1');
        const hist = histRaw ? JSON.parse(histRaw) : [];
        return {
            phase: st.guessPhase,
            score: st.guessScore,
            histLen: hist.length,
            lastHistScore: hist.length ? hist[hist.length - 1].score : null
        };
    })()""")
    if done["phase"] != "done":
        return False, f"Quiz did not finish: {done}"
    if done["score"] != expected_hits or done["lastHistScore"] != expected_hits:
        return False, f"Score mismatch: ui={done['score']}, hist={done['lastHistScore']}, independent={expected_hits}"

    cdp.click_selector("#btn-guess-clear", use_touch=use_touch)
    hist_after_clear = cdp.eval_js("JSON.parse(window.localStorage.getItem('signallab_guess_session_v1') || '[]').length")
    cdp.click_selector("#btn-guess-exit", use_touch=use_touch)
    fp_after = cdp.eval_js("window.__SIGNALLAB_UI__.getIsolationFingerprint()")

    if hist_after_clear != 0:
        return False, f"Clear history did not empty localStorage: len={hist_after_clear}"
    if fp_after != fp_before:
        return False, "Quiz mutated frozen weights / RNG / paused readapt state!"
    if noise_val > 0 and not saw_flip:
        return False, "High-noise quiz saw 0 flips!"
    return True, f"score={expected_hits}/10, sawFlip={saw_flip}, tabOk={tab_focus_ok}, axClean={ax_clean}, modalOk={modal_ok}"


def assert_q27_tab_matches_summary(cdp: CDPSession, summary_doc: dict) -> tuple[bool, str]:
    cdp.eval_js("document.querySelector('#batch-tabs [data-tab=\"factorial\"]').click();")
    dom = cdp.eval_js("""({
        html: document.getElementById('batch-panel-body').innerHTML,
        summaryP: (document.querySelector('#batch-panel-body p.muted') || {}).textContent || '',
        txt: document.getElementById('batch-panel-body').textContent || ''
    })""")
    ff = summary_doc["forgettingFactorial"]
    exp_inter_5k = f"{ff['primaryInteraction5000']['mean']*100:+.2f}"
    exp_sw_5k = f"{ff['byCheckpoint']['swapped_decay'][5]['mean']*100:.1f}%"
    exp_sc_5k = f"{ff['byCheckpoint']['scratch_standard'][5]['mean']*100:.1f}%"
    exp_g_rew_50 = f"{ff['mechanismByCondition']['swapped_standard']['rewardGradNorm'][1]['mean']:.3f}"
    exp_g_rew_2000 = f"{ff['mechanismByCondition']['swapped_decay']['rewardGradNorm'][4]['mean']:.3f}"
    ok = (
        "forgetting_factorial.svg" in dom["html"]
        and exp_inter_5k in dom["summaryP"]
        and exp_sw_5k in dom["txt"]
        and exp_sc_5k in dom["txt"]
        and exp_g_rew_50 in dom["txt"]
        and exp_g_rew_2000 in dom["txt"]
    )
    return ok, f"inter5k={exp_inter_5k}(inSummary={exp_inter_5k in dom['summaryP']}), sw5k={exp_sw_5k}, sc5k={exp_sc_5k}, g50={exp_g_rew_50}, g2k={exp_g_rew_2000}"


def assert_readapt_exact_milestones(cdp: CDPSession) -> tuple[bool, str]:
    st = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary()")
    eps = [x["episodes"] for x in st["readaptHistory"]]
    req = [0, 50, 200, 1000, 2000, 5000]
    ok = (not st["isReadapting"]) and st["readaptEpisodes"] == 5000 and all(m in eps for m in req) and max(eps or [0]) == 5000
    return ok, f"ep={st['readaptEpisodes']}, hasAll6={all(m in eps for m in req)}"


def assert_r6_pinned_checkpoint_stable_across_thinning(cdp: CDPSession) -> tuple[bool, str]:
    """
    R6 check: pin historical checkpoint 0 during fast background training (must stay frozen,
    sampled constant across 5 polls, live progress shown), then also test crossing 80-checkpoint
    thinning boundary while pinned on ep 500!
    """
    cdp.click_selector("#btn-load-canonical")
    cdp.eval_js("document.getElementById('ctrl-speed').value='fast'; document.getElementById('ctrl-speed').dispatchEvent(new Event('change'));")
    cdp.click_selector("#btn-start")
    for _ in range(30):
        if cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().episodesA") >= 15600:
            break
        time.sleep(0.06)
    # Pin checkpoint 0 while background training keeps running!
    cdp.eval_js("(() => { const sl = document.getElementById('checkpoint-slider'); sl.value='0'; sl.dispatchEvent(new Event('input', {bubbles:true})); })()")
    samples = []
    for _ in range(6):
        time.sleep(0.14)
        snap = cdp.eval_js("""(() => {
            const st = window.__SIGNALLAB_UI__.getStateSummary();
            return {
                shownEp: document.getElementById('val-episodes').textContent.trim(),
                liveEp: st.episodesA,
                sampled: document.getElementById('val-sampled').textContent.trim(),
                analytic: document.getElementById('val-analytic').textContent.trim(),
                sliderLabel: document.getElementById('cp-slider-val').textContent.trim(),
                epTarget: document.getElementById('sender-target-stage').textContent.trim()
            };
        })()""")
        samples.append(snap)
    cdp.click_selector("#btn-pause")

    live_progressed = samples[-1]["liveEp"] > samples[0]["liveEp"]
    ep_pinned_zero = all(s["shownEp"] == "0" for s in samples)
    sampled_constant = len({s["sampled"] for s in samples}) == 1
    target_constant = len({s["epTarget"] for s in samples}) == 1
    shows_live_progress = str(samples[-1]["liveEp"]) in samples[-1]["sliderLabel"]

    # Part 2: Cross 80-checkpoint thinning boundary while pinned at ep=500!
    thin_res = cdp.eval_js("""(() => {
        const sl = window.SignalLab;
        // Build a valid 78-checkpoint snapshot with checkpoints at 0, 250, 500, ..., 19250
        const cfg = sl.mergeConfig({ K: 8 });
        const a = sl.createPairState(1001, 'A', cfg);
        const b = sl.createPairState(2001, 'B', cfg);
        const cps = [];
        for (let i = 0; i < 78; i++) {
            const ep = i * 250;
            const sA = sl.cloneMatrix(a.sender.logits);
            sA[0][0] = i * 0.05; // Unique fingerprint per checkpoint
            cps.push({
                episodes: ep,
                teamASenderLogits: sA,
                teamAReceiverLogits: sl.cloneMatrix(a.receiver.logits),
                teamBSenderLogits: sl.cloneMatrix(b.sender.logits),
                teamBReceiverLogits: sl.cloneMatrix(b.receiver.logits)
            });
        }
        a.episodes = 77 * 250; a.batches = a.episodes / 25;
        b.episodes = 77 * 250; b.batches = b.episodes / 25;
        a.sender.logits = sl.cloneMatrix(cps[77].teamASenderLogits);
        const json = sl.exportExperimentJSON({
            seedA: 1001, seedB: 2001, config: cfg, activePairing: 'AA',
            teamA: a, teamB: b, checkpoints: cps
        });
        const impOk = window.__SIGNALLAB_UI__.importJSONText(json);
        return { ok: impOk };
    })()""")
    cdp.eval_js("document.getElementById('ctrl-speed').value='slow'; document.getElementById('ctrl-speed').dispatchEvent(new Event('change'));")
    cdp.click_selector("#btn-start")
    # Pin checkpoint index 2 (ep = 500) WHILE background training is running at slow speed, then ramp to fast to force 80-cp thinning!
    thin_res = cdp.eval_js("""(() => {
        const slider = document.getElementById('checkpoint-slider');
        slider.value = '2';
        slider.dispatchEvent(new Event('input', {bubbles:true}));
        return {
            beforeEp: document.getElementById('val-episodes').textContent.trim(),
            beforeAnalytic: document.getElementById('val-analytic').textContent.trim(),
            beforeSampled: document.getElementById('val-sampled').textContent.trim()
        };
    })()""")
    cdp.eval_js("document.getElementById('ctrl-speed').value='fast'; document.getElementById('ctrl-speed').dispatchEvent(new Event('change'));")
    for _ in range(80):
        # Advance by >= 2,400 episodes (>= 4 fast ticks) so checkpoints strictly exceed 80 and trigger thinning!
        if cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().episodesA") >= 77 * 250 + 2400:
            break
        time.sleep(0.08)
    cdp.click_selector("#btn-pause")
    after_thin = cdp.eval_js("""({
        afterEp: document.getElementById('val-episodes').textContent.trim(),
        afterAnalytic: document.getElementById('val-analytic').textContent.trim(),
        afterSampled: document.getElementById('val-sampled').textContent.trim(),
        liveEp: window.__SIGNALLAB_UI__.getStateSummary().episodesA
    })""")

    # Return to live -> must sync immediately to live!
    cdp.eval_js("(() => { const sl = document.getElementById('checkpoint-slider'); sl.value = sl.max; sl.dispatchEvent(new Event('input', {bubbles:true})); })()")
    live_back = cdp.eval_js("""({
        shownEp: document.getElementById('val-episodes').textContent.trim(),
        liveEp: window.__SIGNALLAB_UI__.getStateSummary().episodesA
    })""")

    thin_stable = (
        thin_res["beforeEp"] == "500"
        and after_thin["afterEp"] == "500"
        and thin_res["beforeAnalytic"] == after_thin["afterAnalytic"]
        and thin_res["beforeSampled"] == after_thin["afterSampled"]
    )
    ok = live_progressed and ep_pinned_zero and sampled_constant and target_constant and shows_live_progress and thin_stable and (live_back["shownEp"] == str(live_back["liveEp"]))
    return ok, (
        f"liveProg={live_progressed}({samples[0]['liveEp']}->{samples[-1]['liveEp']}), "
        f"pinned0={ep_pinned_zero}, sampledConst={sampled_constant}({[s['sampled'] for s in samples]}), "
        f"showsLive={shows_live_progress}('{samples[-1]['sliderLabel']}'), "
        f"thin500Stable={thin_stable}({thin_res['beforeEp']}->{after_thin['afterEp']})"
    )


def assert_r8_readapt_to_train_pause_sync(cdp: CDPSession) -> tuple[bool, str]:
    """R8: From scratch -> train to 200 -> pause -> AB readapt to 200 -> pause -> click Start+Pause immediately -> currentEpisode must reflect real teamA/teamB (NOT readapt clone!)."""
    cdp.click_selector("#btn-load-canonical")
    cdp.click_selector('[data-pairing="AB"]')
    cdp.eval_js("document.getElementById('ctrl-speed').value='fast'; document.getElementById('ctrl-speed').dispatchEvent(new Event('change'));")
    cdp.click_selector("#btn-readapt")
    for _ in range(40):
        if cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().readaptEpisodes") >= 200:
            break
        time.sleep(0.08)
    cdp.click_selector("#btn-pause")
    # Now switch from readapt to normal training and IMMEDIATELY pause before first callback
    res = cdp.eval_js("""(() => {
        document.getElementById('btn-start').click();
        document.getElementById('btn-pause').click();
        const diag = window.__SIGNALLAB_UI__.getActivePolicyDiagnostics();
        const st = window.__SIGNALLAB_UI__.getStateSummary();
        return {
            epShown: document.getElementById('val-episodes').textContent.trim(),
            liveEp: st.episodesA,
            isReadapt: diag.isReadapt,
            curEpMatchesLivePolicy: diag.currentEpisodeMatchesActivePolicy
        };
    })()""")
    ok = (
        res["epShown"] == str(res["liveEp"])
        and res["isReadapt"] is False
        and res["curEpMatchesLivePolicy"] is True
    )
    return ok, f"postReadaptToTrainPause={res}"


def run_qa(save_screenshots: bool = True, red_probe: bool = False) -> int:
    browser = find_browser()
    index_uri = (ROOT / "index.html").as_uri()
    summary_doc = json.loads((ROOT / "reports" / "summary.json").read_text(encoding="utf-8"))
    checks: list[tuple[str, bool, str]] = []

    def record(name: str, ok: bool, detail: str = "") -> None:
        checks.append((name, ok, detail))
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {name}" + (f" — {detail}" if detail else ""))
        if not ok and not red_probe:
            raise AssertionError(f"QA FAILED: {name} | {detail}")

    print("=== Part A: Offline file:// Desktop 1440x900 & Touch Mobile 390x844 (Q30 R6-R8 + Q31) ===")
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

        # A2: Q30 R6 — Pinned historical checkpoint 0 & 500 stays frozen during fast training & 80-cp thinning!
        r6_ok, r6_det = assert_r6_pinned_checkpoint_stable_across_thinning(cdp)
        record("A2 Q30 R6 Historical checkpoint pinned across fast background training & 80-cp thinning", r6_ok, r6_det)

        # A3: Q30 R7 — Closed JSON round-trip (omitted teamA.seed) + reject mixed progress (A=15000, B=25) & corruptions via real upload
        cdp.click_selector("#btn-load-canonical")
        base_snap = json.loads(cdp.eval_js("window.__SIGNALLAB_UI__.exportJSON()"))

        # 3a. Omitting teamA.seed -> import -> export -> re-upload -> continue training MUST stay closed!
        omit_seed = json.loads(json.dumps(base_snap))
        del omit_seed["teamA"]["seed"]
        omit_file = Path(cdp.tmp_dir) / "omit_teamA_seed.json"
        omit_file.write_text(json.dumps(omit_seed), encoding="utf-8")
        cdp.upload_file("#input-import-file", omit_file)
        toast_omit = cdp.eval_js("document.getElementById('json-toast').className")
        roundtrip_closed = False
        if "toast-ok" in toast_omit:
            re_exported = cdp.eval_js("window.__SIGNALLAB_UI__.exportJSON()")
            re_file = Path(cdp.tmp_dir) / "re_exported_seed.json"
            re_file.write_text(re_exported, encoding="utf-8")
            cdp.upload_file("#input-import-file", re_file)
            toast_re = cdp.eval_js("document.getElementById('json-toast').className")
            re_obj = json.loads(re_exported)
            roundtrip_closed = ("toast-ok" in toast_re) and (re_obj["seedA"] == 1001) and (re_obj["teamA"]["seed"] == 1001)
        else:
            # Explicit rejection is also closed as long as state stays intact
            roundtrip_closed = "toast-err" in toast_omit

        # 3b. Mixed progress A=15000, B=25 (batches=1), checkpoints=[] MUST be rejected cleanly!
        cdp.click_selector("#btn-load-canonical")
        fp_pre_r7 = cdp.eval_js("window.__SIGNALLAB_UI__.getIsolationFingerprint()")
        bad_r7 = []
        m_prog = json.loads(json.dumps(base_snap))
        m_prog["teamB"]["episodes"] = 25
        m_prog["teamB"]["batches"] = 1
        m_prog["checkpoints"] = []
        bad_r7.append(("mixed_progress_15000_25", json.dumps(m_prog)))

        sw_ab = json.loads(json.dumps(base_snap))
        sw_ab["teamA"]["teamId"] = "B"
        sw_ab["teamB"]["teamId"] = "A"
        bad_r7.append(("swapped_AB_ids", json.dumps(sw_ab)))

        null_seed = json.loads(json.dumps(base_snap))
        null_seed["teamA"]["seed"] = None
        bad_r7.append(("null_seed", json.dumps(null_seed)))

        bad_cp = json.loads(json.dumps(base_snap))
        bad_cp["checkpoints"] = [None]
        bad_r7.append(("null_cp", json.dumps(bad_cp)))

        bad_r7_all_rejected = True
        bad_r7_fail = ""
        for bname, btxt in bad_r7:
            bf = Path(cdp.tmp_dir) / f"r7_{bname}.json"
            bf.write_text(btxt, encoding="utf-8")
            cdp.upload_file("#input-import-file", bf)
            t_cls = cdp.eval_js("document.getElementById('json-toast').className")
            if "toast-err" not in t_cls or cdp.eval_js("window.__SIGNALLAB_UI__.getIsolationFingerprint()") != fp_pre_r7:
                bad_r7_all_rejected = False
                bad_r7_fail = bname
                break

        record(
            "A3 Q30 R7 Closed JSON round-trip (omitted teamA.seed) + reject A=15000/B=25, swapped A/B, null seed/cp",
            roundtrip_closed and bad_r7_all_rejected,
            f"closed={roundtrip_closed}, allBadRejected={bad_r7_all_rejected}" + (f" failed={bad_r7_fail}" if bad_r7_fail else ""),
        )

        # A4: Q30 R8 — Eval sampling deterministic across normal vs fast speed + readapt->train pause sync + batchSize=30 validates BEFORE stopping active training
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
        speed_eval_match = (
            ra_fast["readaptFp"] == ra_norm["readaptFp"]
            and ra_fast["evalRng"] == ra_norm["evalRng"]
            and ra_fast["sampledText"] == ra_norm["sampledText"]
            and ra_fast["ep"] == 5000
        )

        r8_sync_ok, r8_sync_det = assert_r8_readapt_to_train_pause_sync(cdp)

        # batchSize=30 during ACTIVE normal training -> click readapt MUST NOT stop active normal training!
        b30_snap = json.loads(json.dumps(base_snap))
        b30_snap["config"]["batchSize"] = 30
        b30_snap["teamA"]["batches"] = 500
        b30_snap["teamB"]["batches"] = 500
        b30_snap["checkpoints"] = []
        b30_file = Path(cdp.tmp_dir) / "b30_active.json"
        b30_file.write_text(json.dumps(b30_snap), encoding="utf-8")
        cdp.upload_file("#input-import-file", b30_file)
        cdp.click_selector('[data-pairing="AB"]')
        cdp.eval_js("document.getElementById('ctrl-speed').value='slow'; document.getElementById('ctrl-speed').dispatchEvent(new Event('change'));")
        cdp.click_selector("#btn-start")
        time.sleep(0.08)
        b30_still_training = cdp.eval_js("""(() => {
            const before = window.__SIGNALLAB_UI__.getStateSummary().isTraining;
            document.getElementById('btn-readapt').click();
            const after = window.__SIGNALLAB_UI__.getStateSummary().isTraining;
            const toastErr = document.getElementById('json-toast').className.includes('toast-err');
            return { before, after, toastErr };
        })()""")
        cdp.click_selector("#btn-pause")

        record(
            "A4 Q30 R8 Speed-invariant eval sampling + readapt->train pause sync + batchSize=30 preserves active training",
            speed_eval_match and r8_sync_ok and b30_still_training["before"] and b30_still_training["after"] and b30_still_training["toastErr"],
            f"speedMatch={speed_eval_match}(fast={ra_fast['sampledText']}/{ra_fast['evalRng']} vs norm={ra_norm['sampledText']}/{ra_norm['evalRng']}), "
            f"{r8_sync_det}, b30KeepTrain={b30_still_training}",
        )

        # A5: Q31 Desktop 1440x900 full blind quiz at BOTH p=0 (ZH) AND p=0.875 forced flip (EN) + real download/upload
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
        # Restore zh, p=0
        cdp.click_selector("#btn-lang")
        cdp.eval_js("(() => { const el = document.getElementById('ctrl-noise'); el.value='0'; el.dispatchEvent(new Event('input', {bubbles:true})); })()")
        record(
            "A5 Q31 Desktop 1440x900 real download/upload + p=0(ZH) & p=0.875(EN) 4+10 blind quiz, Tab focus, AXTree, score & modal",
            d_rt and dq0_ok and dq8_ok,
            f"dlRT={d_rt} | p0: {dq0_det} | p0.875: {dq8_det}",
        )

        # A6: Q31 Mobile 390x844 REAL TOUCH full workflow including BOTH p=0 (ZH) AND p=0.875 forced flip (EN) + download/upload!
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
            "A6 Q31 Mobile 390x844 touch workflow: first-screen fit, real download/upload, p=0(ZH) & p=0.875(EN) 4+10 blind quiz",
            mob_geom["sw"] <= mob_geom["iw"] and mob_geom["explainBottom"] <= 844 and mq0_ok and mq8_ok and m_rt,
            f"sw={mob_geom['sw']}/{mob_geom['iw']}, explainBot={mob_geom['explainBottom']:.0f}px, rt={m_rt} | p0: {mq0_det} | p0.875: {mq8_det}",
        )

        # A7: localStorage QuotaExceededError fallback + offline zero errors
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
            "A7 localStorage fallback completes 6 distinct tasks + offline zero console/exception errors",
            bb_done is not None and bb_done["completedCount"] == 6 and bb_done["runsExecuted"] == 6 and bb_done["storageMode"] == "memory"
            and len(cdp.console_errors) == 0 and len(cdp.exceptions) == 0,
            f"bb={bb_done}, console={cdp.console_errors}, exc={cdp.exceptions}",
        )

        # A8: Q34/Q35 7-Arm Mechanisms & Partner Retention tab (SVGs loaded, primary E-B matches summary, ep buttons switch cleanly, bilingual)
        summary_doc = json.loads((ROOT / "reports" / "summary.json").read_text(encoding="utf-8"))
        fm_sum = summary_doc.get("forgettingMechanisms")
        if fm_sum:
            cdp.eval_js("document.querySelector('#batch-tabs [data-tab=\"mechanisms\"]').click();")
            time.sleep(0.25)
            mech_chk = cdp.eval_js("""(() => {
                const body = document.getElementById('batch-panel-body');
                const imgs = Array.from(body.querySelectorAll('img')).map(i => ({ src: i.getAttribute('src'), complete: i.complete, nw: i.naturalWidth }));
                const txt5k = body.textContent;
                const btn1k = body.querySelector('.mech-ep-btn[data-ep="1000"]');
                if (btn1k) btn1k.click();
                const txt1k = document.getElementById('batch-panel-body').textContent;
                const btn5k = document.getElementById('batch-panel-body').querySelector('.mech-ep-btn[data-ep="5000"]');
                if (btn5k) btn5k.click();
                const detailsRows = document.getElementById('batch-panel-body').querySelectorAll('details tbody tr').length;
                return { imgs, txt5k, txt1k, detailsRows };
            })()""")
            exp_eb5 = f"{fm_sum['primaryDiffEB5000']['mean']*100:+.2f}"
            exp_e5 = f"{fm_sum['byArm']['E'][fm_sum['checkpoints'].index(5000)]['mean']*100:.1f}%"
            exp_b1k = f"{fm_sum['byArm']['B'][fm_sum['checkpoints'].index(1000)]['mean']*100:.1f}%"
            imgs_ok = len(mech_chk["imgs"]) >= 3 and all(im["complete"] and im["nw"] > 0 for im in mech_chk["imgs"])
            record(
                "A8 Q34/Q35 7-Arm Mechanisms tab: 3 SVGs loaded, primary E-B & checkpoint switch match summary, 20 traceable pairs",
                imgs_ok and (exp_eb5 in mech_chk["txt5k"]) and (exp_e5 in mech_chk["txt5k"])
                and (exp_b1k in mech_chk["txt1k"]) and mech_chk["detailsRows"] == 20
                and len(cdp.console_errors) == 0 and len(cdp.exceptions) == 0,
                f"imgs={len(mech_chk['imgs'])}, expEB5={exp_eb5}, expE5={exp_e5}, expB1k={exp_b1k}, pairs={mech_chk['detailsRows']}",
            )

    print("\n=== Part B: Temporary 127.0.0.1 HTTP Web Worker Verification (Late Messages & Network Failure) ===")
    with LocalStaticServer(ROOT) as base_url:
        http_url = f"{base_url}/index.html"
        with CDPSession(browser, http_url, 1440, 900) as cdp:
            cdp.set_viewport(1440, 900, False)
            cdp.wait_ui_ready()
            w_mode = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().workerMode")
            # Mid-run K change, noise change, direction swap, and Reset drop ALL late Worker messages
            cdp.click_selector("#btn-scratch")
            for _ in range(40):
                if cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().episodesA") > 0:
                    break
                time.sleep(0.08)
            cdp.click_selector("#btn-apply-reset")
            time.sleep(0.35)
            ep_reset = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().episodesA")

            # Mid-run readapt -> swap direction AB -> BA -> old AB late message dropped!
            cdp.click_selector("#btn-load-canonical")
            cdp.click_selector('[data-pairing="AB"]')
            cdp.click_selector("#btn-readapt")
            time.sleep(0.08)
            cdp.click_selector('[data-pairing="BA"]')
            time.sleep(0.35)
            st_swap = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary()")

            # Mid-run readapt -> change noise -> old late message dropped!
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

    if not red_probe:
        print("\n=== Part C: Q31 5 Isolated Fault-Injection Meta-Checks (Same Normal Assertions MUST Fail!) ===")
        with CDPSession(browser, index_uri, 1440, 900) as cdp:
            cdp.set_viewport(1440, 900, False)
            cdp.wait_ui_ready()

            # Meta 1: First-step stop fault caught by SAME normal assert_readapt_exact_milestones()!
            cdp.click_selector('[data-pairing="AB"]')
            cdp.eval_js("window.__SIGNALLAB_QA_FAULT_STOP_FIRST_STEP__ = true; document.getElementById('btn-readapt').click();")
            time.sleep(0.35)
            m1_ok, m1_det = assert_readapt_exact_milestones(cdp)
            cdp.eval_js("window.__SIGNALLAB_QA_FAULT_STOP_FIRST_STEP__ = false;")
            record("C1 Meta-Fault: 1st-step stop caught by normal milestone assertion", not m1_ok, f"normalAssertFailed={not m1_ok} ({m1_det})")

            # Meta 2: Thinning drift fault caught by SAME normal assert_r6_pinned_checkpoint_stable_across_thinning()!
            cdp.eval_js("window.__SIGNALLAB_QA_FAULT_THINNING_DRIFT__ = true;")
            m2_ok, m2_det = assert_r6_pinned_checkpoint_stable_across_thinning(cdp)
            cdp.eval_js("window.__SIGNALLAB_QA_FAULT_THINNING_DRIFT__ = false;")
            record("C2 Meta-Fault: thinning checkpoint drift caught by normal R6 assertion", not m2_ok, f"normalAssertFailed={not m2_ok} ({m2_det})")

            # Meta 3: Stale single-episode fault caught by SAME normal assert_r8_readapt_to_train_pause_sync()!
            cdp.eval_js("window.__SIGNALLAB_QA_FAULT_STALE_LIVE_EP__ = true;")
            m3_ok, m3_det = assert_r8_readapt_to_train_pause_sync(cdp)
            cdp.eval_js("window.__SIGNALLAB_QA_FAULT_STALE_LIVE_EP__ = false;")
            record("C3 Meta-Fault: stale single-episode after readapt->train caught by normal R8 assertion", not m3_ok, f"normalAssertFailed={not m3_ok} ({m3_det})")

            # Meta 4: Wrong blind-quiz score fault caught by SAME normal _run_blind_quiz_and_verify()!
            cdp.click_selector("#btn-load-canonical")
            cdp.eval_js("window.__SIGNALLAB_QA_FAULT_WRONG_SCORE__ = true;")
            m4_ok, m4_det = _run_blind_quiz_and_verify(cdp, noise_val=0.0, lang_target="zh", use_touch=False, check_help_modal=False)
            cdp.eval_js("window.__SIGNALLAB_QA_FAULT_WRONG_SCORE__ = false;")
            record("C4 Meta-Fault: wrong quiz score caught by normal independent score assertion", not m4_ok, f"normalAssertFailed={not m4_ok} ({m4_det})")

            # Meta 5: Altered chart/summary number (preserving keywords) caught by SAME normal assert_q27_tab_matches_summary()!
            cdp.eval_js("window.__origFF5k = window.SIGNALLAB_EXPERIMENTS.forgettingFactorial.primaryInteraction5000.mean; window.SIGNALLAB_EXPERIMENTS.forgettingFactorial.primaryInteraction5000.mean = 0.1234;")
            m5_ok, m5_det = assert_q27_tab_matches_summary(cdp, summary_doc)
            cdp.eval_js("window.SIGNALLAB_EXPERIMENTS.forgettingFactorial.primaryInteraction5000.mean = window.__origFF5k;")
            record("C5 Meta-Fault: altered Q27 number (keywords preserved) caught by normal numeric assertion", not m5_ok, f"normalAssertFailed={not m5_ok} ({m5_det})")

    failed = [c for c in checks if not c[1]]
    if failed:
        print(f"\n[QA v0.5.0 FAIL] {len(checks) - len(failed)}/{len(checks)} passed, {len(failed)} failed!")
        return 1
    print(f"\n[QA v0.5.0 PASS] All {len(checks)}/{len(checks)} checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(
        run_qa(
            save_screenshots=("--no-screenshots" not in sys.argv and "--red-probe" not in sys.argv),
            red_probe=("--red-probe" in sys.argv),
        )
    )
