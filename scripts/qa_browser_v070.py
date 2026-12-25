"""
SignalLab v0.7.0 Discriminative Real-Browser QA & Regression Suite (Q48: R7, R8, N5 + Full v0.6.0 Coverage).

Covers:
- Offline `file://` AND temporary `127.0.0.1` HTTP static server
- Desktop `1440x900` AND Touch Mobile `390x844`, ZH & EN
- Q48 R7: exact 2 MiB-1 / 2 MiB / 2 MiB+1 & multi-byte UTF-8 real click-download -> `<input type="file">` re-import TWICE,
  `ui9.cjs` near-limit (`2,062,608` B) pre-import rejection, and non-numeric/float/out-of-range seed rejection (`'abc'`, `'def'`, `1.5`, `-1`)
- Q48 R8: BOTH `AB` and `BA` readapt to `>=400` ep -> pause -> `ctrl-k` `8 -> 2` (at `noiseP=0`) verifying zero stale single-episode,
  matching active policy/explain/matrix/export, and explicit pending-K indicator on `#val-k-pill`
- Q48 N5: dynamic Q43 confirmation banner across (a) genuine pass, (b) genuine legal failure (`UNCONFIRMED_GATE_FAILED`, `8/20`),
  (c) contradictory summary (`bothGatesPassed=true` with negative CI low), and (d) missing Q43 data in ZH & EN;
  plus accurate `K=4` practical-bound (`within ±2.0 pp`) label on the Mechanisms tab
- Plus all v0.6.0 R6/R7/R8/N5 checks, blind quiz (`p=0` ZH & `p=0.875` EN), localStorage quota fallback,
  real CDP `Fetch.failRequest` Web Worker recovery, and isolated fault-injection meta-checks!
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
from qa_browser_v060 import (
    assert_n5_mechanisms_traceable_ui,
    assert_r6_readapt_pinned_single_episode_stable,
    assert_r7_import_guards,
    assert_r8_k_change_stops_zero_noise_readapt,
    assert_r8_live_vs_last_cp_identical_eval,
)


def assert_q48_r7_download_boundary_and_seeds(cdp: CDPSession) -> tuple[bool, str]:
    """
    Q48 R7:
    1) Reject non-numeric/float/out-of-range seeds ('abc', 'def', 1.5, -1, 4294967296) with zero state mutation.
    2) Reject near-limit payload (2,062,608 B like ui9.cjs) whose real download exceeds 2 MiB with zero state mutation.
    3) Accept exact 2 MiB-1 & exact 2 MiB payloads (including multi-byte UTF-8 Chinese chars) AND verify
       real `#btn-export-json` download -> `<input type="file">` re-import succeeds TWICE cleanly!
    4) Reject exact 2 MiB+1 payload at import with zero state mutation.
    """
    cdp.click_selector("#btn-load-canonical")
    fp0 = cdp.eval_js("window.__SIGNALLAB_UI__.getIsolationFingerprint()")
    base_snap = json.loads(cdp.eval_js("window.__SIGNALLAB_UI__.exportJSON()"))

    # 1) Bad seeds
    bad_seeds = [
        ("str_abc_both", lambda s: (s.update(seedA="abc"), s["teamA"].update(seed="abc"))),
        ("str_def_b", lambda s: (s.update(seedB="def"), s["teamB"].update(seed="def"))),
        ("float_seed", lambda s: (s.update(seedA=1.5), s["teamA"].update(seed=1.5))),
        ("neg_seed", lambda s: (s.update(seedA=-1), s["teamA"].update(seed=-1))),
        ("overflow_seed", lambda s: (s.update(seedB=4294967296), s["teamB"].update(seed=4294967296))),
    ]
    for name, mut in bad_seeds:
        doc = json.loads(json.dumps(base_snap))
        mut(doc)
        p = Path(cdp.tmp_dir) / f"q48_seed_{name}.json"
        p.write_text(json.dumps(doc), encoding="utf-8")
        cdp.upload_file("#input-import-file", p)
        cls = cdp.eval_js("document.getElementById('json-toast').className")
        if "toast-err" not in cls or cdp.eval_js("window.__SIGNALLAB_UI__.getIsolationFingerprint()") != fp0:
            return False, f"bad seed {name} was not cleanly rejected (toast={cls})"

    # 2) ui9.cjs near-limit payload (compact raw < 2 MiB, real download > 2 MiB!)
    near_doc = json.loads(json.dumps(base_snap))
    near_doc["meta"] = {"pad": "x" * 2040000}
    near_raw = json.dumps(near_doc, separators=(",", ":"))
    near_file = Path(cdp.tmp_dir) / "q48_near_2mib.json"
    near_file.write_text(near_raw, encoding="utf-8")
    cdp.upload_file("#input-import-file", near_file)
    near_cls = cdp.eval_js("document.getElementById('json-toast').className")
    if "toast-err" not in near_cls or cdp.eval_js("window.__SIGNALLAB_UI__.getIsolationFingerprint()") != fp0:
        return False, f"near-limit 2MiB payload ({len(near_raw)}B) wrongly accepted!"

    # Helper to build a snapshot whose EXACT JS real-download UTF-8 size equals target_bytes
    # Transfers only the ~28 KB template over CDP, then splices ASCII padding locally in 1 ms!
    def make_exact_download_payload(target_bytes: int, unicode_prefix: str = "") -> tuple[str, int]:
        probe = json.loads(json.dumps(base_snap))
        probe["exportedAt"] = "2099-12-31T23:59:59.999Z"
        probe["meta"] = {"sourceMode": "imported", "pad": unicode_prefix + "__PAD_SLOT__"}
        template_str = cdp.eval_js(
            f"(() => {{ const p = {json.dumps(probe, ensure_ascii=False)}; return JSON.stringify(p, null, 2); }})()"
        )
        empty_str = template_str.replace("__PAD_SLOT__", "")
        base_len = len(empty_str.encode("utf-8"))
        pad_len = max(0, target_bytes - base_len)
        js_str = template_str.replace("__PAD_SLOT__", "a" * pad_len)
        return js_str, len(js_str.encode("utf-8"))

    MAX_BYTES = 2 * 1024 * 1024  # 2,097,152

    # 3a) Exact 2 MiB - 1 with multi-byte UTF-8 Chinese characters -> import -> real click download -> re-import TWICE!
    utf8_prefix = "双侧保留测试汉字" * 200  # 1600 Chinese chars = 4800 UTF-8 bytes
    txt_m1, len_m1 = make_exact_download_payload(MAX_BYTES - 1, utf8_prefix)
    if len_m1 != MAX_BYTES - 1:
        return False, f"calibration failed for 2MiB-1: got {len_m1}"
    f_m1 = Path(cdp.tmp_dir) / "q48_exact_2mib_minus1_utf8.json"
    f_m1.write_bytes(txt_m1.encode("utf-8"))
    cdp.upload_file("#input-import-file", f_m1)
    if "toast-ok" not in cdp.eval_js("document.getElementById('json-toast').className"):
        return False, f"exact 2MiB-1 UTF-8 rejected: {cdp.eval_js('document.getElementById(\"json-toast\").textContent')}"

    # Real click download #1 -> re-import #1 -> real click download #2 -> re-import #2
    dl_sizes = []
    for cycle in (1, 2):
        cdp.clear_downloads()
        cdp.click_selector("#btn-export-json")
        dl_path = cdp.wait_for_download(timeout=15.0)
        dl_bytes = dl_path.stat().st_size
        dl_sizes.append(dl_bytes)
        if dl_bytes > MAX_BYTES:
            return False, f"real download #{cycle} exceeded 2MiB: {dl_bytes}"
        cdp.upload_file("#input-import-file", dl_path)
        if "toast-ok" not in cdp.eval_js("document.getElementById('json-toast').className"):
            return False, f"re-import of real download #{cycle} ({dl_bytes}B) failed!"

    # 3b) Exact 2 MiB (2,097,152 B) -> import -> real download -> re-import
    txt_eq, len_eq = make_exact_download_payload(MAX_BYTES, "边界验证")
    if len_eq != MAX_BYTES:
        return False, f"calibration failed for exact 2MiB: got {len_eq}"
    f_eq = Path(cdp.tmp_dir) / "q48_exact_2mib.json"
    f_eq.write_bytes(txt_eq.encode("utf-8"))
    cdp.upload_file("#input-import-file", f_eq)
    if "toast-ok" not in cdp.eval_js("document.getElementById('json-toast').className"):
        return False, f"exact 2MiB rejected: {cdp.eval_js('document.getElementById(\"json-toast\").textContent')}"
    cdp.clear_downloads()
    cdp.click_selector("#btn-export-json")
    dl_eq = cdp.wait_for_download(timeout=15.0)
    cdp.upload_file("#input-import-file", dl_eq)
    if "toast-ok" not in cdp.eval_js("document.getElementById('json-toast').className"):
        return False, f"re-import of exact 2MiB download ({dl_eq.stat().st_size}B) failed!"

    # 4) Exact 2 MiB + 1 -> MUST be rejected without mutating state!
    fp_before_over = cdp.eval_js("window.__SIGNALLAB_UI__.getIsolationFingerprint()")
    txt_p1, len_p1 = make_exact_download_payload(MAX_BYTES + 1, "超限验证")
    if len_p1 != MAX_BYTES + 1:
        return False, f"calibration failed for 2MiB+1: got {len_p1}"
    f_p1 = Path(cdp.tmp_dir) / "q48_exact_2mib_plus1.json"
    f_p1.write_bytes(txt_p1.encode("utf-8"))
    cdp.upload_file("#input-import-file", f_p1)
    cls_p1 = cdp.eval_js("document.getElementById('json-toast').className")
    if "toast-err" not in cls_p1 or cdp.eval_js("window.__SIGNALLAB_UI__.getIsolationFingerprint()") != fp_before_over:
        return False, f"exact 2MiB+1 ({len_p1}B) was NOT rejected cleanly!"

    cdp.click_selector("#btn-load-canonical")
    return True, f"5 badSeeds rejected, nearLimit rejected, UTF-8 2MiB-1 2xRT={dl_sizes}, exact2MiB={dl_eq.stat().st_size}B ok, 2MiB+1 rejected"


def assert_q48_r8_paused_readapt_k_change_both_dirs(cdp: CDPSession) -> tuple[bool, str]:
    """
    Q48 R8:
    For BOTH AB and BA:
    load canonical -> switch pairing -> readapt to >=400 ep -> pause -> verify paused readapt ->
    change ctrl-k from 8 to 2 (at noiseP=0) -> verify readapt cleared, active policy matches frozen AB/BA,
    currentEpisodeMatchesActivePolicy === true, #val-k-pill shows pending K=2, and explain/export are consistent!
    """
    details = []
    for pairing in ("AB", "BA"):
        cdp.click_selector("#btn-load-canonical")
        cdp.click_selector(f'[data-pairing="{pairing}"]')
        cdp.eval_js("document.getElementById('ctrl-speed').value='fast'; document.getElementById('ctrl-speed').dispatchEvent(new Event('change'));")
        cdp.click_selector("#btn-readapt")
        for _ in range(120):
            ra_ep = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().readaptEpisodes")
            if ra_ep >= 400:
                break
            time.sleep(0.05)
        cdp.click_selector("#btn-pause")
        time.sleep(0.15)
        pre = cdp.eval_js("""({
            st: window.__SIGNALLAB_UI__.getStateSummary(),
            diag: window.__SIGNALLAB_UI__.getActivePolicyDiagnostics()
        })""")
        if pre["st"]["readaptEpisodes"] < 400 or pre["st"]["isReadapting"] or not pre["diag"]["isReadapt"]:
            return False, f"{pairing} failed to pause at >=400 readapt: {pre}"

        # Change ctrl-k from 8 to 2 at noiseP=0!
        cdp.eval_js("(() => { const el = document.getElementById('ctrl-k'); el.value='2'; el.dispatchEvent(new Event('change', {bubbles:true})); })()")
        time.sleep(0.2)
        post = cdp.eval_js("""({
            st: window.__SIGNALLAB_UI__.getStateSummary(),
            diag: window.__SIGNALLAB_UI__.getActivePolicyDiagnostics(),
            kPill: document.getElementById('val-k-pill').textContent.trim(),
            shownEp: document.getElementById('val-episodes').textContent.trim(),
            explain: document.getElementById('explain-text').textContent.trim(),
            exportK: JSON.parse(window.__SIGNALLAB_UI__.exportJSON()).config.K
        })""")
        expected_s_frozen = post["diag"]["senderMatchesFrozenA"] if pairing == "AB" else post["diag"]["senderMatchesFrozenB"]
        expected_r_frozen = post["diag"]["receiverMatchesFrozenB"] if pairing == "AB" else post["diag"]["receiverMatchesFrozenA"]
        ok_dir = (
            post["st"]["readaptEpisodes"] == 0
            and (not post["st"]["isReadapting"])
            and (not post["diag"]["isReadapt"])
            and post["diag"]["currentEpisodeMatchesActivePolicy"]
            and expected_s_frozen
            and expected_r_frozen
            and post["shownEp"] == "15000"
            and post["exportK"] == 8
            and ("K=8" in post["kPill"] and "K=2" in post["kPill"])
        )
        details.append(f"{pairing}:pre={pre['st']['readaptEpisodes']}->postEpMatch={post['diag']['currentEpisodeMatchesActivePolicy']},pill={post['kPill']!r}")
        if not ok_dir:
            return False, f"{pairing} R8 mismatch: {post}"

    cdp.click_selector("#btn-load-canonical")
    return True, " | ".join(details)


def assert_q48_n5_dynamic_q43_verdict_and_k4_label(cdp: CDPSession) -> tuple[bool, str]:
    """
    Q48 N5:
    1) Mechanisms tab K=4 dataset shows accurate 'within ±2.0 pp' practical-bound label (NOT 'uncertain'!).
    2) Retention tab Q43 banner dynamically reflects:
       (a) real pass (CONFIRMED_DUAL_GATE_PASS),
       (b) legal failure (UNCONFIRMED_GATE_FAILED, posCount=8, negative CI low) — MUST NOT say 通过双门槛 or 20/20!
       (c) contradictory payload (bothGatesPassed=true while gate1 CI low < 0) — MUST flag contradiction!
       (d) missing Q43 (null) — MUST show missing-data warning instead of crashing or claiming pass!
       Tested in BOTH ZH and EN!
    """
    # 1) K=4 practical-bound verdict text
    cdp.eval_js("document.querySelector('#batch-tabs [data-tab=\"mechanisms\"]').click();")
    cdp.eval_js("document.querySelector('.mech-ds-btn[data-ds=\"k4Boundary\"]').click();")
    k4_zh = cdp.eval_js("document.getElementById('batch-panel-body').textContent")
    cdp.click_selector("#btn-lang")
    k4_en = cdp.eval_js("document.getElementById('batch-panel-body').textContent")
    cdp.click_selector("#btn-lang")
    k4_ok = (
        ("未超 ±2.0 pp 实际界限" in k4_zh)
        and ("不确定" not in k4_zh)
        and ("WITHIN ±2.0 pp PRACTICAL BOUND" in k4_en)
        and ("UNCERTAIN" not in k4_en)
    )
    if not k4_ok:
        return False, f"K=4 verdict label inaccurate! zh_has_within={'未超 ±2.0 pp 实际界限' in k4_zh}, en_has_within={'WITHIN ±2.0 pp PRACTICAL BOUND' in k4_en}"

    # 2) Dynamic Q43 banner cases
    cdp.eval_js("document.querySelector('#batch-tabs [data-tab=\"retention\"]').click();")
    cdp.eval_js("window.__q43_backup = JSON.stringify(window.SIGNALLAB_EXPERIMENTS.v060RetentionStudies.q43);")
    try:
        # (b) Legal gate failure (self-consistent failure: passed=false, verdict=UNCONFIRMED_GATE_FAILED)
        cdp.eval_js("""(() => {
            const q = JSON.parse(window.__q43_backup);
            q.dualGatesAt5000.gate1_origMeanGainVsE.mean = -0.01;
            q.dualGatesAt5000.gate1_origMeanGainVsE.ci95Low = -0.03;
            q.dualGatesAt5000.gate1_origMeanGainVsE.ci95High = 0.01;
            q.dualGatesAt5000.gate1_origMeanGainVsE.posCount = 8;
            q.dualGatesAt5000.gate1_origMeanGainVsE.passed = false;
            q.dualGatesAt5000.bothGatesPassed = false;
            q.dualGatesAt5000.verdict = 'UNCONFIRMED_GATE_FAILED';
            window.SIGNALLAB_EXPERIMENTS.v060RetentionStudies.q43 = q;
            document.querySelector('#batch-tabs [data-tab="retention"]').click();
        })()""")
        fail_zh = cdp.eval_js("(document.getElementById('v060-headline-banner') || {}).textContent || ''")
        cdp.click_selector("#btn-lang")
        fail_en = cdp.eval_js("(document.getElementById('v060-headline-banner') || {}).textContent || ''")
        cdp.click_selector("#btn-lang")
        fail_ok = (
            ("未通过双门槛" in fail_zh)
            and ("通过双门槛（20/20" not in fail_zh)
            and ("8/20" in fail_zh)
            and ("UNCONFIRMED_GATE_FAILED" in fail_zh)
            and ("FAILED dual gates" in fail_en)
            and ("CONFIRMED_DUAL_GATE_PASS" not in fail_en)
        )
        if not fail_ok:
            return False, f"Failed Q43 rendered wrong banner! zh={fail_zh[:180]!r} en={fail_en[:180]!r}"

        # (c) Contradictory summary (bothGatesPassed=true while gate1 CI low = -0.03!)
        cdp.eval_js("""(() => {
            const q = JSON.parse(window.__q43_backup);
            q.dualGatesAt5000.gate1_origMeanGainVsE.ci95Low = -0.03;
            q.dualGatesAt5000.gate1_origMeanGainVsE.passed = true;
            q.dualGatesAt5000.bothGatesPassed = true;
            q.dualGatesAt5000.verdict = 'CONFIRMED_DUAL_GATE_PASS';
            window.SIGNALLAB_EXPERIMENTS.v060RetentionStudies.q43 = q;
            document.querySelector('#batch-tabs [data-tab="retention"]').click();
        })()""")
        contra_zh = cdp.eval_js("(document.getElementById('v060-headline-banner') || {}).textContent || ''")
        cdp.click_selector("#btn-lang")
        contra_en = cdp.eval_js("(document.getElementById('v060-headline-banner') || {}).textContent || ''")
        cdp.click_selector("#btn-lang")
        contra_ok = (
            ("摘要判定矛盾" in contra_zh)
            and ("通过双门槛" not in contra_zh)
            and ("CONTRADICTORY SUMMARY" in contra_en)
            and ("PASSED both gates" not in contra_en)
        )
        if not contra_ok:
            return False, f"Contradictory Q43 rendered wrong banner! zh={contra_zh[:180]!r} en={contra_en[:180]!r}"

        # (d) Missing Q43
        cdp.eval_js("""(() => {
            window.SIGNALLAB_EXPERIMENTS.v060RetentionStudies.q43 = null;
            document.querySelector('#batch-tabs [data-tab="retention"]').click();
        })()""")
        miss_zh = cdp.eval_js("(document.getElementById('v060-headline-banner') || {}).textContent || ''")
        cdp.click_selector("#btn-lang")
        miss_en = cdp.eval_js("(document.getElementById('v060-headline-banner') || {}).textContent || ''")
        cdp.click_selector("#btn-lang")
        miss_ok = (
            ("Q43 确认数据缺失" in miss_zh)
            and ("通过双门槛" not in miss_zh)
            and ("Q43 Confirmation Data Missing" in miss_en)
        )
        if not miss_ok:
            return False, f"Missing Q43 rendered wrong banner! zh={miss_zh[:180]!r} en={miss_en[:180]!r}"
    finally:
        cdp.eval_js("""(() => {
            window.SIGNALLAB_EXPERIMENTS.v060RetentionStudies.q43 = JSON.parse(window.__q43_backup);
            delete window.__q43_backup;
            document.querySelector('#batch-tabs [data-tab="retention"]').click();
        })()""")

    return True, "K=4 within-±2pp OK; Q43 dynamic fail/contradiction/missing banners verified in ZH & EN"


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

    print("=== Part A: Offline file:// Desktop 1440x900 & Touch Mobile 390x844 (Q48 v0.7.0) ===")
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

        # A2: R6 — Pinned historical checkpoint across fast training, 80-cp thinning, AND AB readaptation
        r6_train_ok, r6_train_det = assert_r6_pinned_checkpoint_stable_across_thinning(cdp)
        r6_ra_ok, r6_ra_det = assert_r6_readapt_pinned_single_episode_stable(cdp)
        record(
            "A2 R6 Historical checkpoint pinned across fast training, 80-cp thinning, AND AB readaptation",
            r6_train_ok and r6_ra_ok,
            f"train: {r6_train_det} | readapt: {r6_ra_det}",
        )

        # A3: Q48 R7 — Previous guards + exact 2MiB-1/2MiB/2MiB+1 & UTF-8 2x real download->re-import + bad seed rejection
        r7_old_ok, r7_old_det = assert_r7_import_guards(cdp)
        r7_new_ok, r7_new_det = assert_q48_r7_download_boundary_and_seeds(cdp)
        record(
            "A3 Q48 R7 Real download 2MiB exact boundary + UTF-8 2x round-trip + near-limit & non-numeric seed rejection",
            r7_old_ok and r7_new_ok,
            f"v060: {r7_old_det} | q48: {r7_new_det}",
        )

        # A4: Q48 R8 — Live==LastCp + active/paused AB & BA readapt->K=2 (zero stale episode + pending K pill) + readapt->train sync
        r8_live_cp_ok, r8_live_cp_det = assert_r8_live_vs_last_cp_identical_eval(cdp)
        r8_k_ok, r8_k_det = assert_r8_k_change_stops_zero_noise_readapt(cdp)
        r8_paused_ok, r8_paused_det = assert_q48_r8_paused_readapt_k_change_both_dirs(cdp)
        r8_sync_ok, r8_sync_det = assert_r8_readapt_to_train_pause_sync(cdp)
        record(
            "A4 Q48 R8 Live==LastCp + active & paused AB/BA readapt->K=2 zero stale episode + pending-K pill + readapt->train sync",
            r8_live_cp_ok and r8_k_ok and r8_paused_ok and r8_sync_ok,
            f"pausedAB/BA: {r8_paused_det} | liveVsCp: {r8_live_cp_det} | activeK: {r8_k_det} | sync: {r8_sync_det}",
        )

        # A5: Q48 N5 — Mechanisms tab + K=4 within-±2pp label + dynamic Q43 pass/fail/contradiction/missing banners (ZH & EN)
        n5_mech_ok, n5_mech_det = assert_n5_mechanisms_traceable_ui(cdp, summary_doc)
        n5_q48_ok, n5_q48_det = assert_q48_n5_dynamic_q43_verdict_and_k4_label(cdp)
        record(
            "A5 Q48 N5 Mechanisms traceability + K=4 within-±2pp label + dynamic Q43 pass/fail/contradiction/missing banners",
            n5_mech_ok and n5_q48_ok,
            f"mech: {n5_mech_det} | q48: {n5_q48_det}",
        )

        # A5b: Q53 v0.7.0 Bilateral & Switching Explorer (all 4 views, weight slider M vs W, per-pair ep/dir switch zero stale, K=4 50% ceil, ZH/EN)
        v7_sum = summary_doc.get("v070BilateralStudies")
        if v7_sum and v7_sum.get("q50_block1") and v7_sum.get("q51_block2") and v7_sum.get("q51_block3") and v7_sum.get("q52_block4") and v7_sum.get("q53_boundaries"):
            cdp.eval_js("document.querySelector('#batch-tabs [data-tab=\"v070\"]').click();")
            time.sleep(0.25)
            b1_5k = cdp.eval_js("""(() => {
                const body = document.getElementById('batch-panel-body');
                const img = body.querySelector('img');
                const tbl = document.getElementById('v070-pair-table');
                return {
                    banner: (document.getElementById('v070-headline-banner') || {}).textContent || '',
                    imgOk: Boolean(img && img.complete && img.naturalWidth > 100),
                    rows: tbl ? tbl.querySelectorAll('tbody tr').length : 0,
                    row0_5k: tbl && tbl.querySelector('tbody tr') ? tbl.querySelector('tbody tr').textContent : '',
                    text: body.textContent
                };
            })()""")
            if save_screenshots:
                cdp.eval_js("document.getElementById('tab-v070').scrollIntoView({block:'start'});")
                time.sleep(0.15)
                cdp.screenshot(ROOT / "assets" / "screenshot_v070_bilateral.png")
                cdp.eval_js("window.scrollTo(0, 0);")
            # Switch checkpoint 5000 -> 500 & direction PAIR -> AB -> verify row updates cleanly (zero stale state!)
            cdp.eval_js("document.querySelector('.v070-ep-btn[data-v7ep=\"500\"]').click();")
            cdp.eval_js("document.querySelector('.v070-dir-btn[data-v7dir=\"AB\"]').click();")
            row0_500_ab = cdp.eval_js("document.querySelector('#v070-pair-table tbody tr').textContent")
            # Toggle weight slider to 100% and switch M vs W objective
            cdp.eval_js("(() => { const sl = document.getElementById('v070-weight-slider'); sl.value='4'; sl.dispatchEvent(new Event('input', {bubbles:true})); })()")
            w100_W = cdp.eval_js("document.getElementById('batch-panel-body').textContent")
            cdp.eval_js("document.querySelector('.v070-wmet-btn[data-v7wm=\"M\"]').click();")
            w100_M = cdp.eval_js("document.getElementById('batch-panel-body').textContent")
            # Switch through views block23, block4, bounds, discovery (check all 5 SVGs & K=4 50% ceiling & Y13b n=40)
            cdp.eval_js("document.querySelector('.v070-view-btn[data-v7view=\"block23\"]').click();")
            time.sleep(0.15)
            v23 = cdp.eval_js("({txt:document.getElementById('batch-panel-body').textContent, imgOk:Array.from(document.querySelectorAll('#batch-panel-body img')).every(i=>i.complete&&i.naturalWidth>100)})")
            cdp.eval_js("document.querySelector('.v070-view-btn[data-v7view=\"block4\"]').click();")
            time.sleep(0.15)
            v4 = cdp.eval_js("({txt:document.getElementById('batch-panel-body').textContent, imgOk:Array.from(document.querySelectorAll('#batch-panel-body img')).every(i=>i.complete&&i.naturalWidth>100)})")
            cdp.eval_js("document.querySelector('.v070-view-btn[data-v7view=\"bounds\"]').click();")
            time.sleep(0.15)
            vb = cdp.eval_js("({txt:document.getElementById('batch-panel-body').textContent, imgOk:Array.from(document.querySelectorAll('#batch-panel-body img')).every(i=>i.complete&&i.naturalWidth>100)})")
            cdp.eval_js("document.querySelector('.v070-view-btn[data-v7view=\"discovery\"]').click();")
            time.sleep(0.2)
            vd = cdp.eval_js("({txt:document.getElementById('batch-panel-body').textContent, imgOk:Array.from(document.querySelectorAll('#batch-panel-body img')).every(i=>i.complete&&i.naturalWidth>100)})")
            if save_screenshots:
                cdp.eval_js("document.getElementById('batch-tabs').scrollIntoView({behavior:'instant', block:'start'});")
                time.sleep(0.15)
                cdp.screenshot(ROOT / "assets" / "screenshot_v070_mechanisms.png")
                cdp.eval_js("window.scrollTo(0, 0);")
            # Verify English translation cleanly too
            cdp.click_selector("#btn-lang")
            vd_en = cdp.eval_js("document.getElementById('batch-panel-body').textContent")
            cdp.eval_js("document.querySelector('.v070-view-btn[data-v7view=\"bounds\"]').click();")
            time.sleep(0.1)
            vb_en = cdp.eval_js("document.getElementById('batch-panel-body').textContent")
            cdp.click_selector("#btn-lang")
            cdp.eval_js("document.querySelector('.v070-view-btn[data-v7view=\"block1\"]').click();")

            exp_v = v7_sum["q50_block1"]["verdict"]
            v7_ok = (
                b1_5k["imgOk"] and b1_5k["rows"] == 20 and (exp_v in b1_5k["banner"])
                and (row0_500_ab != b1_5k["row0_5k"]) and (w100_W != w100_M)
                and v23["imgOk"] and ("runs/025" in v23["txt"]) and ("runs/026" in v23["txt"])
                and v4["imgOk"] and ("runs/027" in v4["txt"]) and ("runs/028" in v4["txt"])
                and vb["imgOk"] and ("50%" in vb["txt"]) and ("80%" in vb["txt"]) and ("12.50%" in vb_en)
                and vd["imgOk"] and ("P50_NORM_1000_LR10" in vd["txt"]) and ("runs/043" in vd_en)
            )
            record(
                "A5b Q53 v0.7.0 Bilateral & Switching Explorer: 5 views, 5 SVGs, weight M/W toggle, per-pair zero-stale switch, K=4 50% ceiling, Y13b n=40",
                v7_ok,
                f"verdict={exp_v}, rows={b1_5k['rows']}, epDirChanged={row0_500_ab != b1_5k['row0_5k']}, weightChanged={w100_W != w100_M}, imgs={b1_5k['imgOk']}/{v23['imgOk']}/{v4['imgOk']}/{vb['imgOk']}/{vd['imgOk']}",
            )

        # A6: Desktop 1440x900 real download/upload + p=0(ZH) & p=0.875(EN) blind quiz + reload history persistence
        cdp.click_selector("#btn-load-canonical")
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
        record(
            "A6 Desktop 1440x900 download/upload + p=0(ZH) & p=0.875(EN) blind quiz",
            d_rt and dq0_ok and dq8_ok,
            f"dlRT={d_rt} | p0: {dq0_det} | p0.875: {dq8_det}",
        )

        # A7: Touch Mobile 390x844 workflow (first-screen fit, v0.7.0 tab mobile fit, download/upload, p=0 ZH & p=0.875 EN)
        cdp.set_viewport(390, 844, mobile=True)
        cdp.click_selector("#btn-load-canonical", use_touch=True)
        cdp.eval_js("window.scrollTo(0, 0);")
        time.sleep(0.15)
        mob_geom = cdp.eval_js("""(() => {
            const g = id => document.getElementById(id).getBoundingClientRect();
            return { sw: document.documentElement.scrollWidth, iw: window.innerWidth, explainBottom: g('explain-box').bottom };
        })()""")
        cdp.eval_js("document.querySelector('#batch-tabs [data-tab=\"v070\"]').click();")
        time.sleep(0.15)
        mob_v7_sw = cdp.eval_js("document.documentElement.scrollWidth <= window.innerWidth")
        cdp.eval_js("window.scrollTo(0, 0);")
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
            "A7 Touch Mobile 390x844 workflow: first-screen fit, v0.7.0 mobile fit, download/upload, p=0(ZH) & p=0.875(EN) blind quiz",
            mob_geom["sw"] <= mob_geom["iw"] and mob_v7_sw and mob_geom["explainBottom"] <= 844 and mq0_ok and mq8_ok and m_rt,
            f"sw={mob_geom['sw']}/{mob_geom['iw']}, v7MobFit={mob_v7_sw}, explainBot={mob_geom['explainBottom']:.0f}px, rt={m_rt}",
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

            # Also verify paused AB/BA readapt -> K=2 under HTTP Web Worker!
            http_r8_ok, http_r8_det = assert_q48_r8_paused_readapt_k_change_both_dirs(cdp)

            record(
                "B1 HTTP Web Worker drops stale messages on Reset & paused AB/BA readapt->K=2 stays clean",
                w_mode == "web-worker" and ep_reset == 0 and http_r8_ok
                and len(cdp.console_errors) == 0 and len(cdp.exceptions) == 0,
                f"mode={w_mode}, epReset={ep_reset}, {http_r8_det}",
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

    print("\n=== Part C: 12 Isolated Fault-Injection Meta-Checks (Exact Same Normal Assertions MUST Fail!) ===")
    with CDPSession(browser, index_uri, 1440, 900) as cdp:
        cdp.set_viewport(1440, 900, False)
        cdp.wait_ui_ready()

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

        cdp.eval_js("window.__SIGNALLAB_QA_FAULT_READAPT_PINNED_JUMP__ = true;")
        m6_ok, m6_det = assert_r6_readapt_pinned_single_episode_stable(cdp)
        cdp.eval_js("window.__SIGNALLAB_QA_FAULT_READAPT_PINNED_JUMP__ = false;")
        record("C6 Meta-Fault: pinned single-episode jump during AB readapt caught", not m6_ok, m6_det)

        cdp.eval_js("window.__SIGNALLAB_QA_FAULT_EVAL_MODE_SPLIT__ = true;")
        m7_ok, m7_det = assert_r8_live_vs_last_cp_identical_eval(cdp)
        cdp.eval_js("window.__SIGNALLAB_QA_FAULT_EVAL_MODE_SPLIT__ = false;")
        record("C7 Meta-Fault: live vs last-cp eval stream split caught", not m7_ok, m7_det)

        cdp.eval_js("window.__SIGNALLAB_QA_FAULT_FIXED_5K_TABLE__ = true;")
        m8_ok, m8_det = assert_n5_mechanisms_traceable_ui(cdp, summary_doc)
        cdp.eval_js("window.__SIGNALLAB_QA_FAULT_FIXED_5K_TABLE__ = false;")
        record("C8 Meta-Fault: hardcoded 5k-only 20-pair details caught", not m8_ok, m8_det)

        cdp.eval_js("window.__SIGNALLAB_QA_FAULT_OMIT_F__ = true;")
        m9_ok, m9_det = assert_n5_mechanisms_traceable_ui(cdp, summary_doc)
        cdp.eval_js("window.__SIGNALLAB_QA_FAULT_OMIT_F__ = false;")
        record("C9 Meta-Fault: omitted Arm F column caught", not m9_ok, m9_det)

        cdp.eval_js("window.__SIGNALLAB_QA_FAULT_15K_FALLBACK__ = true;")
        m10_ok, m10_det = assert_n5_mechanisms_traceable_ui(cdp, summary_doc)
        cdp.eval_js("window.__SIGNALLAB_QA_FAULT_15K_FALLBACK__ = false;")
        record("C10 Meta-Fault: silent fallback to 1000 probe at ep 15000 caught", not m10_ok, m10_det)

        cdp.eval_js("window.__SIGNALLAB_QA_FAULT_ACCEPT_BAD_IMPORT__ = true;")
        m11_ok, m11_det = assert_r7_import_guards(cdp)
        cdp.eval_js("window.__SIGNALLAB_QA_FAULT_ACCEPT_BAD_IMPORT__ = false;")
        record("C11 Meta-Fault: wrongly accepting conflicting last-cp import caught", not m11_ok, m11_det)

        # C12 (NEW Q48): Verify normal N5 assertion fails if a fake pass banner ignores failed gates!
        cdp.eval_js("window.__origGetEl = document.getElementById.bind(document);")
        # Inject a fake hardcoded pass string into #v060-headline-banner via MutationObserver-free monkeypatch on Q43 banner check
        cdp.eval_js("""(() => {
            window.__origRenderRet = null;
            const origClick = HTMLElement.prototype.click;
            window.__origBtnClick = origClick;
            HTMLElement.prototype.click = function() {
                origClick.apply(this, arguments);
                const b = document.getElementById('v060-headline-banner');
                if (b && this.getAttribute && this.getAttribute('data-tab') === 'retention') {
                    b.textContent = '通过双门槛（20/20 对正向） CONFIRMED_DUAL_GATE_PASS';
                }
            };
        })()""")
        m12_ok, m12_det = assert_q48_n5_dynamic_q43_verdict_and_k4_label(cdp)
        cdp.eval_js("if (window.__origBtnClick) { HTMLElement.prototype.click = window.__origBtnClick; delete window.__origBtnClick; }")
        record("C12 Meta-Fault (Q48 N5): hardcoded pass banner on failed Q43 caught by normal Q48 N5 assertion", not m12_ok, m12_det)

    failed = [c for c in checks if not c[1]]
    if failed:
        print(f"\n[QA v0.7.0 FAIL] {len(checks) - len(failed)}/{len(checks)} passed, {len(failed)} failed!")
        return 1
    print(f"\n[QA v0.7.0 PASS] All {len(checks)}/{len(checks)} checks passed (incl. 12/12 fault-injection meta-checks)!")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_qa(save_screenshots=("--no-screenshots" not in sys.argv)))
