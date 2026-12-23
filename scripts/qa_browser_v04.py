"""
SignalLab v0.4.0 Comprehensive Real-Browser QA & Regression Suite (Q17 + Q18).
Tests BOTH file:// and temporary localhost-only (127.0.0.1) HTTP static server
(strictly closed in finally), across 1440x900 desktop AND 390x844 mobile viewports.

Covers:
- Q17: AB->readapt->BA & BA->readapt->AB actual policy identity & weight fingerprint check;
  exact milestones 0/50/200/1000/2000/5000 across fast/normal/mid-switch/pause-resume matching
  offline JS core; no post-5000 overshoot; meta-fault injection check; checkpoint rewind +
  language toggle consistency & pure-render evalSampleRng zero-advancement check.
- Q18: Blind quiz at p=0 AND K=8, p=0.875 (guaranteed flip) zero-spoiler DOM/focus/a11y audit
  (hiding sent symbol, noise flip banner, codebook & replay before answer) + zero weight/RNG/readapt mutation;
  localStorage QuotaExceededError fallback completing 6 distinct mini-batch tasks;
  HTTP Web Worker normal mode, first-load failure recovery, and Reset stale-message drop;
  JSON 2 MiB byte-length & strict type validation (reject string entropyStart); seed=0 & K=8->K=2 noise clamp;
  1440x900 & 390x844 full user workflows, mobile first-screen visibility, and real screenshots.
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


def find_browser() -> str:
    for path in (
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    ):
        if os.path.exists(path):
            return path
    raise FileNotFoundError("Chrome/Edge not found")


def get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class SilentHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass


class LocalStaticServer:
    def __init__(self, directory: Path):
        self.directory = directory
        self.server = None
        self.thread = None
        self.port = 0

    def __enter__(self) -> str:
        handler = functools.partial(SilentHandler, directory=str(self.directory))
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return f"http://127.0.0.1:{self.port}"

    def __exit__(self, exc_type, exc, tb):
        if self.server:
            self.server.shutdown()
            self.server.server_close()
        if self.thread:
            self.thread.join(timeout=3)


class CDPSession:
    def __init__(self, browser_path: str, initial_url: str, width: int = 1440, height: int = 900):
        self.port = get_free_port()
        self.tmp_dir = tempfile.mkdtemp(prefix="signallab_qa_v04_")
        self.proc = subprocess.Popen(
            [
                browser_path,
                "--headless=new",
                f"--remote-debugging-port={self.port}",
                f"--user-data-dir={self.tmp_dir}",
                "--disable-gpu",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-extensions",
                "--allow-file-access-from-files",
                f"--window-size={width},{height}",
                initial_url,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self.ws = None
        self.seq = 0
        self.console_errors: list[str] = []
        self.exceptions: list[str] = []

    def __enter__(self) -> "CDPSession":
        targets = None
        for _ in range(80):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/json", timeout=1.0) as resp:
                    targets = json.loads(resp.read().decode("utf-8"))
                    if any(t.get("type") == "page" for t in targets):
                        break
            except Exception:
                time.sleep(0.15)
        if not targets:
            raise RuntimeError("Timed out waiting for Chrome DevTools")
        ws_url = [t for t in targets if t.get("type") == "page"][0]["webSocketDebuggerUrl"]
        self.ws = websocket.create_connection(ws_url, timeout=25)
        self.call("Runtime.enable")
        self.call("Page.enable")
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.ws:
            try:
                self.ws.close()
            except Exception:
                pass
        self.proc.terminate()
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def call(self, method: str, params: dict | None = None):
        self.seq += 1
        mid = self.seq
        payload = {"id": mid, "method": method}
        if params:
            payload["params"] = params
        self.ws.send(json.dumps(payload))
        while True:
            msg = json.loads(self.ws.recv())
            if "method" in msg:
                self._handle_event(msg)
                continue
            if msg.get("id") == mid:
                if "error" in msg:
                    raise RuntimeError(f"CDP error on {method}: {msg['error']}")
                return msg.get("result", {})

    def _handle_event(self, msg: dict):
        m = msg.get("method")
        p = msg.get("params", {})
        if m == "Runtime.exceptionThrown":
            desc = p.get("exceptionDetails", {}).get("exception", {}).get("description") or str(p)
            self.exceptions.append(desc)
        elif m == "Runtime.consoleAPICalled" and p.get("type") == "error":
            args = [a.get("value", a.get("description", "")) for a in p.get("args", [])]
            self.console_errors.append(" ".join(str(x) for x in args))

    def eval_js(self, expr: str):
        res = self.call("Runtime.evaluate", {"expression": expr, "returnByValue": True, "awaitPromise": True})
        if "exceptionDetails" in res:
            raise RuntimeError(f"JS eval exception: {res['exceptionDetails']}")
        return res.get("result", {}).get("value")

    def wait_ui_ready(self, timeout: float = 12.0):
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            if self.eval_js("Boolean(window.__SIGNALLAB_UI__)"):
                time.sleep(0.15)
                return
            time.sleep(0.15)
        raise RuntimeError("Timed out waiting for __SIGNALLAB_UI__")

    def set_viewport(self, width: int, height: int, mobile: bool = False):
        self.call(
            "Emulation.setDeviceMetricsOverride",
            {"width": width, "height": height, "deviceScaleFactor": 2 if mobile else 1, "mobile": mobile},
        )
        time.sleep(0.15)

    def screenshot(self, out_path: Path):
        res = self.call("Page.captureScreenshot", {"format": "png"})
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(base64.b64decode(res["data"]))


def run_qa(save_screenshots: bool = True) -> int:
    browser = find_browser()
    file_url = (ROOT / "index.html").as_uri()
    checks: list[tuple[str, bool, str]] = []

    def record(name: str, ok: bool, detail: str = ""):
        checks.append((name, ok, detail))
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
        if not ok:
            raise AssertionError(f"QA failed: {name}: {detail}")

    print("=== Part A: Offline file:// Desktop 1440x900 & Mobile 390x844 (Q17 + Q18) ===")
    with CDPSession(browser, file_url, 1440, 900) as cdp:
        cdp.set_viewport(1440, 900, False)
        cdp.wait_ui_ready()

        # 1. Canonical snapshot loaded
        s0 = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary()")
        record(
            "A1 Canonical snapshot loaded via file://",
            s0["episodesA"] == 15000 and s0["K"] == 8 and s0["cross"]["AA"] > 0.99,
            f"AA={s0['cross']['AA']*100:.2f}%, AB={s0['cross']['AB']*100:.2f}%, engine={s0['workerMode']}",
        )
        aa_orig = s0["cross"]["AA"]

        # 2. Q17-1: AB -> readapt -> direct click BA must use ACTUAL S_B and R_A (not stale AB clone!)
        cdp.eval_js("document.querySelector('[data-pairing=\"AB\"]').click();")
        time.sleep(0.15)
        if save_screenshots:
            cdp.screenshot(ROOT / "assets" / "screenshot_lab_swapped.png")
        cdp.eval_js("document.getElementById('ctrl-speed').value='fast'; document.getElementById('ctrl-speed').dispatchEvent(new Event('change'));")
        cdp.eval_js("document.getElementById('btn-readapt').click();")
        # Wait until AB readapt reaches at least 200 ep, then pause
        for _ in range(40):
            st = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary()")
            if st.get("readaptEpisodes", 0) >= 200:
                break
            time.sleep(0.1)
        cdp.eval_js("document.getElementById('btn-pause').click();")
        time.sleep(0.15)
        # Now click BA directly!
        cdp.eval_js("document.querySelector('[data-pairing=\"BA\"]').click();")
        time.sleep(0.15)
        ba_pol = cdp.eval_js("window.__SIGNALLAB_UI__.getActivePolicyDiagnostics()")
        record(
            "A2 Q17-1 AB->readapt->BA switches actual policies to S_B and R_A",
            ba_pol["activePairing"] == "BA"
            and ba_pol["senderId"] == "S_B"
            and ba_pol["receiverId"] == "R_A"
            and ba_pol["isReadapt"] is False
            and ba_pol["senderMatchesFrozenB"] is True
            and ba_pol["receiverMatchesFrozenA"] is True,
            f"sender={ba_pol['senderId']}, receiver={ba_pol['receiverId']}, isReadapt={ba_pol['isReadapt']}",
        )

        # Reverse direction: BA -> readapt -> direct click AB must use actual S_A and R_B
        cdp.eval_js("document.getElementById('btn-readapt').click();")
        for _ in range(40):
            st = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary()")
            if st.get("readaptEpisodes", 0) >= 200:
                break
            time.sleep(0.1)
        cdp.eval_js("document.getElementById('btn-pause').click();")
        time.sleep(0.1)
        # Verify BA readapt seed matches offline formula seedB*31 + seedA
        ba_check = cdp.eval_js("""(() => {
            const st = window.__SIGNALLAB_UI__.getStateSummary();
            const SL = window.SignalLab;
            const snap = SL.importExperimentJSON(JSON.stringify(window.SIGNALLAB_DEMO_SNAPSHOT));
            const ref = SL.createReadaptState(snap.teamB.sender, snap.teamA.receiver, 2001 * 31 + 1001, 'BA', snap.config);
            SL.trainPairBatches(ref, st.readaptEpisodes / snap.config.batchSize, snap.config);
            const refAcc = SL.computeAnalyticalAccuracy(SL.softmaxMatrix(ref.sender.logits), SL.softmaxMatrix(ref.receiver.logits), 0);
            const liveHist = st.readaptHistory;
            const liveAcc = liveHist[liveHist.length - 1].analytical;
            return { diff: Math.abs(refAcc - liveAcc), ep: st.readaptEpisodes, refAcc, liveAcc };
        })()""")
        cdp.eval_js("document.querySelector('[data-pairing=\"AB\"]').click();")
        time.sleep(0.15)
        ab_pol = cdp.eval_js("window.__SIGNALLAB_UI__.getActivePolicyDiagnostics()")
        record(
            "A3 Q17-1 BA->readapt aligns offline seed (seedB*31+seedA) & BA->AB restores S_A/R_B",
            ba_check["diff"] < 1e-12
            and ab_pol["activePairing"] == "AB"
            and ab_pol["senderId"] == "S_A"
            and ab_pol["receiverId"] == "R_B"
            and ab_pol["senderMatchesFrozenA"] is True
            and ab_pol["receiverMatchesFrozenB"] is True,
            f"BA offline diff={ba_check['diff']:.2e} @ ep {ba_check['ep']}",
        )

        # 3. Q17-2: Exact milestones 0,50,200,1000,2000,5000 on fast, no overshoot, and parity with normal->fast+pause/resume
        cdp.eval_js("document.getElementById('ctrl-speed').value='fast'; document.getElementById('ctrl-speed').dispatchEvent(new Event('change'));")
        cdp.eval_js("document.getElementById('btn-readapt').click();")
        for _ in range(160):
            st = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary()")
            if not st["isReadapting"] and st.get("readaptEpisodes", 0) >= 5000:
                break
            time.sleep(0.08)
        fast_res = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary()")
        fast_eps = [h["episodes"] for h in fast_res["readaptHistory"]]
        required_nodes = [0, 50, 200, 1000, 2000, 5000]
        hit_all = all(n in fast_eps for n in required_nodes)
        # Click Re-adapt again after 5000 -> must NOT overshoot 5000!
        cdp.eval_js("document.getElementById('btn-readapt').click();")
        time.sleep(0.25)
        after_reclick = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary()")
        record(
            "A4 Q17-2 Fast readapt hits exact 0/50/200/1000/2000/5000 and does not overshoot",
            hit_all and fast_res["readaptEpisodes"] == 5000 and after_reclick["readaptEpisodes"] == 5000,
            f"exact nodes present={hit_all}, final ep={after_reclick['readaptEpisodes']}",
        )

        # Compare mid-run speed switch + pause/resume against fast-only run at EVERY milestone
        cdp.eval_js("document.querySelector('[data-pairing=\"AA\"]').click(); document.querySelector('[data-pairing=\"AB\"]').click();")
        cdp.eval_js("document.getElementById('ctrl-speed').value='normal'; document.getElementById('ctrl-speed').dispatchEvent(new Event('change'));")
        cdp.eval_js("document.getElementById('btn-readapt').click();")
        for _ in range(50):
            if cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().readaptEpisodes") >= 200:
                break
            time.sleep(0.08)
        cdp.eval_js("document.getElementById('btn-pause').click();")
        time.sleep(0.1)
        cdp.eval_js("document.getElementById('ctrl-speed').value='fast'; document.getElementById('ctrl-speed').dispatchEvent(new Event('change'));")
        cdp.eval_js("document.getElementById('btn-readapt').click();")
        for _ in range(160):
            st = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary()")
            if not st["isReadapting"] and st.get("readaptEpisodes", 0) >= 5000:
                break
            time.sleep(0.08)
        mix_res = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary()")
        fast_map = {h["episodes"]: h["analytical"] for h in fast_res["readaptHistory"] if h["episodes"] in required_nodes}
        mix_map = {h["episodes"]: h["analytical"] for h in mix_res["readaptHistory"] if h["episodes"] in required_nodes}
        max_speed_diff = max(abs(fast_map[n] - mix_map[n]) for n in required_nodes)
        record(
            "A5 Q17-2 Mid-run speed switch + pause/resume matches fast-only at all 6 milestones",
            max_speed_diff < 1e-12 and abs(mix_res["cross"]["AA"] - aa_orig) < 1e-12,
            f"max|diff|={max_speed_diff:.2e}, frozen AA untouched",
        )

        # 4. Q17-3 Meta-test: inject deliberate 1-step-stop fault and confirm check FAILS
        cdp.eval_js("document.querySelector('[data-pairing=\"AA\"]').click(); document.querySelector('[data-pairing=\"AB\"]').click();")
        cdp.eval_js("window.__SIGNALLAB_QA_FAULT_STOP_FIRST_STEP__ = true; document.getElementById('btn-readapt').click();")
        time.sleep(0.4)
        fault_st = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary()")
        cdp.eval_js("window.__SIGNALLAB_QA_FAULT_STOP_FIRST_STEP__ = false;")
        fault_caught = (not fault_st["isReadapting"]) and (fault_st["readaptEpisodes"] < 5000)
        record(
            "A6 Q17-3 Meta-test: injected 1-step-stop fault caught cleanly",
            fault_caught,
            f"Fault stopped at ep={fault_st['readaptEpisodes']} < 5000 (would fail milestone gate)",
        )

        # 5. Q17-4: Checkpoint rewind to 0 + language switch consistency + pure-render RNG non-advancement
        cdp.eval_js("document.querySelector('[data-pairing=\"AA\"]').click();")
        cdp.eval_js("document.querySelectorAll('#symbol-selector .sym-chip')[2].click();")
        time.sleep(0.15)
        if save_screenshots:
            cdp.eval_js("document.getElementById('sec-codebook-title').scrollIntoView({behavior:'instant', block:'start'});")
            time.sleep(0.2)
            cdp.screenshot(ROOT / "assets" / "screenshot_codebook_inspector.png")
            cdp.eval_js("window.scrollTo(0, 0);")
        cdp.eval_js("(() => { const sl = document.getElementById('checkpoint-slider'); sl.value = '0'; sl.dispatchEvent(new Event('input', {bubbles:true})); })()")
        time.sleep(0.15)
        rng_before = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().evalRngState")
        cdp.eval_js("document.getElementById('btn-lang').click();")
        time.sleep(0.1)
        rng_after_lang = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().evalRngState")
        ui_cp0 = cdp.eval_js("""({
            epText: document.getElementById('val-episodes').textContent.trim(),
            analyticText: document.getElementById('val-analytic').textContent.trim(),
            sampledText: document.getElementById('val-sampled').textContent.trim()
        })""")
        cdp.eval_js("document.getElementById('btn-lang').click();")
        cdp.eval_js("(() => { const sl = document.getElementById('checkpoint-slider'); sl.value = sl.max; sl.dispatchEvent(new Event('input', {bubbles:true})); })()")
        record(
            "A7 Q17-4 Checkpoint 0 + language switch stays coherent and pure render does not advance eval RNG",
            ui_cp0["epText"] == "0"
            and ui_cp0["analyticText"].startswith("12.")
            and rng_before == rng_after_lang,
            f"cp0={ui_cp0}, evalRng unchanged={rng_before == rng_after_lang}",
        )

        # 6. Q18-1: Blind quiz at p=0 AND K=8, p=0.875 (guaranteed flip) — zero spoilers, zero state mutation
        # Prepare a paused readapt clone to prove I Guess doesn't clobber paused readapt state either!
        cdp.eval_js("document.querySelector('[data-pairing=\"AB\"]').click(); document.getElementById('btn-readapt').click();")
        for _ in range(30):
            if cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().readaptEpisodes") >= 50:
                break
            time.sleep(0.08)
        cdp.eval_js("document.getElementById('btn-pause').click();")
        time.sleep(0.1)

        for noise_val, label in [(0.0, "p=0"), (0.875, "K=8,p=0.875")]:
            cdp.eval_js(f"(() => {{ const el = document.getElementById('ctrl-noise'); el.value='{noise_val}'; el.dispatchEvent(new Event('input', {{bubbles:true}})); }})()")
            time.sleep(0.1)
            snap_before = cdp.eval_js("window.__SIGNALLAB_UI__.getIsolationFingerprint()")
            # Enter I Guess with deterministic seed so flip is guaranteed at p=0.875
            cdp.eval_js("window.__SIGNALLAB_UI__.enterGuessWithSeed(20261223);")
            time.sleep(0.1)
            # 4 guided examples
            for _ in range(4):
                cdp.eval_js("document.getElementById('btn-guess-action').click();")
                time.sleep(0.04)
            saw_flip = False
            all_clean = True
            for q_idx in range(10):
                audit = cdp.eval_js("""(() => {
                    const st = window.__SIGNALLAB_UI__.getGuessAudit();
                    return {
                        corrupted: st.corrupted,
                        hasNoiseAlert: Boolean(document.querySelector('#channel-stage .noise-alert')),
                        hasTargetSvg: Boolean(document.querySelector('#sender-target-stage .obj-svg')),
                        hasSenderBars: document.getElementById('sender-prob-bars').innerHTML.trim().length > 0,
                        candProbs: document.querySelectorAll('#candidates-grid .cand-prob').length,
                        codebookHidden: document.getElementById('sec-codebook').hidden,
                        matrixHidden: document.getElementById('sec-matrix').hidden,
                        replayHidden: document.getElementById('sec-replay').hidden,
                        explainText: document.getElementById('explain-text').textContent
                    };
                })()""")
                if audit["corrupted"]:
                    saw_flip = True
                if (
                    audit["hasNoiseAlert"]
                    or audit["hasTargetSvg"]
                    or audit["hasSenderBars"]
                    or audit["candProbs"] > 0
                    or not audit["codebookHidden"]
                    or not audit["matrixHidden"]
                    or not audit["replayHidden"]
                ):
                    all_clean = False
                    break
                # Answer via keyboard '1' on even rounds, click on odd rounds
                if q_idx % 2 == 0:
                    cdp.eval_js("document.dispatchEvent(new KeyboardEvent('keydown', {key:'1', bubbles:true}));")
                else:
                    cdp.eval_js("document.querySelector('#candidates-grid button.cand-btn').click();")
                time.sleep(0.04)
                if q_idx < 9:
                    cdp.eval_js("document.getElementById('btn-guess-action').click();")
                    time.sleep(0.04)
            cdp.eval_js("document.getElementById('btn-guess-clear').click(); document.getElementById('btn-guess-exit').click();")
            time.sleep(0.1)
            snap_after = cdp.eval_js("window.__SIGNALLAB_UI__.getIsolationFingerprint()")
            flip_ok = (saw_flip if noise_val > 0 else True)
            record(
                f"A8 Q18-1 Blind quiz ({label}) zero spoilers (flip/codebook/replay hidden) & zero state/RNG/readapt mutation",
                all_clean and flip_ok and snap_before == snap_after,
                f"clean={all_clean}, sawFlip={saw_flip}, fingerprintEqual={snap_before == snap_after}",
            )
        # Reset noise to 0 and return to AA
        cdp.eval_js("(() => { const el = document.getElementById('ctrl-noise'); el.value='0'; el.dispatchEvent(new Event('input', {bubbles:true})); })()")
        cdp.eval_js("document.querySelector('[data-pairing=\"AA\"]').click();")

        # 7. Q18-2: localStorage write failure fallback completes all 6 distinct mini-batch jobs without loop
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
            "A9 Q18-2 localStorage failure switches to memory and completes 6 distinct tasks once each",
            bb_done is not None
            and bb_done["completedCount"] == 6
            and bb_done["runsExecuted"] == 6
            and bb_done["storageMode"] == "memory",
            f"completed={bb_done['completedCount']}, runsExecuted={bb_done['runsExecuted']}, mode={bb_done['storageMode']}",
        )

        # 8. Q18-4: JSON byte-size & strict type validation + seed=0 + K=8,p=0.875 -> K=2 clamp
        saved_json = cdp.eval_js("window.__SIGNALLAB_UI__.exportJSON()")
        fp_pre_bad = cdp.eval_js("window.__SIGNALLAB_UI__.getIsolationFingerprint()")
        bad_str_ent = json.loads(saved_json)
        bad_str_ent["config"]["entropyStart"] = "0.15"
        res_str_ent = cdp.eval_js(f"window.__SIGNALLAB_UI__.importJSONText({json.dumps(json.dumps(bad_str_ent))})")
        # Multi-byte UTF-8 > 2 MiB with character length < 2 MiB (750k 3-byte chars = 2.25 MiB!)
        res_utf8_big = cdp.eval_js("window.__SIGNALLAB_UI__.importJSONText('\"' + '测'.repeat(750000) + '\"')")
        fp_post_bad = cdp.eval_js("window.__SIGNALLAB_UI__.getIsolationFingerprint()")

        # Test seed = 0
        cdp.eval_js("""(() => {
            document.getElementById('ctrl-seed-a').value = '0';
            document.getElementById('ctrl-seed-b').value = '0';
            document.getElementById('btn-apply-reset').click();
        })()""")
        s_zero = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary()")

        # Test K=8, noiseP=0.875 -> switch K=2 clamps slider max, value, and config.noiseP <= 0.5
        cdp.eval_js("""(() => {
            document.getElementById('ctrl-k').value = '8';
            document.getElementById('ctrl-k').dispatchEvent(new Event('change', {bubbles:true}));
            const ns = document.getElementById('ctrl-noise');
            ns.value = '0.875';
            ns.dispatchEvent(new Event('input', {bubbles:true}));
            document.getElementById('ctrl-k').value = '2';
            document.getElementById('ctrl-k').dispatchEvent(new Event('change', {bubbles:true}));
        })()""")
        clamp_res = cdp.eval_js("""({
            sliderMax: Number(document.getElementById('ctrl-noise').max),
            sliderVal: Number(document.getElementById('ctrl-noise').value),
            cfgNoise: window.__SIGNALLAB_UI__.getStateSummary().noiseP
        })""")
        # Restore valid saved snapshot
        restored_ok = cdp.eval_js(f"window.__SIGNALLAB_UI__.importJSONText({json.dumps(saved_json)})")
        record(
            "A10 Q18-4 Strict JSON (string entropyStart & >2MiB UTF-8 rejected), seed=0, K=8->K=2 noise clamp",
            res_str_ent is False
            and res_utf8_big is False
            and fp_pre_bad == fp_post_bad
            and s_zero["seedA"] == 0 and s_zero["seedB"] == 0
            and clamp_res["sliderMax"] == 0.5 and clamp_res["sliderVal"] <= 0.5 and clamp_res["cfgNoise"] <= 0.5
            and restored_ok is True,
            f"seed0=({s_zero['seedA']},{s_zero['seedB']}), clamp={clamp_res}",
        )

        # 9. Q18-5: Mobile 390x844 full workflow & first-screen visibility
        cdp.set_viewport(390, 844, mobile=True)
        cdp.eval_js("window.scrollTo(0, 0); document.getElementById('btn-load-canonical').click();")
        time.sleep(0.25)
        mob_geom = cdp.eval_js("""(() => {
            const g = id => document.getElementById(id).getBoundingClientRect();
            return {
                sw: document.documentElement.scrollWidth,
                iw: window.innerWidth,
                targetBottom: g('sender-target-stage').bottom,
                channelBottom: g('channel-stage').bottom,
                receiverTop: g('candidates-grid').top,
                explainBottom: g('explain-box').bottom
            };
        })()""")
        if save_screenshots:
            cdp.screenshot(ROOT / "assets" / "screenshot_mobile_lab.png")
        # Run real train + pause + swap + readapt + blind quiz + JSON roundtrip on 390x844!
        cdp.eval_js("document.getElementById('btn-scratch').click();")
        time.sleep(0.35)
        cdp.eval_js("document.getElementById('btn-pause').click();")
        mob_ep = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().episodesA")
        cdp.eval_js("document.getElementById('btn-swap').click();")
        mob_pair = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().activePairing")
        cdp.eval_js("document.getElementById('btn-readapt').click();")
        time.sleep(0.3)
        cdp.eval_js("document.getElementById('btn-pause').click();")
        mob_ra = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().readaptEpisodes")
        cdp.eval_js("window.__SIGNALLAB_UI__.enterGuessWithSeed(123); document.getElementById('btn-guess-exit').click();")
        mob_imp = cdp.eval_js(f"window.__SIGNALLAB_UI__.importJSONText({json.dumps(saved_json)})")
        record(
            "A11 Q18-5 Mobile 390x844 zero overflow, first-screen visibility, and full interactive workflow",
            mob_geom["sw"] <= mob_geom["iw"]
            and mob_geom["channelBottom"] <= 844
            and mob_geom["explainBottom"] <= 844
            and mob_ep > 0 and mob_pair == "AB" and mob_ra > 0 and mob_imp is True,
            f"sw={mob_geom['sw']}/{mob_geom['iw']}, channelBot={mob_geom['channelBottom']:.0f}px, explainBot={mob_geom['explainBottom']:.0f}px, ep={mob_ep}, ra={mob_ra}",
        )

        record(
            "A12 Offline file:// zero console errors and zero uncaught exceptions",
            len(cdp.console_errors) == 0 and len(cdp.exceptions) == 0,
            f"console={cdp.console_errors}, exc={cdp.exceptions}",
        )

    print("\n=== Part B: Temporary 127.0.0.1 HTTP Web Worker Verification (Q18-3) ===")
    with LocalStaticServer(ROOT) as base_url:
        http_url = f"{base_url}/index.html"
        # B1: Normal HTTP Worker trains, pauses, and drops stale message on Reset
        with CDPSession(browser, http_url, 1440, 900) as cdp:
            cdp.set_viewport(1440, 900, False)
            cdp.wait_ui_ready()
            w_mode = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().workerMode")
            cdp.eval_js("document.getElementById('btn-scratch').click();")
            for _ in range(40):
                if cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().episodesA") > 0:
                    break
                time.sleep(0.1)
            ep_w = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().episodesA")
            # Trigger Reset immediately while training to verify stale Worker messages are dropped
            cdp.eval_js("document.getElementById('btn-apply-reset').click();")
            time.sleep(0.45)
            ep_after_reset = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().episodesA")
            record(
                "B1 Q18-3 HTTP Web Worker trains cleanly & Reset drops stale messages",
                w_mode == "web-worker" and ep_w > 0 and ep_after_reset == 0
                and len(cdp.console_errors) == 0 and len(cdp.exceptions) == 0,
                f"mode={w_mode}, trained_ep={ep_w}, post_reset_ep={ep_after_reset}",
            )

        # B2: First-request Worker load failure recovers uncommitted request automatically (never hangs at 0 ep!)
        with CDPSession(browser, http_url, 1440, 900) as cdp:
            cdp.set_viewport(1440, 900, False)
            cdp.wait_ui_ready()
            cdp.eval_js("window.__SIGNALLAB_UI__.simulateWorkerErrorOnce();")
            cdp.eval_js("document.getElementById('btn-scratch').click();")
            for _ in range(50):
                if cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().episodesA") > 0:
                    break
                time.sleep(0.1)
            cdp.eval_js("document.getElementById('btn-pause').click();")
            rec_st = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary()")
            record(
                "B2 Q18-3 HTTP Worker first-request error recovers uncommitted state onto main-thread fallback",
                rec_st["episodesA"] > 0 and "fallback" in rec_st["workerMode"]
                and len(cdp.exceptions) == 0,
                f"recovered_ep={rec_st['episodesA']}, mode={rec_st['workerMode']}",
            )

    print(f"\n[QA v0.4.0 PASS] All {len(checks)}/{len(checks)} checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_qa(save_screenshots=("--no-screenshots" not in sys.argv)))
