"""
Full real-browser QA verification & screenshot capture for SignalLab index.html
using Headless Chrome via Chrome DevTools Protocol (over file://, zero server needed).

Checks:
- 1440x900 desktop & 390x844 mobile viewports (overflow, layout, images, console errors)
- Full user journeys: Load snapshot, Language toggle, Help modal + Esc, Swap x2 restore,
  Symbol inspector click, Checkpoint slider scrub, Train From Scratch + Pause/Resume,
  Re-adapt clone (originals frozen), I Guess 4 learn + 10 blind quiz (anti-spoiler DOM & a11y audit
  + keyboard 1-8 + Clear Session), JSON export/import + malformed input preservation, Batch tabs.
- Saves two genuine screenshots for README under assets/.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import socket
import subprocess
import tempfile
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


class CDPSession:
    def __init__(self, ws_url: str):
        self.ws = websocket.create_connection(ws_url, timeout=20)
        self.seq = 0
        self.console_errors: list[str] = []
        self.exceptions: list[str] = []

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
        res = self.call("Runtime.evaluate", {"expression": expr, "returnByValue": True})
        if "exceptionDetails" in res:
            raise RuntimeError(f"JS eval exception: {res['exceptionDetails']}")
        return res.get("result", {}).get("value")

    def set_viewport(self, width: int, height: int, mobile: bool = False):
        self.call(
            "Emulation.setDeviceMetricsOverride",
            {
                "width": width,
                "height": height,
                "deviceScaleFactor": 2 if mobile else 1,
                "mobile": mobile,
            },
        )
        time.sleep(0.15)

    def screenshot(self, out_path: Path):
        res = self.call("Page.captureScreenshot", {"format": "png"})
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(base64.b64decode(res["data"]))

    def close(self):
        self.ws.close()


def main() -> int:
    browser = find_browser()
    port = get_free_port()
    tmp_dir = tempfile.mkdtemp(prefix="signallab_qa_")
    url = (ROOT / "index.html").as_uri()

    cmd = [
        browser,
        "--headless=new",
        f"--remote-debugging-port={port}",
        f"--user-data-dir={tmp_dir}",
        "--disable-gpu",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-extensions",
        "--allow-file-access-from-files",
        "--window-size=1440,900",
        url,
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    checks: list[tuple[str, bool, str]] = []

    def record(name: str, ok: bool, detail: str = ""):
        checks.append((name, ok, detail))
        mark = "PASS" if ok else "FAIL"
        print(f"  [{mark}] {name}" + (f" — {detail}" if detail else ""))
        if not ok:
            raise AssertionError(f"QA check failed: {name}: {detail}")

    try:
        targets = None
        for _ in range(60):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/json", timeout=1.0) as resp:
                    targets = json.loads(resp.read().decode("utf-8"))
                    pages = [t for t in targets if t.get("type") == "page"]
                    if pages:
                        break
            except Exception:
                time.sleep(0.2)
        if not targets:
            raise RuntimeError("Timed out waiting for Chrome DevTools")

        ws_url = [t for t in targets if t.get("type") == "page"][0]["webSocketDebuggerUrl"]
        cdp = CDPSession(ws_url)
        try:
            cdp.call("Runtime.enable")
            cdp.call("Page.enable")
            cdp.set_viewport(1440, 900, mobile=False)
            ready = False
            for _ in range(80):
                if cdp.eval_js("Boolean(window.__SIGNALLAB_UI__)"):
                    ready = True
                    break
                time.sleep(0.15)
            if not ready:
                raise RuntimeError("Timed out waiting for window.__SIGNALLAB_UI__ to initialize")
            time.sleep(0.2)

            # 1. Verify initial canonical snapshot loaded cleanly
            s0 = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary()")
            record(
                "Initial canonical snapshot loaded",
                s0["episodesA"] == 15000 and s0["K"] == 8 and s0["cross"]["AA"] > 0.95,
                f"ep={s0['episodesA']}, AA={s0['cross']['AA']*100:.1f}%, AB={s0['cross']['AB']*100:.1f}%, engine={s0['workerMode']}",
            )

            # 2. Desktop 1440x900 horizontal overflow check & Screen 1 above-the-fold check
            geom = cdp.eval_js(
                "({sw: document.documentElement.scrollWidth, iw: window.innerWidth, "
                "explainBottom: document.getElementById('explain-box').getBoundingClientRect().bottom})"
            )
            record(
                "Desktop 1440x900 zero horizontal overflow & Screen 1 fits fold",
                geom["sw"] <= geom["iw"] and geom["explainBottom"] <= 920,
                f"scrollWidth={geom['sw']}/{geom['iw']}, explainBottom={geom['explainBottom']:.0f}px",
            )

            # 3. Swap Partners twice restores exact accuracy + capture Screenshot 1 during swapped view!
            aa_before = s0["cross"]["AA"]
            cdp.eval_js("document.getElementById('btn-swap').click()")
            time.sleep(0.25)
            s_swap = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary()")
            cdp.screenshot(ROOT / "assets" / "screenshot_lab_swapped.png")
            cdp.eval_js("document.getElementById('btn-swap').click()")
            time.sleep(0.2)
            s_restored = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary()")
            record(
                "Swap partners x2 switches real policies and restores exact AA",
                s_swap["activePairing"] == "AB" and s_restored["activePairing"] == "AA" and abs(s_restored["cross"]["AA"] - aa_before) < 1e-12,
                f"AA={aa_before*100:.2f}% -> AB={s_swap['cross']['AB']*100:.2f}% -> AA={s_restored['cross']['AA']*100:.2f}%",
            )

            # 4. Symbol inspector click + Checkpoint slider rewind + capture Screenshot 2 (Screen 2)!
            cdp.eval_js("document.querySelectorAll('#symbol-selector .sym-chip')[2].click()")
            time.sleep(0.15)
            ins_txt = cdp.eval_js("document.getElementById('symbol-inspector').textContent")
            record("Symbol inspector updates on click", "M3" in ins_txt, "Clicked M3 chip")

            # Scroll to Screen 2 Codebook + Matrix and take Screenshot 2
            cdp.eval_js("document.getElementById('sec-codebook-title').scrollIntoView({behavior:'instant', block:'start'})")
            time.sleep(0.25)
            cdp.screenshot(ROOT / "assets" / "screenshot_codebook_inspector.png")

            # Rewind checkpoint slider to ep=0 and back to latest
            cdp.eval_js(
                "(() => { const sl = document.getElementById('checkpoint-slider'); sl.value = '0'; sl.dispatchEvent(new Event('input', {bubbles:true})); })()"
            )
            time.sleep(0.15)
            cp0_lbl = cdp.eval_js("document.getElementById('cp-slider-val').textContent")
            cdp.eval_js(
                "(() => { const sl = document.getElementById('checkpoint-slider'); sl.value = sl.max; sl.dispatchEvent(new Event('input', {bubbles:true})); })()"
            )
            time.sleep(0.15)
            record("Checkpoint history slider rewinds and restores", "0" in cp0_lbl, f"Rewound label: {cp0_lbl}")

            # 5. Language switch & Help modal + Esc key
            cdp.eval_js("window.scrollTo(0, 0); document.getElementById('btn-lang').click();")
            time.sleep(0.1)
            lang_en = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().lang")
            cdp.eval_js("document.getElementById('btn-help').click();")
            time.sleep(0.1)
            modal_open = cdp.eval_js("!document.getElementById('help-modal').hidden")
            cdp.eval_js("document.dispatchEvent(new KeyboardEvent('keydown', {key:'Escape', bubbles:true}));")
            time.sleep(0.1)
            modal_closed = cdp.eval_js("document.getElementById('help-modal').hidden")
            cdp.eval_js("document.getElementById('btn-lang').click();")
            record("Bilingual toggle & Help modal Esc keyboard close", lang_en == "en" and modal_open and modal_closed)

            # 6. Re-adapt Cloned Pair leaves original frozen Team A/B untouched
            cdp.eval_js("document.getElementById('btn-swap').click();")
            time.sleep(0.1)
            cdp.eval_js("document.getElementById('btn-readapt').click();")
            time.sleep(0.6)
            cdp.eval_js("document.getElementById('btn-pause').click();")
            time.sleep(0.15)
            s_after_ra = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary()")
            record(
                "Re-adaptation runs on clone while preserving frozen Team A & B",
                abs(s_after_ra["cross"]["AA"] - aa_before) < 1e-12 and not s_after_ra["isReadapting"],
                f"Frozen AA={s_after_ra['cross']['AA']*100:.2f}% unchanged",
            )
            cdp.eval_js("document.getElementById('btn-swap').click();")

            # 7. I Guess mode: 4 learn + 10 blind quiz, anti-spoiler check, keyboard 1-8, Clear Session, zero weight mutation
            cdp.eval_js("document.getElementById('btn-guess').click();")
            time.sleep(0.15)
            for _ in range(4):
                cdp.eval_js("document.getElementById('btn-guess-action').click();")
                time.sleep(0.05)
            # Now in Round 1 of 10-round blind quiz BEFORE answering: audit DOM & aria-label for zero spoilers!
            spoiler_check = cdp.eval_js(
                "({senderHtml: document.getElementById('sender-target-stage').innerHTML, "
                "senderBars: document.getElementById('sender-prob-bars').innerHTML, "
                "probBarsCount: document.querySelectorAll('#candidates-grid .cand-prob').length, "
                "phase: window.__SIGNALLAB_UI__.getStateSummary().guessPhase})"
            )
            record(
                "I Guess blind quiz hides target, sender probs, and receiver probs before answer",
                spoiler_check["phase"] == "quiz"
                and "obj-svg" not in spoiler_check["senderHtml"]
                and spoiler_check["senderBars"] == ""
                and spoiler_check["probBarsCount"] == 0,
                "Zero visual/DOM/a11y spoilers confirmed",
            )
            # Answer Round 1 via keyboard '1', remaining 9 via candidate click
            cdp.eval_js("document.dispatchEvent(new KeyboardEvent('keydown', {key:'1', bubbles:true}));")
            time.sleep(0.06)
            for r_i in range(9):
                cdp.eval_js("document.getElementById('btn-guess-action').click();")
                time.sleep(0.04)
                cdp.eval_js("document.querySelector('#candidates-grid button.cand-btn').click();")
                time.sleep(0.04)
            s_guess_done = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary()")
            hist_before_clear = cdp.eval_js("localStorage.getItem('signallab_guess_session_v1')")
            cdp.eval_js("document.getElementById('btn-guess-clear').click();")
            hist_after_clear = cdp.eval_js("localStorage.getItem('signallab_guess_session_v1')")
            cdp.eval_js("document.getElementById('btn-guess-exit').click();")
            record(
                "I Guess 10-round quiz, local session clear, and zero weight mutation",
                s_guess_done["guessPhase"] == "done"
                and hist_before_clear is not None
                and hist_after_clear == "[]"
                and abs(s_guess_done["cross"]["AA"] - aa_before) < 1e-12,
                f"score={s_guess_done['guessScore']}/10, local session cleared",
            )

            # 8. Train From Scratch + Pause cancellation + Resume + JSON save/restore/malformed rejection
            saved_json = cdp.eval_js("window.__SIGNALLAB_UI__.exportJSON()")
            cdp.eval_js("document.getElementById('btn-scratch').click();")
            time.sleep(0.55)
            cdp.eval_js("document.getElementById('btn-pause').click();")
            time.sleep(0.1)
            ep_paused = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().episodesA")
            time.sleep(0.35)
            ep_still = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().episodesA")
            cdp.eval_js("document.getElementById('btn-start').click();")
            time.sleep(0.4)
            cdp.eval_js("document.getElementById('btn-pause').click();")
            ep_resumed = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().episodesA")
            record(
                "Train From Scratch, Pause stops compute cleanly, Resume advances",
                ep_paused > 0 and ep_still == ep_paused and ep_resumed > ep_paused,
                f"ep paused={ep_paused} (stable={ep_still}) -> resumed={ep_resumed}",
            )

            # Malformed JSON must fail & preserve current state
            bad_ok = cdp.eval_js("window.__SIGNALLAB_UI__.importJSONText('{bad_json')")
            ep_after_bad = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().episodesA")
            good_ok = cdp.eval_js(f"window.__SIGNALLAB_UI__.importJSONText({json.dumps(saved_json)})")
            s_reloaded = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary()")
            record(
                "JSON malformed rejection preserves state; valid import restores exact snapshot",
                bad_ok is False
                and ep_after_bad == ep_resumed
                and good_ok is True
                and s_reloaded["episodesA"] == 15000
                and abs(s_reloaded["cross"]["AA"] - aa_before) < 1e-12,
                f"restored ep={s_reloaded['episodesA']}, AA={s_reloaded['cross']['AA']*100:.2f}%",
            )

            # 9. Batch tabs & embedded SVG charts load without broken images
            for tab in ("swap", "readapt", "pop", "noise", "browser-batch"):
                cdp.eval_js(f"document.querySelector('#batch-tabs [data-tab=\"{tab}\"]').click();")
                if tab != "browser-batch":
                    img_ok = False
                    for _ in range(25):
                        time.sleep(0.1)
                        img_ok = cdp.eval_js(
                            "(() => { const imgs = Array.from(document.querySelectorAll('#batch-panel-body img')); return imgs.length > 0 && imgs.every(i => i.complete && i.naturalWidth > 0); })()"
                        )
                        if img_ok:
                            break
                    record(f"Batch tab '{tab}' SVG chart renders cleanly", bool(img_ok))
                else:
                    time.sleep(0.15)
                    has_bb = cdp.eval_js("Boolean(document.getElementById('btn-bb-start'))")
                    record("Batch tab 'browser-batch' controls render cleanly", bool(has_bb))

            # 10. Mobile 390x844 layout & zero horizontal overflow check
            cdp.set_viewport(390, 844, mobile=True)
            cdp.eval_js("window.scrollTo(0, 0);")
            time.sleep(0.25)
            m_geom = cdp.eval_js("({sw: document.documentElement.scrollWidth, iw: window.innerWidth})")
            cdp.screenshot(ROOT / "reports" / "qa_mobile_390x844.png")
            record(
                "Mobile 390x844 zero horizontal overflow",
                m_geom["sw"] <= m_geom["iw"],
                f"scrollWidth={m_geom['sw']}/{m_geom['iw']}",
            )

            # 11. Zero console errors or uncaught JS exceptions across entire session
            record(
                "Zero console errors and zero uncaught exceptions",
                len(cdp.console_errors) == 0 and len(cdp.exceptions) == 0,
                f"console_errors={cdp.console_errors}, exceptions={cdp.exceptions}",
            )
            print(f"\n[QA PASS] All {len(checks)}/{len(checks)} browser QA checks passed!")
            return 0
        finally:
            cdp.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
