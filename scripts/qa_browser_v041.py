"""
SignalLab v0.4.1 Comprehensive Real-Browser QA & Regression Suite (Q24 + Q25 + Q17/Q18).

Covers BOTH offline `file://` AND temporary `127.0.0.1`-only HTTP static server (strictly closed in finally),
at BOTH Desktop `1440x900` AND Mobile `390x844` (with real CDP touch simulation, real browser file downloads,
real `<input type="file">` uploads, real Accessibility Tree audit, and real CDP network interception of Worker load failure).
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
        tmp_base = ROOT / ".tmp"
        tmp_base.mkdir(parents=True, exist_ok=True)
        self.tmp_dir = tempfile.mkdtemp(prefix="signallab_qa_v041_", dir=str(tmp_base))
        self.download_dir = Path(self.tmp_dir) / "downloads"
        self.download_dir.mkdir(parents=True, exist_ok=True)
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
        self.fail_worker_requests = False
        self.worker_requests_failed = 0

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
        self.call("DOM.enable")
        self.call("Accessibility.enable")
        self.call(
            "Browser.setDownloadBehavior",
            {"behavior": "allow", "downloadPath": str(self.download_dir)},
        )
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

    def _send_raw(self, payload: dict) -> None:
        self.ws.send(json.dumps(payload))

    def call(self, method: str, params: dict | None = None):
        self.seq += 1
        mid = self.seq
        payload = {"id": mid, "method": method}
        if params:
            payload["params"] = params
        self._send_raw(payload)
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
        elif m == "Fetch.requestPaused":
            req_id = p["requestId"]
            url = p.get("request", {}).get("url", "")
            self.seq += 1
            if self.fail_worker_requests and "train-worker.js" in url:
                self.worker_requests_failed += 1
                self._send_raw(
                    {
                        "id": self.seq,
                        "method": "Fetch.failRequest",
                        "params": {"requestId": req_id, "errorReason": "Failed"},
                    }
                )
            else:
                self._send_raw(
                    {
                        "id": self.seq,
                        "method": "Fetch.continueRequest",
                        "params": {"requestId": req_id},
                    }
                )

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
        self.call("Emulation.setTouchEmulationEnabled", {"enabled": mobile, "maxTouchPoints": 5 if mobile else 1})
        time.sleep(0.15)

    def upload_file(self, selector: str, file_path: Path):
        doc = self.call("DOM.getDocument", {"depth": -1})
        node = self.call("DOM.querySelector", {"nodeId": doc["root"]["nodeId"], "selector": selector})
        nid = node.get("nodeId")
        if not nid:
            raise RuntimeError(f"Element not found for file upload: {selector}")
        self.call("DOM.setFileInputFiles", {"nodeId": nid, "files": [str(file_path.resolve())]})
        time.sleep(0.25)

    def tap_selector(self, selector: str):
        self.eval_js(f"""(() => {{
            const el = document.querySelector({json.dumps(selector)});
            if (el) el.scrollIntoView({{behavior:'instant', block:'center'}});
        }})()""")
        time.sleep(0.05)
        rect = self.eval_js(f"""(() => {{
            const el = document.querySelector({json.dumps(selector)});
            if (!el) return null;
            const r = el.getBoundingClientRect();
            return {{ x: r.left + r.width / 2, y: r.top + r.height / 2, w: r.width, h: r.height }};
        }})()""")
        if not rect or rect["w"] <= 0 or rect["h"] <= 0:
            raise RuntimeError(f"Element not visible for touch tap: {selector}")
        x, y = float(rect["x"]), float(rect["y"])
        self.call("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": [{"x": x, "y": y}]})
        time.sleep(0.02)
        self.call("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
        time.sleep(0.08)

    def click_selector(self, selector: str, use_touch: bool = False):
        if use_touch:
            self.tap_selector(selector)
        else:
            ok = self.eval_js(f"""(() => {{
                const el = document.querySelector({json.dumps(selector)});
                if (!el) return false;
                el.click();
                return true;
            }})()""")
            if not ok:
                raise RuntimeError(f"Element not found for click: {selector}")
            time.sleep(0.05)

    def press_key(self, key: str):
        code_map = {
            "Escape": ("Escape", 27),
            " ": ("Space", 32),
            "Tab": ("Tab", 9),
            "1": ("Digit1", 49),
            "2": ("Digit2", 50),
        }
        code, vk = code_map.get(key, (f"Key{key.upper()}", ord(key[0])))
        self.call(
            "Input.dispatchKeyEvent",
            {"type": "keyDown", "key": key, "code": code, "windowsVirtualKeyCode": vk, "nativeVirtualKeyCode": vk},
        )
        self.call(
            "Input.dispatchKeyEvent",
            {"type": "keyUp", "key": key, "code": code, "windowsVirtualKeyCode": vk, "nativeVirtualKeyCode": vk},
        )
        time.sleep(0.05)

    def get_ax_tree_text(self) -> str:
        res = self.call("Accessibility.getFullAXTree")
        chunks = []
        for node in res.get("nodes", []):
            if node.get("ignored"):
                continue
            for field in ("name", "description", "value"):
                val = node.get(field, {}).get("value")
                if val:
                    chunks.append(str(val))
        return " | ".join(chunks)

    def wait_for_download(self, timeout: float = 8.0) -> Path:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            files = [p for p in self.download_dir.glob("*.json") if p.is_file() and p.stat().st_size > 0]
            if files:
                return sorted(files, key=lambda p: p.stat().st_mtime)[-1]
            time.sleep(0.1)
        raise RuntimeError(f"Timed out waiting for downloaded .json file in {self.download_dir}")

    def clear_downloads(self):
        for p in self.download_dir.glob("*.json"):
            if p.is_file():
                for _ in range(5):
                    try:
                        p.unlink()
                        break
                    except PermissionError:
                        time.sleep(0.05)

    def screenshot(self, out_path: Path):
        res = self.call("Page.captureScreenshot", {"format": "png"})
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(base64.b64decode(res["data"]))


def run_qa(save_screenshots: bool = True, continue_on_fail: bool = False) -> int:
    browser = find_browser()
    file_url = (ROOT / "index.html").as_uri()
    checks: list[tuple[str, bool, str]] = []

    def record(name: str, ok: bool, detail: str = ""):
        checks.append((name, ok, detail))
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
        if not ok and not continue_on_fail:
            raise AssertionError(f"QA failed: {name}: {detail}")

    print("=== Part A: Offline file:// Desktop 1440x900 & Mobile 390x844 (Q24 + Q25) ===")
    with CDPSession(browser, file_url, 1440, 900) as cdp:
        cdp.set_viewport(1440, 900, False)
        cdp.wait_ui_ready()

        # A1: Canonical snapshot + Q19 forgetting tab
        s0 = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary()")
        cdp.click_selector('#batch-tabs [data-tab="forgetting"]')
        fg_html = cdp.eval_js("document.getElementById('batch-panel-body').innerHTML")
        cdp.click_selector('#batch-tabs [data-tab="swap"]')
        record(
            "A1 Canonical snapshot & Q19 forgetting tab loaded via file://",
            s0["episodesA"] == 15000 and s0["K"] == 8 and s0["cross"]["AA"] > 0.99 and "forgetting_paired.svg" in fg_html,
            f"AA={s0['cross']['AA']*100:.2f}%, engine={s0['workerMode']}",
        )
        aa_orig = s0["cross"]["AA"]

        # A2: Q24/Q17 AB->readapt->BA & BA->readapt->AB actual policy identity + BA offline seed parity
        cdp.click_selector('[data-pairing="AB"]')
        if save_screenshots:
            cdp.screenshot(ROOT / "assets" / "screenshot_lab_swapped.png")
        cdp.eval_js("document.getElementById('ctrl-speed').value='fast'; document.getElementById('ctrl-speed').dispatchEvent(new Event('change'));")
        cdp.click_selector('#btn-readapt')
        for _ in range(50):
            if cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().readaptEpisodes") >= 200:
                break
            time.sleep(0.08)
        cdp.click_selector('#btn-pause')
        cdp.click_selector('[data-pairing="BA"]')
        ba_pol = cdp.eval_js("window.__SIGNALLAB_UI__.getActivePolicyDiagnostics()")
        cdp.click_selector('#btn-readapt')
        for _ in range(50):
            if cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().readaptEpisodes") >= 200:
                break
            time.sleep(0.08)
        cdp.click_selector('#btn-pause')
        ba_parity = cdp.eval_js("""(() => {
            const st = window.__SIGNALLAB_UI__.getStateSummary();
            const ra = JSON.parse(window.__SIGNALLAB_UI__.getIsolationFingerprint()).readapt;
            const diag = ra ? JSON.stringify({ ep: ra.episodes, rng: ra.trainRngState, s: ra.senderLogits, r: ra.receiverLogits }) : '';
            const SL = window.SignalLab;
            const snap = SL.importExperimentJSON(JSON.stringify(window.SIGNALLAB_DEMO_SNAPSHOT));
            const ref = SL.createReadaptState(snap.teamB.sender, snap.teamA.receiver, 2001 * 31 + 1001, 'BA', snap.config);
            SL.trainPairBatches(ref, st.readaptEpisodes / snap.config.batchSize, snap.config);
            const refFp = JSON.stringify({
                ep: ref.episodes, rng: ref.trainRng.getState(),
                s: ref.sender.logits, r: ref.receiver.logits
            });
            return { match: diag === refFp, ep: st.readaptEpisodes };
        })()""")
        cdp.click_selector('[data-pairing="AB"]')
        ab_pol = cdp.eval_js("window.__SIGNALLAB_UI__.getActivePolicyDiagnostics()")
        record(
            "A2 Q24 AB<->BA policy identity & BA exact weights+RNG match offline core",
            ba_pol["senderId"] == "S_B" and ba_pol["receiverId"] == "R_A" and ba_pol["senderMatchesFrozenB"] and ba_pol["receiverMatchesFrozenA"]
            and ba_parity["match"] is True
            and ab_pol["senderId"] == "S_A" and ab_pol["receiverId"] == "R_B" and ab_pol["senderMatchesFrozenA"] and ab_pol["receiverMatchesFrozenB"],
            f"BA weights+RNG exact match @ ep {ba_parity['ep']}",
        )

        # A3: Q24 Noise change during paused AND running re-adaptation clears old curve; K=8 p=0.875 is 12.5% at ALL 6 nodes
        cdp.click_selector('[data-pairing="AB"]')
        cdp.click_selector('#btn-readapt')
        for _ in range(50):
            if cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().readaptEpisodes") >= 200:
                break
            time.sleep(0.08)
        cdp.click_selector('#btn-pause')
        # Change noise to 0.875 while paused -> MUST reset readapt state!
        cdp.eval_js("(() => { const el = document.getElementById('ctrl-noise'); el.value='0.875'; el.dispatchEvent(new Event('input', {bubbles:true})); })()")
        after_noise_pause = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary()")
        cdp.click_selector('#btn-readapt')
        for _ in range(180):
            st = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary()")
            if not st["isReadapting"] and st["readaptEpisodes"] >= 5000:
                break
            time.sleep(0.08)
        noisy_res = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary()")
        req_nodes = [0, 50, 200, 1000, 2000, 5000]
        noisy_map = {h["episodes"]: h["analytical"] for h in noisy_res["readaptHistory"] if h["episodes"] in req_nodes}
        all_nodes_125 = (len(noisy_map) == 6) and all(abs(noisy_map[n] - 0.125) < 1e-12 for n in req_nodes)
        # Also test mid-run noise change (while actively running!) cancels and clears old curve
        cdp.eval_js("(() => { const el = document.getElementById('ctrl-noise'); el.value='0'; el.dispatchEvent(new Event('input', {bubbles:true})); })()")
        cdp.eval_js("document.getElementById('ctrl-speed').value='slow'; document.getElementById('ctrl-speed').dispatchEvent(new Event('change'));")
        cdp.click_selector('#btn-readapt')
        time.sleep(0.15)
        cdp.eval_js("(() => { const el = document.getElementById('ctrl-noise'); el.value='0.2'; el.dispatchEvent(new Event('input', {bubbles:true})); })()")
        time.sleep(0.35)
        after_mid_noise = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary()")
        # Restore p=0, speed=fast
        cdp.eval_js("(() => { const el = document.getElementById('ctrl-noise'); el.value='0'; el.dispatchEvent(new Event('input', {bubbles:true})); })()")
        cdp.eval_js("document.getElementById('ctrl-speed').value='fast'; document.getElementById('ctrl-speed').dispatchEvent(new Event('change'));")
        record(
            "A3 Q24 Noise change (paused & mid-run) clears old readapt curve; K=8 p=0.875 hits 12.5% at all 6 nodes",
            after_noise_pause["readaptEpisodes"] == 0
            and len(after_noise_pause["readaptHistory"]) == 0
            and all_nodes_125
            and after_mid_noise["isReadapting"] is False
            and after_mid_noise["readaptEpisodes"] == 0,
            f"p=0.875 nodes={noisy_map}, midRunCancelled={not after_mid_noise['isReadapting']}",
        )

        # A4: Q24 Non-divisible batchSize=30 clearly rejected (never hits 60/5010); compatible batchSize=50 hits all 6 nodes
        base_snap = json.loads(cdp.eval_js("window.__SIGNALLAB_UI__.exportJSON()"))
        snap_b30 = json.loads(json.dumps(base_snap))
        snap_b30["config"]["batchSize"] = 30
        snap_b30["teamA"]["batches"] = 500
        snap_b30["teamB"]["batches"] = 500
        snap_b30["checkpoints"] = []
        f_b30 = Path(cdp.tmp_dir) / "snap_b30.json"
        f_b30.write_text(json.dumps(snap_b30), encoding="utf-8")
        cdp.upload_file("#input-import-file", f_b30)
        cdp.click_selector('[data-pairing="AB"]')
        cdp.click_selector('#btn-readapt')
        time.sleep(0.25)
        st_b30 = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary()")
        toast_b30 = cdp.eval_js("document.getElementById('json-toast').textContent")

        snap_b50 = json.loads(json.dumps(base_snap))
        snap_b50["config"]["batchSize"] = 50
        snap_b50["teamA"]["batches"] = 300
        snap_b50["teamB"]["batches"] = 300
        snap_b50["checkpoints"] = []
        f_b50 = Path(cdp.tmp_dir) / "snap_b50.json"
        f_b50.write_text(json.dumps(snap_b50), encoding="utf-8")
        cdp.upload_file("#input-import-file", f_b50)
        cdp.click_selector('[data-pairing="AB"]')
        cdp.click_selector('#btn-readapt')
        for _ in range(180):
            st_b50 = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary()")
            if not st_b50["isReadapting"] and st_b50["readaptEpisodes"] >= 5000:
                break
            time.sleep(0.08)
        b50_eps = [h["episodes"] for h in st_b50["readaptHistory"]]
        cdp.click_selector('#btn-load-canonical')
        record(
            "A4 Q24 Incompatible batchSize=30 cleanly rejected; compatible batchSize=50 hits exact 0/50/200/1000/2000/5000",
            st_b30["isReadapting"] is False and st_b30["readaptEpisodes"] == 0 and len(st_b30["readaptHistory"]) == 0
            and len(toast_b30.strip()) > 0
            and all(n in b50_eps for n in req_nodes) and st_b50["readaptEpisodes"] == 5000,
            f"b30_ep={st_b30['readaptEpisodes']}, b50_final={st_b50['readaptEpisodes']}",
        )

        # A5: Q24 Speed invariance (fast vs slow->normal->pause->fast) matching exact weights + RNG + no overshoot
        cdp.click_selector('[data-pairing="AB"]')
        cdp.eval_js("document.getElementById('ctrl-speed').value='fast'; document.getElementById('ctrl-speed').dispatchEvent(new Event('change'));")
        cdp.click_selector('#btn-readapt')
        for _ in range(180):
            st_fast = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary()")
            if not st_fast["isReadapting"] and st_fast["readaptEpisodes"] >= 5000:
                break
            time.sleep(0.08)
        fp_fast = cdp.eval_js("JSON.stringify(JSON.parse(window.__SIGNALLAB_UI__.getIsolationFingerprint()).readapt)")
        # Re-click after 5000 -> must NOT overshoot
        cdp.click_selector('#btn-readapt')
        time.sleep(0.2)
        st_reclick = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary()")

        # Now run slow -> normal -> pause -> fast
        cdp.click_selector('[data-pairing="AA"]')
        cdp.click_selector('[data-pairing="AB"]')
        cdp.eval_js("document.getElementById('ctrl-speed').value='slow'; document.getElementById('ctrl-speed').dispatchEvent(new Event('change'));")
        cdp.click_selector('#btn-readapt')
        for _ in range(40):
            if cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().readaptEpisodes") >= 50:
                break
            time.sleep(0.08)
        cdp.eval_js("document.getElementById('ctrl-speed').value='normal'; document.getElementById('ctrl-speed').dispatchEvent(new Event('change'));")
        for _ in range(50):
            if cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().readaptEpisodes") >= 200:
                break
            time.sleep(0.08)
        cdp.click_selector('#btn-pause')
        cdp.eval_js("document.getElementById('ctrl-speed').value='fast'; document.getElementById('ctrl-speed').dispatchEvent(new Event('change'));")
        cdp.click_selector('#btn-readapt')
        for _ in range(180):
            st_mix = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary()")
            if not st_mix["isReadapting"] and st_mix["readaptEpisodes"] >= 5000:
                break
            time.sleep(0.08)
        fp_mix = cdp.eval_js("JSON.stringify(JSON.parse(window.__SIGNALLAB_UI__.getIsolationFingerprint()).readapt)")
        record(
            "A5 Q24 Slow->normal->pause->fast matches fast-only in exact weights & RNG state, zero overshoot",
            fp_fast == fp_mix and st_reclick["readaptEpisodes"] == 5000 and abs(st_mix["cross"]["AA"] - aa_orig) < 1e-12,
            f"exact weights+RNG fingerprint equal={fp_fast == fp_mix}, final ep={st_reclick['readaptEpisodes']}",
        )

        # A6: Q24 Checkpoint 0 -> Lang toggle -> Start & immediate Pause BEFORE first callback (unified state + no RNG drift)
        cdp.click_selector('[data-pairing="AA"]')
        cdp.eval_js("document.querySelectorAll('#symbol-selector .sym-chip')[2].click();")
        if save_screenshots:
            cdp.eval_js("document.getElementById('sec-codebook-title').scrollIntoView({behavior:'instant', block:'start'});")
            time.sleep(0.15)
            cdp.screenshot(ROOT / "assets" / "screenshot_codebook_inspector.png")
            cdp.eval_js("window.scrollTo(0, 0);")
        cdp.eval_js("(() => { const sl = document.getElementById('checkpoint-slider'); sl.value='0'; sl.dispatchEvent(new Event('input', {bubbles:true})); })()")
        rng_cp0 = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().evalRngState")
        sampled_cp0 = cdp.eval_js("document.getElementById('val-sampled').textContent.trim()")
        cdp.click_selector('#btn-lang')
        rng_after_lang = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().evalRngState")
        sampled_after_lang = cdp.eval_js("document.getElementById('val-sampled').textContent.trim()")
        # Start and IMMEDIATELY Pause before first async compute callback fires!
        immed = cdp.eval_js("""(() => {
            document.getElementById('btn-start').click();
            document.getElementById('btn-pause').click();
            return {
                ep: document.getElementById('val-episodes').textContent.trim(),
                analytic: document.getElementById('val-analytic').textContent.trim(),
                greedy: document.getElementById('val-greedy').textContent.trim(),
                sampled: document.getElementById('val-sampled').textContent.trim(),
                sliderVal: document.getElementById('checkpoint-slider').value,
                sliderMax: document.getElementById('checkpoint-slider').max,
                cpBadge: document.getElementById('cp-slider-val').textContent.trim()
            };
        })()""")
        cdp.click_selector('#btn-lang')  # Back to zh
        sampled_num = float(immed["sampled"].replace("%", ""))
        record(
            "A6 Q24 Checkpoint 0 -> lang -> Start+immediate Pause syncs sampled/analytic/ep & pure render keeps evalRng",
            rng_cp0 == rng_after_lang and sampled_cp0 == sampled_after_lang
            and immed["ep"] == "15000" and immed["analytic"].startswith("99.")
            and sampled_num > 90.0 and immed["sliderVal"] == immed["sliderMax"],
            f"post-start-pause={immed}, pureRenderRngStable={rng_cp0 == rng_after_lang}",
        )

        # A7: Q24 Meta-fault check (1-step stop caught cleanly)
        cdp.click_selector('[data-pairing="AB"]')
        cdp.eval_js("window.__SIGNALLAB_QA_FAULT_STOP_FIRST_STEP__ = true; document.getElementById('btn-readapt').click();")
        time.sleep(0.35)
        fault_st = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary()")
        cdp.eval_js("window.__SIGNALLAB_QA_FAULT_STOP_FIRST_STEP__ = false;")
        record(
            "A7 Q24 Meta-test: injected 1-step-stop fault caught cleanly",
            (not fault_st["isReadapting"]) and (fault_st["readaptEpisodes"] < 5000),
            f"Stopped at ep={fault_st['readaptEpisodes']} < 5000",
        )

        # A8: Q25 Strict Snapshot JSON Validation via REAL <input type="file"> Upload
        cdp.click_selector('[data-pairing="AA"]')
        fp_pre = cdp.eval_js("window.__SIGNALLAB_UI__.getIsolationFingerprint()")
        bad_cases = []
        # 1. Duplicate teamId (teamB.teamId = "A")
        b1 = json.loads(json.dumps(base_snap)); b1["teamB"]["teamId"] = "A"; bad_cases.append(("dup_teamId", json.dumps(b1)))
        # 2. Top-level seedA conflicts with teamA.seed
        b2 = json.loads(json.dumps(base_snap)); b2["seedA"] = 9999; bad_cases.append(("seed_conflict", json.dumps(b2)))
        # 3. Episodes contradicts batches * batchSize
        b3 = json.loads(json.dumps(base_snap)); b3["teamA"]["batches"] = 400; bad_cases.append(("ep_batch_mismatch", json.dumps(b3)))
        # 4. String entropyStart
        b4 = json.loads(json.dumps(base_snap)); b4["config"]["entropyStart"] = "0.15"; bad_cases.append(("str_entropy", json.dumps(b4)))
        # 5. Oversize UTF-8 > 2 MiB
        bad_cases.append(("oversize_utf8", '"' + "测" * 750000 + '"'))

        all_bad_rejected = True
        for bname, btxt in bad_cases:
            bf = Path(cdp.tmp_dir) / f"bad_{bname}.json"
            bf.write_text(btxt, encoding="utf-8")
            cdp.upload_file("#input-import-file", bf)
            toast_cls = cdp.eval_js("document.getElementById('json-toast').className")
            if "toast-err" not in toast_cls or cdp.eval_js("window.__SIGNALLAB_UI__.getIsolationFingerprint()") != fp_pre:
                all_bad_rejected = False
                break

        # Test legal seed=0 and K=8,p=0.875 -> K=2 noise clamp
        cdp.eval_js("document.getElementById('ctrl-seed-a').value='0'; document.getElementById('ctrl-seed-b').value='0'; document.getElementById('btn-apply-reset').click();")
        s_zero = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary()")
        cdp.eval_js("""(() => {
            document.getElementById('ctrl-k').value='8'; document.getElementById('ctrl-k').dispatchEvent(new Event('change', {bubbles:true}));
            const ns = document.getElementById('ctrl-noise'); ns.value='0.875'; ns.dispatchEvent(new Event('input', {bubbles:true}));
            document.getElementById('ctrl-k').value='2'; document.getElementById('ctrl-k').dispatchEvent(new Event('change', {bubbles:true}));
        })()""")
        clamp = cdp.eval_js("({max: Number(document.getElementById('ctrl-noise').max), val: Number(document.getElementById('ctrl-noise').value), cfg: window.__SIGNALLAB_UI__.getStateSummary().noiseP})")
        cdp.click_selector('#btn-load-canonical')
        record(
            "A8 Q25 Strict file-upload rejection (dup teamId, seed/batch conflict, str entropy, >2MiB) + seed=0 + K->noise clamp",
            all_bad_rejected and s_zero["seedA"] == 0 and s_zero["seedB"] == 0 and clamp["max"] == 0.5 and clamp["cfg"] <= 0.5,
            f"all5Rejected={all_bad_rejected}, seed0=({s_zero['seedA']},{s_zero['seedB']}), clamp={clamp}",
        )

        # A9: Q25 Desktop 1440x900 Real File Download -> Reset -> Real Upload + 10-Round Blind Quiz (p=0 & 0.875) + Help Modal Key Guard (ZH & EN) + AXTree
        cdp.clear_downloads()
        pol_fp_expr = "(() => { const x = JSON.parse(window.__SIGNALLAB_UI__.getIsolationFingerprint()); return JSON.stringify({seedA:x.seedA,seedB:x.seedB,config:x.config,teamA:x.teamA,teamB:x.teamB}); })()"
        fp_before_dl = cdp.eval_js(pol_fp_expr)
        cdp.click_selector('#btn-export-json')
        dl_path = cdp.wait_for_download()
        cdp.click_selector('#btn-apply-reset')
        assert cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().episodesA") == 0
        cdp.upload_file("#input-import-file", dl_path)
        fp_after_ul = cdp.eval_js(pol_fp_expr)
        dl_roundtrip_ok = (fp_before_dl == fp_after_ul)

        # Prepare a paused readapt clone before blind quiz to verify full isolation
        cdp.click_selector('[data-pairing="AB"]')
        cdp.click_selector('#btn-readapt')
        for _ in range(30):
            if cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().readaptEpisodes") >= 50:
                break
            time.sleep(0.08)
        cdp.click_selector('#btn-pause')

        quiz_checks_ok = True
        saw_flip_high = False
        modal_guard_ok = True

        for noise_val, lang_target in [(0.0, "zh"), (0.875, "en")]:
            cur_lang = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().lang")
            if cur_lang != lang_target:
                cdp.click_selector('#btn-lang')
            cdp.eval_js(f"(() => {{ const el = document.getElementById('ctrl-noise'); el.value='{noise_val}'; el.dispatchEvent(new Event('input', {{bubbles:true}})); }})()")
            cdp.click_selector('[data-pairing="AB"]')
            cdp.click_selector('#btn-readapt')
            for _ in range(30):
                if cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().readaptEpisodes") >= 50:
                    break
                time.sleep(0.08)
            cdp.click_selector('#btn-pause')
            fp_q0 = cdp.eval_js("window.__SIGNALLAB_UI__.getIsolationFingerprint()")
            cdp.eval_js("window.__SIGNALLAB_UI__.enterGuessWithSeed(20261224);")
            for _ in range(4):
                cdp.click_selector('#btn-guess-action')

            for q_idx in range(10):
                audit = cdp.eval_js("""(() => {
                    const st = window.__SIGNALLAB_UI__.getGuessAudit();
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
                        controlsHidden: document.getElementById('sec-controls').hidden
                    };
                })()""")
                if noise_val > 0 and audit["corrupted"]:
                    saw_flip_high = True
                if (
                    audit["hasNoiseAlert"] or audit["hasTargetSvg"] or audit["hasSenderBars"] or audit["candProbs"] > 0
                    or not (audit["codebookHidden"] and audit["matrixHidden"] and audit["replayHidden"] and audit["controlsHidden"])
                ):
                    quiz_checks_ok = False
                    break

                # On round 0 of each language, audit real AXTree + Help Modal keyboard isolation!
                if q_idx == 0:
                    ax_txt = cdp.get_ax_tree_text()
                    if "噪声干扰" in ax_txt or "flipped symbol" in ax_txt:
                        quiz_checks_ok = False
                        break
                    # Open Help Modal -> press '1' and ' ' -> MUST NOT submit answer or start training -> Esc restores focus!
                    cdp.click_selector('#btn-help')
                    cdp.press_key("1")
                    cdp.press_key(" ")
                    mid_modal = cdp.eval_js("""({
                        modalOpen: !document.getElementById('help-modal').hidden,
                        answered: window.__SIGNALLAB_UI__.getGuessAudit().answered,
                        training: window.__SIGNALLAB_UI__.getStateSummary().isTraining
                    })""")
                    cdp.press_key("Escape")
                    post_modal = cdp.eval_js("""({
                        modalClosed: document.getElementById('help-modal').hidden,
                        activeId: document.activeElement ? document.activeElement.id : ''
                    })""")
                    if not (mid_modal["modalOpen"] and not mid_modal["answered"] and not mid_modal["training"]
                            and post_modal["modalClosed"] and post_modal["activeId"] == "btn-help"):
                        modal_guard_ok = False
                        break

                if q_idx % 2 == 0:
                    cdp.press_key("1")
                else:
                    cdp.click_selector('#candidates-grid button.cand-btn')
                if q_idx < 9:
                    cdp.click_selector('#btn-guess-action')

            done_st = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary()")
            if done_st["guessPhase"] != "done":
                quiz_checks_ok = False
            cdp.click_selector('#btn-guess-clear')
            cdp.click_selector('#btn-guess-exit')
            if cdp.eval_js("window.__SIGNALLAB_UI__.getIsolationFingerprint()") != fp_q0:
                quiz_checks_ok = False

        # Restore zh, p=0, AA
        if cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().lang") != "zh":
            cdp.click_selector('#btn-lang')
        cdp.eval_js("(() => { const el = document.getElementById('ctrl-noise'); el.value='0'; el.dispatchEvent(new Event('input', {bubbles:true})); })()")
        cdp.click_selector('[data-pairing="AA"]')
        record(
            "A9 Q25 Desktop real download/upload + 10-round blind quiz (p=0 & 0.875 flip) + AXTree + Help modal key guard (ZH/EN)",
            dl_roundtrip_ok and quiz_checks_ok and saw_flip_high and modal_guard_ok,
            f"dlRoundtrip={dl_roundtrip_ok}, quizClean={quiz_checks_ok}, sawFlip={saw_flip_high}, modalKeyGuard={modal_guard_ok}",
        )

        # A10: localStorage QuotaExceededError fallback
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
            "A10 Q18-2 localStorage failure switches to memory and completes 6 distinct tasks once each",
            bb_done is not None and bb_done["completedCount"] == 6 and bb_done["runsExecuted"] == 6 and bb_done["storageMode"] == "memory",
            f"completed={bb_done['completedCount']}, runsExecuted={bb_done['runsExecuted']}, mode={bb_done['storageMode']}",
        )

        # A10b: Verify Q19 Forgetting & Q27 2x2 Factorial tabs render SVG charts & measured gradient table cleanly
        cdp.eval_js("document.querySelector('#batch-tabs [data-tab=\"forgetting\"]').click();")
        fg_tab_html = cdp.eval_js("document.getElementById('batch-panel-body').innerHTML")
        cdp.eval_js("document.querySelector('#batch-tabs [data-tab=\"factorial\"]').click();")
        ff_tab_html = cdp.eval_js("document.getElementById('batch-panel-body').innerHTML")
        record(
            "A10b Q19 & Q27 batch tabs render paired forgetting and 2x2 factorial charts + measured gradient norms",
            "forgetting_paired.svg" in fg_tab_html and "20/20" in fg_tab_html
            and "forgetting_factorial.svg" in ff_tab_html and "||g_rew||" in ff_tab_html,
            f"has009={'forgetting_paired.svg' in fg_tab_html}, has010={'forgetting_factorial.svg' in ff_tab_html}, hasGrad={'||g_rew||' in ff_tab_html}",
        )

        # A11: Q25 Mobile 390x844 REAL TOUCH full workflow (train/pause/swap/readapt/4+10 blind quiz/real download+reset+upload)
        cdp.set_viewport(390, 844, mobile=True)
        cdp.click_selector('#btn-load-canonical', use_touch=True)
        cdp.eval_js("window.scrollTo(0, 0);")
        time.sleep(0.2)
        mob_geom = cdp.eval_js("""(() => {
            const g = id => document.getElementById(id).getBoundingClientRect();
            return {
                sw: document.documentElement.scrollWidth,
                iw: window.innerWidth,
                channelBottom: g('channel-stage').bottom,
                explainBottom: g('explain-box').bottom
            };
        })()""")
        if save_screenshots:
            cdp.eval_js("window.scrollTo(0, 0);")
            time.sleep(0.1)
            cdp.screenshot(ROOT / "assets" / "screenshot_mobile_lab.png")

        # Real mobile download -> train scratch -> pause -> swap -> readapt -> pause -> 4+10 touch blind quiz -> upload restore
        cdp.clear_downloads()
        mob_fp0 = cdp.eval_js(pol_fp_expr)
        cdp.click_selector('#btn-export-json', use_touch=True)
        mob_dl = cdp.wait_for_download()

        cdp.click_selector('#btn-scratch', use_touch=True)
        for _ in range(30):
            st_m = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary()")
            if st_m["episodesA"] > 0 and st_m["episodesA"] < 15000:
                break
            time.sleep(0.08)
        cdp.click_selector('#btn-pause', use_touch=True)
        mob_ep = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().episodesA")
        cdp.click_selector('#btn-swap', use_touch=True)
        mob_pair = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().activePairing")
        cdp.click_selector('#btn-readapt', use_touch=True)
        for _ in range(30):
            if cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().readaptEpisodes") > 0:
                break
            time.sleep(0.08)
        cdp.click_selector('#btn-pause', use_touch=True)
        mob_ra = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().readaptEpisodes")

        # Full 4 examples + 10 blind quiz rounds via real touch taps on mobile!
        mob_pre_q = cdp.eval_js("window.__SIGNALLAB_UI__.getIsolationFingerprint()")
        cdp.click_selector('#btn-guess', use_touch=True)
        for _ in range(4):
            cdp.click_selector('#btn-guess-action', use_touch=True)
        for q_idx in range(10):
            cdp.click_selector('#candidates-grid button.cand-btn', use_touch=True)
            if q_idx < 9:
                cdp.click_selector('#btn-guess-action', use_touch=True)
        mob_q_done = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary()")
        cdp.click_selector('#btn-guess-clear', use_touch=True)
        cdp.click_selector('#btn-guess-exit', use_touch=True)
        mob_post_q = cdp.eval_js("window.__SIGNALLAB_UI__.getIsolationFingerprint()")

        # Real <input type="file"> upload on mobile restores exact pre-scratch canonical snapshot
        cdp.upload_file("#input-import-file", mob_dl)
        mob_fp_restored = cdp.eval_js(pol_fp_expr)

        record(
            "A11 Q25 Mobile 390x844 touch workflow: first-screen fit, train/swap/readapt, 4+10 blind quiz, real download/upload",
            mob_geom["sw"] <= mob_geom["iw"] and mob_geom["explainBottom"] <= 844
            and mob_ep > 0 and mob_pair == "AB" and mob_ra > 0
            and mob_q_done["guessPhase"] == "done" and mob_pre_q == mob_post_q
            and mob_fp0 == mob_fp_restored,
            f"sw={mob_geom['sw']}/{mob_geom['iw']}, explainBot={mob_geom['explainBottom']:.0f}px, ep={mob_ep}, ra={mob_ra}, quizScore={mob_q_done['guessScore']}/10, fileRestored={mob_fp0 == mob_fp_restored}",
        )

        record(
            "A12 Offline file:// zero console errors and zero uncaught exceptions",
            len(cdp.console_errors) == 0 and len(cdp.exceptions) == 0,
            f"console={cdp.console_errors}, exc={cdp.exceptions}",
        )

    print("\n=== Part B: Temporary 127.0.0.1 HTTP Web Worker Verification (Q24 + Q25) ===")
    with LocalStaticServer(ROOT) as base_url:
        http_url = f"{base_url}/index.html"
        # B1: Normal HTTP Worker trains, mid-run noise change & Reset drop late messages
        with CDPSession(browser, http_url, 1440, 900) as cdp:
            cdp.set_viewport(1440, 900, False)
            cdp.wait_ui_ready()
            w_mode = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().workerMode")
            cdp.click_selector('#btn-scratch')
            for _ in range(40):
                if cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().episodesA") > 0:
                    break
                time.sleep(0.1)
            ep_w = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().episodesA")
            # Trigger Reset immediately while Worker is running -> stale messages dropped
            cdp.click_selector('#btn-apply-reset')
            time.sleep(0.45)
            ep_after_reset = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().episodesA")
            # Mid-run noise change on HTTP Worker readapt -> cancels cleanly & drops late messages
            cdp.click_selector('#btn-load-canonical')
            cdp.click_selector('[data-pairing="AB"]')
            cdp.click_selector('#btn-readapt')
            time.sleep(0.12)
            cdp.eval_js("(() => { const el = document.getElementById('ctrl-noise'); el.value='0.5'; el.dispatchEvent(new Event('input', {bubbles:true})); })()")
            time.sleep(0.4)
            st_late = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary()")
            record(
                "B1 Q24/Q25 HTTP Web Worker trains cleanly; Reset & mid-run noise change drop stale messages",
                w_mode == "web-worker" and ep_w > 0 and ep_after_reset == 0
                and st_late["isReadapting"] is False and st_late["readaptEpisodes"] == 0
                and len(cdp.console_errors) == 0 and len(cdp.exceptions) == 0,
                f"mode={w_mode}, trained_ep={ep_w}, post_reset_ep={ep_after_reset}, post_noise_ra={st_late['readaptEpisodes']}",
            )

        # B2: REAL network-intercepted HTTP Worker first-load failure (CDP Fetch.failRequest on train-worker.js!)
        with CDPSession(browser, "about:blank", 1440, 900) as cdp:
            cdp.set_viewport(1440, 900, False)
            cdp.fail_worker_requests = True
            cdp.call("Fetch.enable", {"patterns": [{"urlPattern": "*train-worker.js"}]})
            cdp.call("Page.navigate", {"url": http_url})
            cdp.wait_ui_ready()
            cdp.click_selector('#btn-scratch')
            for _ in range(60):
                if cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().episodesA") >= 200:
                    break
                time.sleep(0.1)
            cdp.click_selector('#btn-pause')
            rec_st = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary()")
            record(
                "B2 Q25 REAL intercepted Worker script-load failure recovers onto main-thread fallback (>=200 ep)",
                cdp.worker_requests_failed >= 1 and rec_st["episodesA"] >= 200 and "fallback" in rec_st["workerMode"]
                and len(cdp.exceptions) == 0,
                f"intercepted={cdp.worker_requests_failed}, recovered_ep={rec_st['episodesA']}, mode={rec_st['workerMode']}",
            )

    failed = [c for c in checks if not c[1]]
    if failed:
        print(f"\n[QA v0.4.1 FAIL] {len(checks) - len(failed)}/{len(checks)} passed, {len(failed)} failed!")
        return 1
    print(f"\n[QA v0.4.1 PASS] All {len(checks)}/{len(checks)} checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(
        run_qa(
            save_screenshots=("--no-screenshots" not in sys.argv),
            continue_on_fail=("--red-probe" in sys.argv),
        )
    )
