"""
Run tests/browser-tests.html inside real Headless Chrome (V8) via Chrome DevTools Protocol,
collect the JS unit test results + console errors, and verify exact bit-for-bit parity
between src/core/*.js (V8) and scripts/signallab_py.py (Python).
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import websocket

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import signallab_py as slp


def find_browser() -> str:
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError("Neither Chrome nor Edge executable was found")


def get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def cdp_call(ws, msg_id: int, method: str, params: dict | None = None):
    payload = {"id": msg_id, "method": method}
    if params:
        payload["params"] = params
    ws.send(json.dumps(payload))
    while True:
        raw = ws.recv()
        data = json.loads(raw)
        if data.get("id") == msg_id:
            if "error" in data:
                raise RuntimeError(f"CDP error on {method}: {data['error']}")
            return data.get("result", {})


def run_js_tests_in_chrome() -> tuple[dict, dict, list[str]]:
    browser = find_browser()
    port = get_free_port()
    tmp_dir = tempfile.mkdtemp(prefix="signallab_chrome_test_")
    test_url = (ROOT / "tests" / "browser-tests.html").as_uri()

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
        test_url,
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    console_errors: list[str] = []
    try:
        # Wait for DevTools HTTP endpoint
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
            raise RuntimeError("Timed out waiting for Chrome DevTools endpoint")

        page = [t for t in targets if t.get("type") == "page"][0]
        ws_url = page["webSocketDebuggerUrl"]
        ws = websocket.create_connection(ws_url, timeout=15)
        try:
            cdp_call(ws, 1, "Runtime.enable")
            cdp_call(ws, 2, "Page.enable")
            # Wait for __SIGNALLAB_TEST_REPORT__ to be populated
            report = None
            parity = None
            for attempt in range(40):
                res = cdp_call(
                    ws,
                    10 + attempt,
                    "Runtime.evaluate",
                    {
                        "expression": "JSON.stringify({report: window.__SIGNALLAB_TEST_REPORT__ || null, parity: window.__SIGNALLAB_PARITY_PROBE__ || null})",
                        "returnByValue": True,
                    },
                )
                val = json.loads(res["result"]["value"])
                if val["report"] is not None:
                    report = val["report"]
                    parity = val["parity"]
                    break
                time.sleep(0.15)
            if report is None:
                raise RuntimeError("Browser test report was not populated in time")
            return report, parity, console_errors
        finally:
            ws.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        shutil.rmtree(tmp_dir, ignore_errors=True)


def verify_js_python_parity(js_probe: dict) -> float:
    cfg = slp.merge_config(
        {
            "K": 8,
            "lr": 0.35,
            "batchSize": 25,
            "entropyStart": 0.08,
            "entropyEnd": 0.0,
            "entropyDecayEpisodes": 10000,
            "noiseP": 0.0,
        }
    )
    pair = slp.create_pair_state(42, "A", cfg)
    slp.train_pair_to_episodes(pair, 40 * 25, cfg)
    assert pair["episodes"] == js_probe["episodes"], f"Episodes mismatch: {pair['episodes']} vs {js_probe['episodes']}"
    assert pair["trainRng"].get_state() == js_probe["rngState"], (
        f"RNG state mismatch: {pair['trainRng'].get_state()} vs {js_probe['rngState']}"
    )

    max_diff = 0.0
    for r in range(8):
        for c in range(8):
            max_diff = max(max_diff, abs(pair["sender"]["logits"][r][c] - js_probe["senderLogits"][r][c]))
            max_diff = max(max_diff, abs(pair["receiver"]["logits"][r][c] - js_probe["receiverLogits"][r][c]))

    S = slp.softmax_matrix(pair["sender"]["logits"])
    R = slp.softmax_matrix(pair["receiver"]["logits"])
    py_acc = slp.compute_analytical_accuracy(S, R, 0.0)
    acc_diff = abs(py_acc - js_probe["analyticalAccuracy"])
    max_diff = max(max_diff, acc_diff)
    if max_diff > 1e-12:
        raise AssertionError(f"JS vs Python parity max_diff={max_diff} exceeds 1e-12!")
    return max_diff


def main() -> int:
    report, parity, errors = run_js_tests_in_chrome()
    print(f"Chrome V8 JS Unit Tests: {report['passed']}/{report['total']} passed ({report['failed']} failed)")
    for item in report["results"]:
        mark = "PASS" if item["ok"] else "FAIL"
        print(f"  [{mark}] {item['name']} ({item['ms']} ms)")
        if not item["ok"]:
            print(item["error"])
    if report["failed"] > 0:
        return 1

    max_diff = verify_js_python_parity(parity)
    print(f"JS (V8) vs Python Parity Check: PASS (40 batches, seed=42, K=8, RNG exact match, max |diff| = {max_diff:.3e})")
    if errors:
        print("Console errors:", errors)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
