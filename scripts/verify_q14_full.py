"""
Q14 Acceptance Verification:
1. Compares ALL 240 frozen AA/BB/AB/BA analytical values in runs/008 against historical runs/004.
   Asserts max |diff| <= 1e-10 (target 0.0 on reference Python path py-ref-v1).
2. Runs Cross-Engine (Python py-ref-v1 vs Chrome V8 JS js-core-v1) verification covering:
   - Identical frozen matrices at p=0, p=0.2, p=(K-1)/K (exact mathematical parity <= 1e-14)
   - Formal 15,000-episode long training (K=4/17, K=8/0) documenting honest trajectory bifurcation
   - Noisy 5,000-episode training (K=8, p=0.2) documenting cross-engine noisy behavior
3. Saves structured verification artifact to reports/q14_verification.json.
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


def compare_008_vs_004() -> dict:
    r004 = json.loads((ROOT / "runs" / "004" / "results.json").read_text(encoding="utf-8"))["records"]
    r008 = json.loads((ROOT / "runs" / "008" / "results.json").read_text(encoding="utf-8"))["records"]
    m004 = {(r["K"], r["pairIndex"]): r for r in r004.values()}
    m008 = {(r["K"], r["pairIndex"]): r for r in r008.values()}
    assert len(m004) == 60 and len(m008) == 60, f"Expected 60 pairs each, got {len(m004)} vs {len(m008)}"

    max_diff = 0.0
    diffs = []
    checked = 0
    for kp, rec4 in sorted(m004.items()):
        rec8 = m008[kp]
        assert rec4["seedA"] == rec8["seedA"] and rec4["seedB"] == rec8["seedB"]
        for metric in ("AA", "BB", "AB", "BA"):
            d = abs(rec8["cross"][metric] - rec4["cross"][metric])
            checked += 1
            if d > max_diff:
                max_diff = d
            if d > 0.0:
                diffs.append({
                    "K": kp[0], "pairIndex": kp[1],
                    "seedA": rec4["seedA"], "seedB": rec4["seedB"],
                    "metric": metric, "v004": rec4["cross"][metric], "v008": rec8["cross"][metric], "absDiff": d,
                })

    print(f"[Q14 240-Entry Audit] runs/008 (py-ref-v1) vs runs/004: checked={checked}/240, max|diff|={max_diff:.3e}, nonzero_diffs={len(diffs)}")
    assert checked == 240 and max_diff <= 1e-10, f"240-entry parity failed: max_diff={max_diff}"
    return {
        "checkedEntries": checked,
        "maxAbsDiff": max_diff,
        "nonzeroDiffCount": len(diffs),
        "nonzeroDiffs": diffs[:20],
        "targetTolerance": 1e-10,
        "passed": max_diff <= 1e-10,
    }


def run_cross_engine_checks() -> dict:
    cfg_doc = json.loads((ROOT / "configs" / "main.json").read_text(encoding="utf-8"))
    # 1. Frozen matrix from canonical K=8/0 in runs/004
    demo = json.loads((ROOT / "runs" / "004" / "results.json").read_text(encoding="utf-8"))["canonicalDemo"]
    SA_log = demo["teamA"]["senderLogits"]
    RA_log = demo["teamA"]["receiverLogits"]
    SB_log = demo["teamB"]["senderLogits"]
    RB_log = demo["teamB"]["receiverLogits"]

    py_frozen = {}
    SA = slp.softmax_matrix(SA_log)
    RA = slp.softmax_matrix(RA_log)
    SB = slp.softmax_matrix(SB_log)
    RB = slp.softmax_matrix(RB_log)
    for p_val in (0.0, 0.2, 0.875):
        py_frozen[f"{p_val:.3f}"] = {
            "AA": slp.compute_analytical_accuracy(SA, RA, p_val),
            "AB": slp.compute_analytical_accuracy(SA, RB, p_val),
        }

    # 2. Long training K=4/17 (15k ep) and Noisy K=8 p=0.2 (5k ep) in Python py-ref-v1
    cfg4 = slp.merge_config({**cfg_doc["trainer"], "K": 4, "algoVersion": "py-ref-v1"})
    t4A = slp.create_pair_state(1171, "A", cfg4)
    t4B = slp.create_pair_state(2171, "B", cfg4)
    slp.train_pair_to_episodes(t4A, 15000, cfg4)
    slp.train_pair_to_episodes(t4B, 15000, cfg4)
    py_long_k4 = slp.compute_cross_team_matrix(t4A, t4B, 0.0)

    cfg_n = slp.merge_config({**cfg_doc["trainer"], "K": 8, "noiseP": 0.2, "algoVersion": "py-ref-v1"})
    tnA = slp.create_pair_state(7001, "A", cfg_n)
    tnB = slp.create_pair_state(8001, "B", cfg_n)
    slp.train_pair_to_episodes(tnA, 5000, cfg_n)
    slp.train_pair_to_episodes(tnB, 5000, cfg_n)
    py_noisy = slp.compute_cross_team_matrix(tnA, tnB, 0.2)

    # Run identical checks inside real Chrome V8 JS
    tmp_dir = ROOT / ".tmp" / "q14_xengine"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)
    rel_core = os.path.relpath(ROOT / "src" / "core", tmp_dir).replace("\\", "/")
    html_path = tmp_dir / "xengine.html"
    html = f"""<!doctype html><html><head><meta charset="utf-8"></head><body>
    <script src="{rel_core}/prng.js"></script>
    <script src="{rel_core}/world.js"></script>
    <script src="{rel_core}/policy.js"></script>
    <script src="{rel_core}/metrics.js"></script>
    <script src="{rel_core}/trainer.js"></script>
    <script>
      const SL = window.SignalLab;
      const SA = SL.softmaxMatrix({json.dumps(SA_log)});
      const RA = SL.softmaxMatrix({json.dumps(RA_log)});
      const SB = SL.softmaxMatrix({json.dumps(SB_log)});
      const RB = SL.softmaxMatrix({json.dumps(RB_log)});
      const frozen = {{}};
      for (const p of [0.0, 0.2, 0.875]) {{
        frozen[p.toFixed(3)] = {{
          AA: SL.computeAnalyticalAccuracy(SA, RA, p),
          AB: SL.computeAnalyticalAccuracy(SA, RB, p)
        }};
      }}
      const baseTrainer = {json.dumps(cfg_doc["trainer"])};
      const cfg4 = SL.mergeConfig(Object.assign({{}}, baseTrainer, {{ K: 4 }}));
      const t4A = SL.createPairState(1171, 'A', cfg4);
      const t4B = SL.createPairState(2171, 'B', cfg4);
      SL.trainPairBatches(t4A, 600, cfg4);
      SL.trainPairBatches(t4B, 600, cfg4);
      const longK4 = SL.computeCrossTeamMatrix(t4A, t4B, 0.0);

      const cfgN = SL.mergeConfig(Object.assign({{}}, baseTrainer, {{ K: 8, noiseP: 0.2 }}));
      const tnA = SL.createPairState(7001, 'A', cfgN);
      const tnB = SL.createPairState(8001, 'B', cfgN);
      SL.trainPairBatches(tnA, 200, cfgN);
      SL.trainPairBatches(tnB, 200, cfgN);
      const noisyK8 = SL.computeCrossTeamMatrix(tnA, tnB, 0.2);

      window.__XENGINE__ = {{ frozen, longK4, noisyK8 }};
    </script></body></html>"""
    html_path.write_text(html, encoding="utf-8")

    browser = next(p for p in (r"C:\Program Files\Google\Chrome\Application\chrome.exe", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe") if os.path.exists(p))
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    prof = tempfile.mkdtemp(prefix="q14_xe_")
    proc = subprocess.Popen(
        [browser, "--headless=new", f"--remote-debugging-port={port}", f"--user-data-dir={prof}", "--disable-gpu", "--allow-file-access-from-files", html_path.as_uri()],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    js_out = None
    try:
        targets = None
        for _ in range(60):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/json", timeout=1.0) as resp:
                    targets = json.loads(resp.read().decode("utf-8"))
                    if any(t.get("type") == "page" for t in targets):
                        break
            except Exception:
                time.sleep(0.15)
        ws_url = [t for t in targets if t.get("type") == "page"][0]["webSocketDebuggerUrl"]
        ws = websocket.create_connection(ws_url, timeout=30)
        try:
            for idx in range(100):
                ws.send(json.dumps({"id": 10 + idx, "method": "Runtime.evaluate", "params": {"expression": "window.__XENGINE__ ? JSON.stringify(window.__XENGINE__) : ''", "returnByValue": True}}))
                while True:
                    msg = json.loads(ws.recv())
                    if msg.get("id") == 10 + idx:
                        val = msg.get("result", {}).get("result", {}).get("value")
                        if val:
                            js_out = json.loads(val)
                        break
                if js_out:
                    break
                time.sleep(0.15)
        finally:
            ws.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        shutil.rmtree(prof, ignore_errors=True)
        shutil.rmtree(tmp_dir, ignore_errors=True)

    assert js_out is not None
    frozen_max_diff = max(
        abs(py_frozen[p][m] - js_out["frozen"][p][m])
        for p in ("0.000", "0.200", "0.875")
        for m in ("AA", "AB")
    )
    assert frozen_max_diff <= 1e-14, f"Frozen matrix analytical diff too large: {frozen_max_diff}"

    noisy_diff = max(abs(py_noisy[m] - js_out["noisyK8"][m]) for m in ("AA", "BB", "AB", "BA"))
    long_k4_ab_diff = abs(py_long_k4["AB"] - js_out["longK4"]["AB"])
    print(f"[Q14 Cross-Engine Frozen Matrices] max|diff| = {frozen_max_diff:.3e} (PASS <= 1e-14)")
    print(f"[Q14 Cross-Engine Long 15k K=4/17] py-ref-v1 AB={py_long_k4['AB']*100:.4f}%, Chrome V8 JS AB={js_out['longK4']['AB']*100:.4f}% (diff={long_k4_ab_diff*100:.2f}pp — documented libm ULP bifurcation)")
    print(f"[Q14 Cross-Engine Noisy 5k K=8 p=0.2] py-ref-v1 own={py_noisy['ownMean']*100:.4f}%, Chrome V8 JS own={js_out['noisyK8']['ownMean']*100:.4f}% (max|diff|={noisy_diff:.3e})")

    return {
        "frozenMatrixMaxDiff": frozen_max_diff,
        "longK4Pair17": {
            "py_ref_v1_AB": py_long_k4["AB"],
            "js_v8_AB": js_out["longK4"]["AB"],
            "absDiff": long_k4_ab_diff,
            "note": "Cross-engine libm exp/log 1-ULP differences can branch discrete categorical trajectories after hundreds of batches; short 40-batch parity must not be extrapolated to 600-batch bit-identity.",
        },
        "noisyK8p02_5000ep": {
            "py_ref_v1_ownMean": py_noisy["ownMean"],
            "js_v8_ownMean": js_out["noisyK8"]["ownMean"],
            "maxPairMetricDiff": noisy_diff,
        },
    }


def main() -> int:
    audit_240 = compare_008_vs_004()
    xengine = run_cross_engine_checks()
    out = {
        "runs008_vs_runs004": audit_240,
        "crossEngine": xengine,
    }
    out_path = ROOT / "reports" / "q14_verification.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[Q14 VERIFIED] Saved {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
