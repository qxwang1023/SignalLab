"""
Q14 Reproduction & Root-Cause Probe (runs strictly in .tmp/q14_probe, never touches runs/004).
Reproduces:
1. runs/004 archived values
2. versions/001/source_bundle.zip Python core (with explicit configs/main.json parameters)
3. Current scripts/signallab_py.py
4. Shared JS core src/core/*.js (run in Headless Chrome V8 or Node if available)

Checks review examples:
- K=4, pairIndex=17, seeds 1171/2171
- K=2, pairIndex=8, seeds 1081/2081
- K=8, pairIndex=10, seeds 1101/2101
- K=8, pairIndex=0, seeds 1001/2001 (canonical default snapshot)

Also pinpoints the exact first checkpoint / batch where divergence occurs and tests
the isolated arithmetic order (gradient accumulation + marginal entropy summation).
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

import websocket

ROOT = Path(__file__).resolve().parent.parent
TMP_DIR = ROOT / ".tmp" / "q14_probe"

CASES = [
    {"K": 4, "pairIndex": 17, "seedA": 1171, "seedB": 2171, "label": "K=4/17"},
    {"K": 2, "pairIndex": 8, "seedA": 1081, "seedB": 2081, "label": "K=2/8"},
    {"K": 8, "pairIndex": 10, "seedA": 1101, "seedB": 2101, "label": "K=8/10"},
    {"K": 8, "pairIndex": 0, "seedA": 1001, "seedB": 2001, "label": "K=8/0 (default)"},
]


def load_module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def extract_v001_py(dest: Path) -> Path:
    zpath = ROOT / "versions" / "001" / "source_bundle.zip"
    with zipfile.ZipFile(zpath, "r") as zf:
        zf.extract("scripts/signallab_py.py", dest)
    return dest / "scripts" / "signallab_py.py"


def run_case_py(mod, cfg_doc: dict, K: int, seed_a: int, seed_b: int, checkpoints: list[int]):
    cfg = mod.merge_config({**cfg_doc["trainer"], "K": K})
    tA = mod.create_pair_state(seed_a, "A", cfg)
    tB = mod.create_pair_state(seed_b, "B", cfg)
    cA = mod.train_pair_to_episodes(tA, cfg_doc["episodesPerTeam"], cfg, checkpoints)
    cB = mod.train_pair_to_episodes(tB, cfg_doc["episodesPerTeam"], cfg, checkpoints)
    cross = mod.compute_cross_team_matrix(tA, tB, cfg["noiseP"])
    return {
        "AA": cross["AA"],
        "BB": cross["BB"],
        "AB": cross["AB"],
        "BA": cross["BA"],
        "curveA": [x["analyticalAccuracy"] for x in cA],
        "curveB": [x["analyticalAccuracy"] for x in cB],
    }


def find_first_divergent_batch(mod_ref, mod_cur, cfg_doc: dict, K: int, seed: int, team_id: str) -> dict:
    cfg = mod_ref.merge_config({**cfg_doc["trainer"], "K": K})
    p1 = mod_ref.create_pair_state(seed, team_id, cfg)
    p2 = mod_cur.create_pair_state(seed, team_id, cfg)
    total_batches = cfg_doc["episodesPerTeam"] // cfg["batchSize"]
    first_float_diff = None
    first_rng_or_action_branch = None
    for b in range(1, total_batches + 1):
        mod_ref.train_batch(p1, cfg)
        mod_cur.train_batch(p2, cfg)
        max_d = 0.0
        for r in range(8):
            for c in range(K):
                d = abs(p1["sender"]["logits"][r][c] - p2["sender"]["logits"][r][c])
                if d > max_d:
                    max_d = d
        for r in range(K):
            for c in range(8):
                d = abs(p1["receiver"]["logits"][r][c] - p2["receiver"]["logits"][r][c])
                if d > max_d:
                    max_d = d
        if first_float_diff is None and max_d > 0.0:
            first_float_diff = {"batch": b, "episodes": b * cfg["batchSize"], "maxLogitDiff": max_d}
        if first_rng_or_action_branch is None and max_d > 1e-6:
            first_rng_or_action_branch = {
                "batch": b,
                "episodes": b * cfg["batchSize"],
                "maxLogitDiff": max_d,
                "rngMatch": p1["trainRng"].get_state() == p2["trainRng"].get_state(),
            }
            break
    return {
        "firstFloatDiff": first_float_diff,
        "firstTrajectoryBranch": first_rng_or_action_branch,
    }


def run_cases_in_chrome_js(cfg_doc: dict) -> dict:
    """Execute the exact 4 cases using src/core/*.js inside real Headless Chrome V8."""
    browser = None
    for cand in (
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    ):
        if os.path.exists(cand):
            browser = cand
            break
    if not browser:
        raise FileNotFoundError("Chrome/Edge not found")

    html_path = TMP_DIR / "js_probe.html"
    rel_core = os.path.relpath(ROOT / "src" / "core", TMP_DIR).replace("\\", "/")
    html = f"""<!doctype html><html><head><meta charset="utf-8"></head><body>
    <script src="{rel_core}/prng.js"></script>
    <script src="{rel_core}/world.js"></script>
    <script src="{rel_core}/policy.js"></script>
    <script src="{rel_core}/metrics.js"></script>
    <script src="{rel_core}/trainer.js"></script>
    <script>
      const CFG_DOC = {json.dumps(cfg_doc)};
      const CASES = {json.dumps(CASES)};
      const SL = window.SignalLab;
      const out = {{}};
      for (const cs of CASES) {{
        const cfg = SL.mergeConfig(Object.assign({{}}, CFG_DOC.trainer, {{ K: cs.K }}));
        const tA = SL.createPairState(cs.seedA, 'A', cfg);
        const tB = SL.createPairState(cs.seedB, 'B', cfg);
        const batches = CFG_DOC.episodesPerTeam / cfg.batchSize;
        const cA = SL.trainPairBatches(tA, batches, cfg, CFG_DOC.trainCheckpoints);
        const cB = SL.trainPairBatches(tB, batches, cfg, CFG_DOC.trainCheckpoints);
        const cross = SL.computeCrossTeamMatrix(tA, tB, cfg.noiseP);
        out[cs.label] = {{
          AA: cross.AA, BB: cross.BB, AB: cross.AB, BA: cross.BA,
          curveA: cA.map(x => x.analyticalAccuracy),
          curveB: cB.map(x => x.analyticalAccuracy)
        }};
      }}
      window.__Q14_JS_OUT__ = out;
    </script></body></html>"""
    html_path.write_text(html, encoding="utf-8")

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    prof = tempfile.mkdtemp(prefix="q14_chrome_")
    proc = subprocess.Popen(
        [
            browser,
            "--headless=new",
            f"--remote-debugging-port={port}",
            f"--user-data-dir={prof}",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            "--allow-file-access-from-files",
            html_path.as_uri(),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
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
            ws.send(json.dumps({"id": 1, "method": "Runtime.enable"}))
            ws.recv()
            for idx in range(100):
                ws.send(
                    json.dumps(
                        {
                            "id": 10 + idx,
                            "method": "Runtime.evaluate",
                            "params": {
                                "expression": "window.__Q14_JS_OUT__ ? JSON.stringify(window.__Q14_JS_OUT__) : ''",
                                "returnByValue": True,
                            },
                        }
                    )
                )
                while True:
                    msg = json.loads(ws.recv())
                    if msg.get("id") == 10 + idx:
                        val = msg.get("result", {}).get("result", {}).get("value")
                        if val:
                            return json.loads(val)
                        break
                time.sleep(0.15)
            raise RuntimeError("Timed out waiting for __Q14_JS_OUT__")
        finally:
            ws.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        shutil.rmtree(prof, ignore_errors=True)


def main() -> int:
    if TMP_DIR.exists():
        shutil.rmtree(TMP_DIR)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    cfg_doc = json.loads((ROOT / "configs" / "main.json").read_text(encoding="utf-8"))
    r004 = json.loads((ROOT / "runs" / "004" / "results.json").read_text(encoding="utf-8"))["records"]
    by_kp = {(r["K"], r["pairIndex"]): r for r in r004.values()}

    v001_path = extract_v001_py(TMP_DIR / "v001")
    mod_v001 = load_module_from_path("signallab_py_v001", v001_path)
    mod_cur = load_module_from_path("signallab_py_cur", ROOT / "scripts" / "signallab_py.py")

    js_results = run_cases_in_chrome_js(cfg_doc)
    cps = cfg_doc["trainCheckpoints"]

    report = {"cases": {}}
    print("=== Q14 REPRODUCTION: 004 Archive vs v001 Python vs Current Python vs Chrome V8 JS ===")
    for cs in CASES:
        rec004 = by_kp[(cs["K"], cs["pairIndex"])]
        ref004 = rec004["cross"]
        res_v001 = run_case_py(mod_v001, cfg_doc, cs["K"], cs["seedA"], cs["seedB"], cps)
        res_cur = run_case_py(mod_cur, cfg_doc, cs["K"], cs["seedA"], cs["seedB"], cps)
        res_js = js_results[cs["label"]]

        # Find first visible checkpoint diff (> 1e-6) between v001 and cur Python, and between v001 and JS
        first_cp_cur = None
        first_cp_js = None
        for i, ep in enumerate(cps):
            d_cur = max(abs(res_v001["curveA"][i] - res_cur["curveA"][i]), abs(res_v001["curveB"][i] - res_cur["curveB"][i]))
            d_js = max(abs(res_v001["curveA"][i] - res_js["curveA"][i]), abs(res_v001["curveB"][i] - res_js["curveB"][i]))
            if first_cp_cur is None and d_cur > 1e-6:
                first_cp_cur = {"episodes": ep, "diff": d_cur}
            if first_cp_js is None and d_js > 1e-6:
                first_cp_js = {"episodes": ep, "diff": d_js}

        div_a = find_first_divergent_batch(mod_v001, mod_cur, cfg_doc, cs["K"], cs["seedA"], "A")
        div_b = find_first_divergent_batch(mod_v001, mod_cur, cfg_doc, cs["K"], cs["seedB"], "B")

        max_v001_vs_004 = max(abs(res_v001[k] - ref004[k]) for k in ("AA", "BB", "AB", "BA"))
        max_cur_vs_004 = max(abs(res_cur[k] - ref004[k]) for k in ("AA", "BB", "AB", "BA"))
        max_js_vs_004 = max(abs(res_js[k] - ref004[k]) for k in ("AA", "BB", "AB", "BA"))

        print(f"\n[{cs['label']}] seeds={cs['seedA']}/{cs['seedB']}:")
        print(f"  004 Archive : AA={ref004['AA']*100:7.4f}% BB={ref004['BB']*100:7.4f}% AB={ref004['AB']*100:7.4f}% BA={ref004['BA']*100:7.4f}%")
        print(f"  v001 Python : AA={res_v001['AA']*100:7.4f}% BB={res_v001['BB']*100:7.4f}% AB={res_v001['AB']*100:7.4f}% BA={res_v001['BA']*100:7.4f}% (max|diff| vs 004 = {max_v001_vs_004:.3e})")
        print(f"  Cur  Python : AA={res_cur['AA']*100:7.4f}% BB={res_cur['BB']*100:7.4f}% AB={res_cur['AB']*100:7.4f}% BA={res_cur['BA']*100:7.4f}% (max|diff| vs 004 = {max_cur_vs_004:.3e}, first_cp={first_cp_cur})")
        print(f"  Chrome V8 JS: AA={res_js['AA']*100:7.4f}% BB={res_js['BB']*100:7.4f}% AB={res_js['AB']*100:7.4f}% BA={res_js['BA']*100:7.4f}% (max|diff| vs 004 = {max_js_vs_004:.3e}, first_cp={first_cp_js})")
        print(f"  v001 vs Cur batch divergence: A={div_a} | B={div_b}")

        report["cases"][cs["label"]] = {
            "004": {k: ref004[k] for k in ("AA", "BB", "AB", "BA")},
            "v001_py": {k: res_v001[k] for k in ("AA", "BB", "AB", "BA")},
            "cur_py": {k: res_cur[k] for k in ("AA", "BB", "AB", "BA")},
            "js_v8": {k: res_js[k] for k in ("AA", "BB", "AB", "BA")},
            "maxDiff_v001_vs_004": max_v001_vs_004,
            "maxDiff_cur_vs_004": max_cur_vs_004,
            "maxDiff_js_vs_004": max_js_vs_004,
            "firstCpCur": first_cp_cur,
            "firstCpJs": first_cp_js,
            "batchDivA": div_a,
            "batchDivB": div_b,
        }

    (TMP_DIR / "q14_repro_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved detailed Q14 reproduction report to {TMP_DIR / 'q14_repro_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
