"""
SignalLab v0.7.0 Y5 (Exploratory): Standalone External-User Minimal Reader & Adversarial Edge Audit.

- Pure stdlib minimal reader (ZERO imports from report.py or signallab_py.py) that recomputes N, S, R, M, W
  directly from raw logits and channel noise matrix T(p) on worst-3 + pre-registered fixed-5 pairs ([0, 4, 9, 14, 19])
  across both clean Block I (runs/024, p=0) and noisy Block VI (runs/030, p=0.2).
- Tests 6 real-world external-user edge cases in disposable `.tmp/y5_edges/`:
  1) CRLF line-ending converted files
  2) Directory path containing spaces AND Chinese characters (`外部验证 目录 空格`)
  3) Read-only input files (verified without mutation)
  4) Format-valid corruption (`analytical = 0.55` while saved logits remain true -> MUST FAIL non-zero!)
  5) Double-masking fault (`senderBack += 0.10`, `receiverBack -= 0.10` preserving `meanRetention` -> MUST FAIL non-zero!)
  6) Real browser download in ZH -> switch UI to EN -> reset -> re-import downloaded file cleanly!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
FIXED5_INDICES = [0, 4, 9, 14, 19]


def minimal_softmax(mat: list[list[float]]) -> list[list[float]]:
    out = []
    for row in mat:
        m = max(row)
        ex = [math.exp(x - m) for x in row]
        s = sum(ex)
        out.append([x / s for x in ex])
    return out


def minimal_analytic(S: list[list[float]], R: list[list[float]], p: float) -> float:
    K = len(S[0])
    stay = 1.0 - p
    flip = (p / (K - 1.0)) if K > 1 else 0.0
    tot = 0.0
    for t in range(8):
        for mr in range(K):
            pr = sum(S[t][ms] * (stay if ms == mr else flip) for ms in range(K))
            tot += pr * R[mr][t]
    return tot / 8.0


def minimal_reader_check(run_dir: Path, sample_indices: list[int], arms: list[str]) -> dict:
    doc = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    noise_p = float(doc["effectiveSpec"]["noiseP"])
    by_idx = {int(r["pairIndex"]): r for r in doc["records"].values()}
    max_err = 0.0
    checked_points = 0
    for idx in sample_indices:
        r = by_idx[idx]
        for d in ("AB", "BA"):
            do = r["directions"][d]
            Rp = minimal_softmax(do["frozenOrigSenderPartnerReceiverLogits"])
            Sp = minimal_softmax(do["frozenOrigReceiverPartnerSenderLogits"])
            for arm in arms:
                ao = do["arms"][arm]
                for ep_str, lg in ao["savedLogits"].items():
                    ep_i = int(ep_str)
                    pt = next(p for p in ao["checkpoints"] if p["episodes"] == ep_i)
                    Sm = minimal_softmax(lg["sender"])
                    Rm = minimal_softmax(lg["receiver"])
                    n_re = minimal_analytic(Sm, Rm, noise_p)
                    s_re = minimal_analytic(Sm, Rp, noise_p)
                    r_re = minimal_analytic(Sp, Rm, noise_p)
                    m_re = 0.5 * (s_re + r_re)
                    w_re = min(s_re, r_re)
                    err = max(
                        abs(n_re - pt["analytical"]),
                        abs(s_re - pt["returnToOriginal"]["senderBack"]),
                        abs(r_re - pt["returnToOriginal"]["receiverBack"]),
                        abs(m_re - pt["returnToOriginal"]["meanRetention"]),
                        abs(w_re - pt["returnToOriginal"]["worstSide"]),
                    )
                    max_err = max(max_err, err)
                    checked_points += 1
                    assert err <= 1e-12, f"Minimal reader error {err} at idx={idx} {d} {arm} ep={ep_i}"
    return {"passed": True, "checkedPoints": checked_points, "maxAbsError": max_err, "indices": sample_indices}


def run_browser_cross_lang_roundtrip() -> dict:
    sys.path.insert(0, str(ROOT / "scripts"))
    from qa_browser_v041 import CDPSession, find_browser

    browser = find_browser()
    uri = (ROOT / "index.html").as_uri()
    with CDPSession(browser, uri, 1440, 900) as cdp:
        cdp.set_viewport(1440, 900, False)
        cdp.wait_ui_ready()
        cdp.click_selector("#btn-load-canonical")
        fp_expr = "(() => { const x = JSON.parse(window.__SIGNALLAB_UI__.getIsolationFingerprint()); return JSON.stringify({seedA:x.seedA,seedB:x.seedB,config:x.config,teamA:x.teamA,teamB:x.teamB}); })()"
        fp0 = cdp.eval_js(fp_expr)
        lang0 = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().lang")
        cdp.clear_downloads()
        cdp.click_selector("#btn-export-json")
        dl = cdp.wait_for_download(timeout=15.0)
        # Switch language (ZH -> EN), reset to scratch, then import downloaded ZH snapshot!
        cdp.click_selector("#btn-lang")
        lang1 = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary().lang")
        cdp.click_selector("#btn-apply-reset")
        cdp.upload_file("#input-import-file", dl)
        toast_cls = cdp.eval_js("document.getElementById('json-toast').className")
        fp1 = cdp.eval_js(fp_expr)
        ok = (lang0 != lang1) and ("toast-ok" in toast_cls) and (fp0 == fp1) and len(cdp.exceptions) == 0
        return {"passed": ok, "downloadLang": lang0, "importLang": lang1, "exactStateMatch": fp0 == fp1, "bytes": dl.stat().st_size}


def main() -> int:
    ap = argparse.ArgumentParser(description="Y5 External-User Standalone Reader & Edge Audit")
    ap.add_argument("--block1", default=str(ROOT / "runs" / "024"))
    ap.add_argument("--block6", default=str(ROOT / "runs" / "030"))
    ap.add_argument("--out", default=str(ROOT / "reports" / "y5_external_audit.json"))
    args = ap.parse_args()

    b1_dir = Path(args.block1)
    b6_dir = Path(args.block6)
    b1_doc = json.loads((b1_dir / "results.json").read_text(encoding="utf-8"))
    rows1 = sorted(b1_doc["records"].values(), key=lambda r: r["pairIndex"])

    # Determine worst 3 pairs by P50 W @5k + fixed 5
    w_rank = []
    for r in rows1:
        wab = next(p for p in r["directions"]["AB"]["arms"]["P50"]["checkpoints"] if p["episodes"] == 5000)["returnToOriginal"]["worstSide"]
        wba = next(p for p in r["directions"]["BA"]["arms"]["P50"]["checkpoints"] if p["episodes"] == 5000)["returnToOriginal"]["worstSide"]
        w_rank.append((0.5 * (wab + wba), r["pairIndex"]))
    worst3 = [idx for _, idx in sorted(w_rank)[:3]]
    sample_idx = sorted(set(worst3) | set(FIXED5_INDICES))

    # 1) Minimal external reader on clean Block I & noisy Block VI
    reader_b1 = minimal_reader_check(b1_dir, sample_idx, ["P50", "UL_S", "E", "P70"])
    reader_b6 = minimal_reader_check(b6_dir, FIXED5_INDICES, ["P50", "UL_S", "E"])

    # Disposable edge-case sandbox
    tmp = ROOT / ".tmp" / "y5_edges"
    if tmp.exists():
        shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    edges = {}
    try:
        # 2a) CRLF conversion test
        d_crlf = tmp / "crlf_024"
        shutil.copytree(b1_dir, d_crlf)
        for p in d_crlf.glob("*.json"):
            raw = p.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
            p.write_bytes(raw)
        p_crlf = subprocess.run([PY, "-S", str(ROOT / "scripts" / "verify_q50_block1_independent.py"), "--run-dir", str(d_crlf)], capture_output=True, text=True)
        edges["crlf"] = {"passed": p_crlf.returncode == 0, "readerOk": minimal_reader_check(d_crlf, FIXED5_INDICES, ["P50"])["passed"]}

        # 2b) Space & Chinese path test
        d_zh = tmp / "外部验证 目录 空格" / "run 024"
        shutil.copytree(b1_dir, d_zh)
        p_zh = subprocess.run([PY, "-S", str(ROOT / "scripts" / "verify_q50_block1_independent.py"), "--run-dir", str(d_zh)], capture_output=True, text=True)
        edges["spaceAndChinesePath"] = {"passed": p_zh.returncode == 0, "pathName": "外部验证 目录 空格/run 024"}

        # 2c) Read-only input files test
        d_ro = tmp / "readonly_024"
        shutil.copytree(b1_dir, d_ro)
        h_before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in d_ro.glob("*.json")}
        for p in d_ro.glob("*.json"):
            os.chmod(p, stat.S_IREAD)
        p_ro = subprocess.run([PY, "-S", str(ROOT / "scripts" / "verify_q50_block1_independent.py"), "--run-dir", str(d_ro)], capture_output=True, text=True)
        h_after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in d_ro.glob("*.json")}
        for p in d_ro.glob("*.json"):
            os.chmod(p, stat.S_IWRITE | stat.S_IREAD)
        edges["readOnlyInput"] = {"passed": p_ro.returncode == 0 and h_before == h_after}

        # 2d) Format-valid corruption (`analytical = 0.55` while saved logits unchanged -> MUST REJECT!)
        d_fv = tmp / "format_valid_corrupt"
        shutil.copytree(b1_dir, d_fv)
        doc_fv = json.loads((d_fv / "results.json").read_text(encoding="utf-8"))
        rec0 = next(iter(doc_fv["records"].values()))
        next(p for p in rec0["directions"]["AB"]["arms"]["P50"]["checkpoints"] if p["episodes"] == 5000)["analytical"] = 0.55
        (d_fv / "results.json").write_text(json.dumps(doc_fv), encoding="utf-8")
        p_fv = subprocess.run([PY, "-S", str(ROOT / "scripts" / "verify_q50_block1_independent.py"), "--run-dir", str(d_fv)], capture_output=True, text=True)
        edges["formatValidCorruption055Rejected"] = {"passed": p_fv.returncode != 0, "exitCode": p_fv.returncode}

        # 2e) Double-masking fault (`senderBack += 0.10`, `receiverBack -= 0.10` preserving `meanRetention` -> MUST REJECT!)
        d_dm = tmp / "double_mask_fault"
        shutil.copytree(b1_dir, d_dm)
        doc_dm = json.loads((d_dm / "results.json").read_text(encoding="utf-8"))
        rec0_dm = next(iter(doc_dm["records"].values()))
        rto = next(p for p in rec0_dm["directions"]["AB"]["arms"]["P50"]["checkpoints"] if p["episodes"] == 5000)["returnToOriginal"]
        rto["senderBack"] = min(0.99, rto["senderBack"] + 0.10)
        rto["receiverBack"] = max(0.01, rto["receiverBack"] - 0.10)
        # Keep meanRetention unchanged & even forge worstSide = min(S, R) to test if logits catch it!
        rto["meanRetention"] = 0.5 * (rto["senderBack"] + rto["receiverBack"])
        rto["worstSide"] = min(rto["senderBack"], rto["receiverBack"])
        (d_dm / "results.json").write_text(json.dumps(doc_dm), encoding="utf-8")
        p_dm = subprocess.run([PY, "-S", str(ROOT / "scripts" / "verify_q50_block1_independent.py"), "--run-dir", str(d_dm)], capture_output=True, text=True)
        edges["doubleMaskingFaultRejected"] = {"passed": p_dm.returncode != 0, "exitCode": p_dm.returncode}

        # 2f) Browser real download (ZH) -> switch EN -> import
        edges["browserCrossLangDownloadImport"] = run_browser_cross_lang_roundtrip()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    all_pass = (
        reader_b1["passed"] and reader_b6["passed"]
        and all(v["passed"] for v in edges.values())
    )
    out = {
        "schemaVersion": "y5-external-audit-v1",
        "allPassed": all_pass,
        "worst3Indices": worst3,
        "fixed5Indices": FIXED5_INDICES,
        "minimalReaderBlock1_clean": reader_b1,
        "minimalReaderBlock6_noise02": reader_b6,
        "edgeCaseAudit": edges,
    }
    op = Path(args.out)
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"=== Y5 External-User Audit ({'PASS' if all_pass else 'FAIL'}) ===")
    print(f"  Minimal reader Block I: {reader_b1['checkedPoints']} pts, max|err|={reader_b1['maxAbsError']:.2e}")
    print(f"  Minimal reader Block VI (p=0.2): {reader_b6['checkedPoints']} pts, max|err|={reader_b6['maxAbsError']:.2e}")
    for k, v in edges.items():
        print(f"  Edge {k}: {'PASS' if v['passed'] else 'FAIL'} ({v})")
    print(f"[WRITE] {op}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
