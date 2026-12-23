"""
Clean-Room Archive Restore, Full 16-Artifact Rebuild, Privacy Audit, and Browser Smoke Check (Q20).

Usage:
    python -u scripts/verify_version_restore.py 003
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from qa_browser_v04 import CDPSession, find_browser

FORBIDDEN_FILENAMES = {
    "04_SignalLab.md",
    "05_SignalLab.md",
    "05_SignalLab_Review.md",
    "NIGHT.md",
    "STATE.json",
    "QUEUE.md",
    "MORNING.md",
    "STOP_REQUESTED",
}

_HOST_USER = os.environ.get("USERNAME") or os.environ.get("USER") or ""
FORBIDDEN_SUBSTRINGS = [x for x in [
    "C:" + chr(92) + "Users" + chr(92),
    "C:/" + "Users/",
    _HOST_USER if len(_HOST_USER) >= 4 else "",
    "04_SignalLab" + ".md",
    "05_SignalLab" + ".md",
    "05_SignalLab_Review" + ".md",
] if x]

EXPECTED_REBUILT_FILES = [
    "reports/summary.json",
    "reports/ablation_lr.csv",
    "reports/ablation_anticollapse.csv",
    "reports/main_pairs.csv",
    "reports/readapt_curves.csv",
    "reports/population_groups.csv",
    "reports/noise_pairs.csv",
    "reports/forgetting_pairs.csv",
    "reports/charts/ablation_anticollapse.svg",
    "reports/charts/swap_gap_by_k.svg",
    "reports/charts/readapt_speed.svg",
    "reports/charts/population_comparison.svg",
    "reports/charts/channel_noise.svg",
    "reports/charts/forgetting_paired.svg",
    "data/demo_snapshot.js",
    "data/experiment_data.js",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_restore(ver_name: str) -> int:
    v_dir = ROOT / "versions" / ver_name
    manifest_path = v_dir / "manifest.json"
    zip_path = v_dir / "source_bundle.zip"
    assert manifest_path.exists() and zip_path.exists(), f"Missing version archive {v_dir}"

    meta = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert sha256_file(zip_path) == meta["bundleSha256"], "Bundle SHA-256 mismatch!"

    restore_dir = ROOT / ".tmp" / f"restore_v{ver_name}"
    if restore_dir.exists():
        shutil.rmtree(restore_dir)
    restore_dir.mkdir(parents=True, exist_ok=True)

    try:
        # 1. Extract bundle and verify 100% SHA-256 + privacy hygiene
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(restore_dir)

        for rel, expected_hash in meta["files"].items():
            restored = restore_dir / rel
            assert restored.exists(), f"Missing restored file: {rel}"
            assert sha256_file(restored) == expected_hash, f"Hash mismatch: {rel}"
            assert Path(rel).name not in FORBIDDEN_FILENAMES, f"Forbidden internal file leaked into bundle: {rel}"
            if restored.suffix.lower() in {".md", ".html", ".js", ".cjs", ".css", ".py", ".json", ".svg", ".csv"}:
                txt = restored.read_text(encoding="utf-8", errors="replace")
                for bad in FORBIDDEN_SUBSTRINGS:
                    # Allow scripts/verify_version_restore.py and scripts/save_version.py's own exclusion lists
                    if rel in {"scripts/verify_version_restore.py", "scripts/save_version.py", "scripts/qa_browser.py", "scripts/qa_browser_v04.py", "scripts/run_browser_tests.py"}:
                        continue
                    assert bad not in txt, f"Forbidden string {bad!r} leaked in public file {rel}"

        print(f"[RESTORE 1/4] Extracted {len(meta['files'])} files cleanly into {restore_dir} (100% SHA-256 & privacy audit PASS)")

        # 2. Copy ONLY runsIndex files from workspace and verify their SHA-256
        runs_index = meta.get("runsIndex", {})
        assert len(runs_index) >= 8, f"Expected >= 8 indexed run files in manifest, got {len(runs_index)}"
        for rel, info in runs_index.items():
            src = ROOT / rel
            assert src.exists(), f"Missing indexed run input: {rel}"
            assert sha256_file(src) == info["sha256"], f"Indexed run input hash mismatch: {rel}"
            dst = restore_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        print(f"[RESTORE 2/4] Copied & hash-verified {len(runs_index)} manifest-indexed raw run inputs")

        # 3. Wipe pre-bundled reports/data in clean dir and REBUILD all 16 artifacts from scratch
        for rel in EXPECTED_REBUILT_FILES:
            p = restore_dir / rel
            if p.exists():
                p.unlink()

        cmd = [
            sys.executable,
            "-u",
            "report.py",
            "--ablation-lr", "runs/002",
            "--ablation-ac", "runs/003",
            "--ablation-ac-extra", "runs/003b",
            "--main", "runs/004",
            "--pop", "runs/005_full",
            "--noise", "runs/006",
            "--forgetting", "runs/009",
        ]
        proc = subprocess.run(cmd, cwd=str(restore_dir), text=True, capture_output=True, check=False)
        assert proc.returncode == 0, f"report.py rebuild failed in clean dir:\n{proc.stdout}\n{proc.stderr}"

        matched = 0
        for rel in EXPECTED_REBUILT_FILES:
            rebuilt = restore_dir / rel
            orig = ROOT / rel
            assert rebuilt.exists(), f"Missing rebuilt artifact: {rel}"
            assert orig.exists(), f"Missing root artifact: {rel}"
            # Compare normalized UTF-8 text (CRLF-agnostic)
            b_reb = rebuilt.read_text(encoding="utf-8").replace("\r\n", "\n")
            b_ori = orig.read_text(encoding="utf-8").replace("\r\n", "\n")
            assert b_reb == b_ori, f"Rebuilt artifact differs from root: {rel}"
            matched += 1
        print(f"[RESTORE 3/4] Rebuilt and byte/text-matched {matched}/{len(EXPECTED_REBUILT_FILES)} report/chart/data outputs in clean dir!")

        # 4. Open restored index.html in real Headless Chrome (file://) and verify demo + forgetting tab load cleanly
        browser = find_browser()
        with CDPSession(browser, (restore_dir / "index.html").as_uri(), 1440, 900) as cdp:
            cdp.wait_ui_ready()
            st = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary()")
            cdp.eval_js("document.querySelector('#batch-tabs [data-tab=\"forgetting\"]').click();")
            fg_html = cdp.eval_js("document.getElementById('batch-panel-body').innerHTML")
            assert st["episodesA"] == 15000 and st["K"] == 8 and st["cross"]["AA"] > 0.99, f"Bad restored demo state: {st}"
            assert "forgetting_paired.svg" in fg_html and "20/20" in fg_html, "Restored forgetting tab missing expected data"
            assert len(cdp.console_errors) == 0 and len(cdp.exceptions) == 0, f"Restored browser errors: {cdp.console_errors} {cdp.exceptions}"
        print(f"[RESTORE 4/4] Restored index.html opened cleanly in Headless Chrome (AA={st['cross']['AA']*100:.2f}%, 0 console/runtime errors, Q19 forgetting tab verified!)")
        return 0
    finally:
        shutil.rmtree(restore_dir, ignore_errors=True)


def main() -> int:
    ver = sys.argv[1] if len(sys.argv) > 1 else "003"
    return verify_restore(ver)


if __name__ == "__main__":
    raise SystemExit(main())
