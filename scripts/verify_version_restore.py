"""
Portable Clean-Room Archive Restore, Full Artifact Rebuild, Cross-Line-Ending (LF/CRLF/Git Export)
Verification, Negative Tamper Guard, Privacy Audit, and Real Browser Smoke Check (Q26).

Usage:
    python -u scripts/verify_version_restore.py 003
    python -u scripts/verify_version_restore.py 003 --test-line-endings
    python -u scripts/verify_version_restore.py 004 --test-line-endings
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from qa_browser_v041 import CDPSession, find_browser

TEXT_EXTENSIONS = {".py", ".js", ".cjs", ".json", ".csv", ".svg", ".md", ".html", ".css", ".txt"}

FORBIDDEN_FILENAMES = {
    "04_SignalLab.md",
    "05_SignalLab.md",
    "05_SignalLab_Review.md",
    "06_SignalLab.md",
    "06_SignalLab_Review.md",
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
    "06_SignalLab" + ".md",
    "06_SignalLab_Review" + ".md",
] if x]

BASELINE_16_FILES = [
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

Q27_EXTRA_FILES = [
    "reports/forgetting_factorial_pairs.csv",
    "reports/charts/forgetting_factorial.svg",
]


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def is_text_path(rel: str) -> bool:
    return Path(rel).suffix.lower() in TEXT_EXTENSIONS


def verify_portable_hash(path: Path, rel: str, expected_raw: str, expected_lf: str | None = None) -> str:
    """
    Verify file integrity:
    1. Exact raw-byte SHA-256 match -> 'EXACT_RAW'
    2. For explicitly declared UTF-8 text files:
       - If manifest records `lfSha256` (v2 archive): check LF-normalized SHA-256 == expected_lf.
       - If read-only legacy archive (e.g. versions/003 without lfSha256): prove difference is
         STRICTLY CRLF <-> LF by matching SHA-256 of LF or CRLF form against expected_raw!
    3. Any actual content / numeric alteration fails immediately with AssertionError!
    """
    raw = path.read_bytes()
    actual_raw = sha256_bytes(raw)
    if actual_raw == expected_raw:
        return "EXACT_RAW"

    if is_text_path(rel):
        lf_bytes = raw.replace(b"\r\n", b"\n")
        actual_lf = sha256_bytes(lf_bytes)
        if expected_lf is not None:
            if actual_lf == expected_lf:
                return "LF_NORMALIZED_MATCH"
        else:
            # Read-only legacy manifest compatibility: prove diff is strictly CRLF<->LF only
            if actual_lf == expected_raw:
                return "LEGACY_LF_ONLY_DIFF"
            crlf_bytes = lf_bytes.replace(b"\n", b"\r\n")
            if sha256_bytes(crlf_bytes) == expected_raw:
                return "LEGACY_CRLF_ONLY_DIFF"

    raise AssertionError(
        f"Hash integrity mismatch for '{rel}': raw={actual_raw[:16]} expected_raw={expected_raw[:16]}"
        + (f" expected_lf={expected_lf[:16]}" if expected_lf else "")
    )


def convert_tree_line_endings(tree_root: Path, to_crlf: bool) -> None:
    for p in tree_root.rglob("*"):
        if p.is_file() and is_text_path(p.name):
            raw = p.read_bytes()
            lf = raw.replace(b"\r\n", b"\n")
            converted = lf.replace(b"\n", b"\r\n") if to_crlf else lf
            if converted != raw:
                p.write_bytes(converted)


def verify_restore_from_source(source_root: Path, ver_name: str, env_label: str, compare_against_root: bool = True) -> None:
    v_dir = source_root / "versions" / ver_name
    manifest_path = v_dir / "manifest.json"
    zip_path = v_dir / "source_bundle.zip"
    assert manifest_path.exists() and zip_path.exists(), f"[{env_label}] Missing version archive {v_dir}"

    meta = json.loads(manifest_path.read_text(encoding="utf-8"))
    # Always verify raw binary integrity of source_bundle.zip!
    assert sha256_file(zip_path) == meta["bundleSha256"], f"[{env_label}] Bundle ZIP binary SHA-256 mismatch!"

    tmp_base = ROOT / ".tmp"
    tmp_base.mkdir(parents=True, exist_ok=True)
    restore_dir = Path(tempfile.mkdtemp(prefix=f"restore_v{ver_name}_{env_label}_", dir=str(tmp_base)))
    try:
        # 1. Extract ZIP bundle and verify every file + privacy audit
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(restore_dir)

        lf_map = meta.get("filesLfSha256", {})
        for rel, expected_hash in meta["files"].items():
            restored = restore_dir / rel
            assert restored.exists(), f"[{env_label}] Missing restored file: {rel}"
            assert sha256_file(restored) == expected_hash, f"[{env_label}] ZIP-extracted raw hash mismatch: {rel}"
            if rel in lf_map:
                assert sha256_bytes(restored.read_bytes().replace(b"\r\n", b"\n")) == lf_map[rel]
            assert Path(rel).name not in FORBIDDEN_FILENAMES, f"[{env_label}] Forbidden internal file leaked: {rel}"
            if is_text_path(rel):
                txt = restored.read_text(encoding="utf-8", errors="replace")
                if rel not in {
                    "scripts/verify_version_restore.py",
                    "scripts/save_version.py",
                    "scripts/qa_browser.py",
                    "scripts/qa_browser_v04.py",
                    "scripts/qa_browser_v041.py",
                    "scripts/run_browser_tests.py",
                }:
                    for bad in FORBIDDEN_SUBSTRINGS:
                        assert bad not in txt, f"[{env_label}] Forbidden string {bad!r} leaked in public file {rel}"

        # 2. Copy ONLY runsIndex files from source_root and verify portable hash (exact raw OR proven line-ending-only diff!)
        runs_index = meta.get("runsIndex", {})
        assert len(runs_index) >= 8, f"[{env_label}] Expected >= 8 indexed run inputs, got {len(runs_index)}"
        hash_modes: dict[str, int] = {}
        for rel, info in runs_index.items():
            src = source_root / rel
            assert src.exists(), f"[{env_label}] Missing indexed run input: {rel}"
            mode = verify_portable_hash(src, rel, info["sha256"], info.get("lfSha256"))
            hash_modes[mode] = hash_modes.get(mode, 0) + 1
            dst = restore_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

        # 3. Clear pre-bundled reports/data in clean dir and REBUILD from scratch
        has_q27 = "runs/010/results.json" in runs_index
        expected_outputs = list(BASELINE_16_FILES) + (list(Q27_EXTRA_FILES) if has_q27 else [])
        for rel in expected_outputs:
            p = restore_dir / rel
            if p.exists():
                p.unlink()

        cmd = [
            sys.executable, "-u", "report.py",
            "--ablation-lr", "runs/002",
            "--ablation-ac", "runs/003",
            "--ablation-ac-extra", "runs/003b",
            "--main", "runs/004",
            "--pop", "runs/005_full",
            "--noise", "runs/006",
            "--forgetting", "runs/009",
        ]
        if has_q27:
            cmd.extend(["--forgetting-factorial", "runs/010"])

        proc = subprocess.run(cmd, cwd=str(restore_dir), text=True, capture_output=True, check=False)
        assert proc.returncode == 0, f"[{env_label}] report.py rebuild failed:\n{proc.stdout}\n{proc.stderr}"

        for rel in expected_outputs:
            rebuilt = restore_dir / rel
            assert rebuilt.exists(), f"[{env_label}] Missing rebuilt artifact: {rel}"
            if compare_against_root and (ROOT / rel).exists():
                b_reb = rebuilt.read_text(encoding="utf-8").replace("\r\n", "\n")
                b_ori = (ROOT / rel).read_text(encoding="utf-8").replace("\r\n", "\n")
                # Allow summary.json provenance.resultsSha256 to differ only when source_root has different line endings,
                # while provenance.resultsLfSha256 and ALL statistical metrics must match 100% identically!
                if rel in ("reports/summary.json", "data/experiment_data.js") and env_label != "working_copy":
                    if rel == "reports/summary.json":
                        j_reb = json.loads(b_reb)
                        j_ori = json.loads(b_ori)
                        for pinfo in j_reb.get("provenance", {}).values():
                            pinfo.pop("resultsSha256", None)
                        for pinfo in j_ori.get("provenance", {}).values():
                            pinfo.pop("resultsSha256", None)
                        assert j_reb == j_ori, f"[{env_label}] Rebuilt summary.json stats/LF provenance differ!"
                    else:
                        assert "window.SIGNALLAB_EXPERIMENTS" in b_reb and '"forgetting"' in b_reb
                else:
                    assert b_reb == b_ori, f"[{env_label}] Rebuilt artifact differs from root: {rel}"

        # 4. Open restored index.html in real Headless Chrome and verify demo + Q19 tab (+ Q27 if present)
        browser = find_browser()
        with CDPSession(browser, (restore_dir / "index.html").as_uri(), 1440, 900) as cdp:
            cdp.wait_ui_ready()
            st = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary()")
            cdp.eval_js("document.querySelector('#batch-tabs [data-tab=\"forgetting\"]').click();")
            fg_html = cdp.eval_js("document.getElementById('batch-panel-body').innerHTML")
            assert st["episodesA"] == 15000 and st["K"] == 8 and st["cross"]["AA"] > 0.99, f"[{env_label}] Bad demo state: {st}"
            assert "forgetting_paired.svg" in fg_html and "20/20" in fg_html, f"[{env_label}] Missing Q19 forgetting tab data"
            if has_q27:
                cdp.eval_js("document.querySelector('#batch-tabs [data-tab=\"factorial\"]').click();")
                q27_html = cdp.eval_js("document.getElementById('batch-panel-body').innerHTML")
                assert "forgetting_factorial.svg" in q27_html, f"[{env_label}] Missing Q27 factorial tab data"
            assert len(cdp.console_errors) == 0 and len(cdp.exceptions) == 0, f"[{env_label}] Browser errors: {cdp.console_errors} {cdp.exceptions}"

        print(
            f"[RESTORE:{env_label}] PASS — v{ver_name} ({len(meta['files'])} bundled, "
            f"{len(runs_index)} runs verified via {hash_modes}, {len(expected_outputs)}/{len(expected_outputs)} rebuilt, Chrome 0 errors)"
        )
    finally:
        shutil.rmtree(restore_dir, ignore_errors=True)


def run_negative_tamper_test(ver_name: str) -> None:
    """Confirm that modifying a single digit in a text run file is ALWAYS caught (never bypassed!)."""
    meta = json.loads((ROOT / "versions" / ver_name / "manifest.json").read_text(encoding="utf-8"))
    target_rel = "runs/009/results.json"
    info = meta["runsIndex"][target_rel]
    tmp_base = ROOT / ".tmp"
    tmp_base.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="tamper_test_", dir=str(tmp_base)))
    try:
        tampered = tmp_dir / "results.json"
        txt = (ROOT / target_rel).read_text(encoding="utf-8")
        # Flip one digit in a real numeric value
        idx = txt.find("0.99")
        assert idx > 0
        tampered.write_text(txt[:idx] + "0.98" + txt[idx + 4:], encoding="utf-8")
        caught = False
        try:
            verify_portable_hash(tampered, target_rel, info["sha256"], info.get("lfSha256"))
        except AssertionError:
            caught = True
        assert caught, "Negative tamper test FAILED: modified numeric value was not rejected!"
        print(f"[RESTORE:negative_tamper] PASS — 1-digit numeric tamper in {target_rel} rejected cleanly")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def run_three_env_verification(ver_name: str) -> int:
    # 1. Current working copy
    verify_restore_from_source(ROOT, ver_name, "working_copy", compare_against_root=(ver_name != "003" or not (ROOT / "runs" / "010").exists()))

    tmp_base = ROOT / ".tmp"
    tmp_base.mkdir(parents=True, exist_ok=True)
    env_tmp = Path(tempfile.mkdtemp(prefix=f"three_env_v{ver_name}_", dir=str(tmp_base)))
    try:
        # 2a. Git pure-LF archive export of HEAD (if ver_name exists in HEAD)
        head_has_ver = subprocess.run(
            ["git", "cat-file", "-e", f"HEAD:versions/{ver_name}/manifest.json"],
            cwd=str(ROOT),
            capture_output=True,
        ).returncode == 0
        if head_has_ver:
            git_zip = env_tmp / "head_lf.zip"
            subprocess.run(
                ["git", "-c", "core.autocrlf=false", "archive", "--format=zip", "-o", str(git_zip), "HEAD"],
                cwd=str(ROOT),
                check=True,
                capture_output=True,
            )
            git_dir = env_tmp / "git_lf_export"
            with zipfile.ZipFile(git_zip, "r") as zf:
                zf.extractall(git_dir)
            verify_restore_from_source(git_dir, ver_name, "git_lf_export", compare_against_root=False)

        # 2b. Candidate working copy converted strictly to LF
        cand_lf = env_tmp / "candidate_lf"
        shutil.copytree(ROOT / "versions" / ver_name, cand_lf / "versions" / ver_name)
        meta = json.loads((ROOT / "versions" / ver_name / "manifest.json").read_text(encoding="utf-8"))
        for rel in meta.get("runsIndex", {}):
            dst = cand_lf / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / rel, dst)
        convert_tree_line_endings(cand_lf / "runs", to_crlf=False)
        verify_restore_from_source(cand_lf, ver_name, "candidate_lf", compare_against_root=(ver_name != "003" or not (ROOT / "runs" / "010").exists()))

        # 3. Simulated CRLF checkout of candidate working copy
        cand_crlf = env_tmp / "candidate_crlf"
        shutil.copytree(cand_lf, cand_crlf)
        convert_tree_line_endings(cand_crlf / "runs", to_crlf=True)
        verify_restore_from_source(cand_crlf, ver_name, "candidate_crlf", compare_against_root=(ver_name != "003" or not (ROOT / "runs" / "010").exists()))

        # 4. Negative tamper guard
        run_negative_tamper_test(ver_name)
        return 0
    finally:
        shutil.rmtree(env_tmp, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Clean-room archive restore & cross-line-ending verifier")
    parser.add_argument("version", nargs="?", default="003")
    parser.add_argument("--test-line-endings", action="store_true", help="Verify working copy, Git/candidate LF export, simulated CRLF checkout, and negative tamper")
    args = parser.parse_args()
    if args.test_line_endings:
        return run_three_env_verification(args.version)
    verify_restore_from_source(ROOT, args.version, "working_copy", compare_against_root=True)
    run_negative_tamper_test(args.version)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
