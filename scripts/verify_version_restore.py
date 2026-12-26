"""
Portable Clean-Room Archive Restore, Full Artifact Rebuild, Paired Baseline Verification,
Cross-Line-Ending (Working Copy / Git LF / Candidate LF / Candidate CRLF) Verification,
4 Negative-Detection Self-Tests, Privacy Audit, and Real Browser Smoke Check (Q26 + Q32).

Usage:
    python -u scripts/verify_version_restore.py 004 --test-line-endings
    python -u scripts/verify_version_restore.py 003 --test-line-endings
    python -u scripts/verify_version_restore.py 005 --test-line-endings
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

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
    "07_SignalLab.md",
    "07_SignalLab_Review.md",
    "08_SignalLab.md",
    "08_SignalLab_Review.md",
    "09_SignalLab.md",
    "09_SignalLab_Review.md",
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
    "07_SignalLab" + ".md",
    "07_SignalLab_Review" + ".md",
    "08_SignalLab" + ".md",
    "08_SignalLab_Review" + ".md",
    "09_SignalLab" + ".md",
    "09_SignalLab_Review" + ".md",
    "review-night-",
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

Q34_EXTRA_FILES = [
    "reports/forgetting_mechanisms_pairs.csv",
    "reports/charts/forgetting_mechanisms.svg",
    "reports/charts/partner_retention.svg",
    "reports/charts/gradient_signal_noise.svg",
]

Q44_EXTRA_FILES = [
    "reports/charts/q42_screening_tradeoff.svg",
    "reports/charts/q43_confirmation_gates.svg",
    "reports/charts/q44_return_and_switchback.svg",
]

Q61_EXTRA_FILES = [
    "reports/v080_bilateral.json", "reports/v080_directions.csv", "reports/v080_switches.csv",
    "reports/v080_returns.json", "reports/v080_returns.csv", "data/bilateral_data.js", "data/returns_data.js",
    "reports/charts/v080_partner_tradeoff.svg", "reports/charts/v080_partner_tradeoff_en.svg",
    "reports/v080_selective.json","reports/v080_selective.csv","data/selective_data.js",
    "reports/v080_deployment.json","reports/v080_deployment.csv","reports/v080_compact.csv","data/deployment_data.js",
]

Q53_EXTRA_FILES = [
    "reports/charts/q50_block1_p50_confirm.svg",
    "reports/charts/q51_bilateral_screening_confirm.svg",
    "reports/charts/q52_return_and_3cycle.svg",
    "reports/charts/q53_boundaries_and_frontier.svg",
    "reports/charts/v070_y11_y13_discovery.svg",
]


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def is_text_path(rel: str) -> bool:
    return Path(rel).suffix.lower() in TEXT_EXTENSIONS


def parse_experiment_data_js(js_text: str) -> dict:
    """Strictly parse window.SIGNALLAB_EXPERIMENTS JSON payload from data/experiment_data.js."""
    marker = "window.SIGNALLAB_EXPERIMENTS ="
    idx = js_text.find(marker)
    if idx < 0:
        raise AssertionError("data/experiment_data.js missing 'window.SIGNALLAB_EXPERIMENTS =' assignment!")
    body = js_text[idx + len(marker):].strip()
    if body.endswith(";"):
        body = body[:-1].strip()
    obj = json.loads(body)
    if not isinstance(obj, dict) or "provenance" not in obj:
        raise AssertionError("Parsed SIGNALLAB_EXPERIMENTS is not a valid summary object!")
    return obj


def strip_raw_results_sha(summary_obj: dict) -> dict:
    """Return deep copy stripping ONLY raw-byte resultsSha256 (keeping resultsLfSha256 & all stats intact!)."""
    cp = json.loads(json.dumps(summary_obj))
    for pinfo in cp.get("provenance", {}).values():
        if isinstance(pinfo, dict):
            pinfo.pop("resultsSha256", None)
    return cp


def assert_json_equal_with_tol(a: Any, b: Any, *, float_tol: float = 0.0, path: str = "<root>") -> None:
    if isinstance(a, bool) or isinstance(b, bool):
        assert type(a) is type(b) and a == b, f"Mismatch at {path}: {a!r} != {b!r}"
        return
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if float_tol <= 0.0:
            assert a == b, f"Exact mismatch at {path}: {a!r} != {b!r}"
        else:
            assert math.isfinite(a) and math.isfinite(b) and abs(float(a) - float(b)) <= float_tol, (
                f"Float mismatch at {path}: {a!r} vs {b!r} (tol={float_tol})"
            )
        return
    if type(a) is not type(b):
        raise AssertionError(f"Type mismatch at {path}: {type(a).__name__} != {type(b).__name__}")
    if isinstance(a, dict):
        assert set(a.keys()) == set(b.keys()), f"Key set mismatch at {path}: {sorted(a.keys())} != {sorted(b.keys())}"
        for k in sorted(a.keys()):
            assert_json_equal_with_tol(a[k], b[k], float_tol=float_tol, path=f"{path}.{k}")
    elif isinstance(a, list):
        assert len(a) == len(b), f"List length mismatch at {path}: {len(a)} != {len(b)}"
        for i in range(len(a)):
            assert_json_equal_with_tol(a[i], b[i], float_tol=float_tol, path=f"{path}[{i}]")
    else:
        assert a == b, f"Value mismatch at {path}: {a!r} != {b!r}"


def verify_portable_hash(path: Path, rel: str, expected_raw: str, expected_lf: str | None = None) -> str:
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


def verify_rebuilt_outputs_against_bundle(
    restore_dir: Path,
    bundled_snapshot_dir: Path,
    expected_outputs: list[str],
    env_label: str,
    *,
    allow_cross_eol_raw_sha: bool,
    float_tol: float = 1e-13,
) -> None:
    """
    Strictly verify ALL expected_outputs exist (NEVER silently skip missing files!),
    parse the ENTIRE data/experiment_data.js JSON object, verify it equals rebuilt
    reports/summary.json AND matches the archive's own paired bundled baseline!
    """
    for rel in expected_outputs:
        rebuilt = restore_dir / rel
        assert rebuilt.exists(), f"[{env_label}] Missing expected rebuilt artifact: {rel}"

    # 1. Full JSON parse of rebuilt data/experiment_data.js vs rebuilt reports/summary.json
    rebuilt_summary = json.loads((restore_dir / "reports/summary.json").read_text(encoding="utf-8"))
    rebuilt_exp_js = parse_experiment_data_js((restore_dir / "data/experiment_data.js").read_text(encoding="utf-8"))
    assert_json_equal_with_tol(rebuilt_summary, rebuilt_exp_js, float_tol=0.0, path="summary_vs_exp_js")

    if "data/bilateral_data.js" in expected_outputs:
        for web, summary_name, var, count in [
            ("bilateral_data.js","v080_bilateral.json","SIGNALLAB_PARTNERS",16),
            ("returns_data.js","v080_returns.json","SIGNALLAB_RETURNS",5),
            ("selective_data.js","v080_selective.json","SIGNALLAB_SELECTIVE",4),
            ("deployment_data.js","v080_deployment.json","SIGNALLAB_DEPLOYMENT",2),
        ]:
            content = (restore_dir / "data" / web).read_text(encoding="utf-8").strip()
            prefix = f"window.{var} = "
            assert content.startswith(prefix) and content.endswith(";")
            parsed = json.loads(content[len(prefix):-1])
            report = json.loads((restore_dir / "reports" / summary_name).read_text(encoding="utf-8"))
            assert len(parsed["blocks"]) == count and parsed["blocks"] == report["blocks"], (
                f"[{env_label}] {web} and its report diverge")
            if web=="returns_data.js":
                assert parsed["calibration"]==report["calibration"]
                assert set(parsed["calibration"]["result"]["decisions"])=={"Cal1","Track"}
            if web=="selective_data.js":
                assert {k:len(v) for k,v in parsed["snapshots"].items()}=={"067":120,"068":40,"069":40}
            if web=="deployment_data.js":
                assert len(parsed["snapshots"])==160 and parsed["activeReadoutOnly"]
                assert parsed["blocks"]["071"]["verification"]["scoreRows"]==6400
                assert len(parsed["compactRows"])==parsed["blocks"]["072"]["verification"]["scoreRows"]==1440
        assert len(rebuilt_summary["v080PartnerStudies"]["studies"]) == 27

    # 2. Paired comparison against THIS archive's own bundled baseline (never borrowing a newer version!)
    bundled_exp_path = bundled_snapshot_dir / "data/experiment_data.js"
    assert bundled_exp_path.exists(), f"[{env_label}] Archive bundle missing paired reference data/experiment_data.js!"
    bundled_exp_js = parse_experiment_data_js(bundled_exp_path.read_text(encoding="utf-8"))
    if allow_cross_eol_raw_sha:
        assert_json_equal_with_tol(
            strip_raw_results_sha(rebuilt_exp_js),
            strip_raw_results_sha(bundled_exp_js),
            float_tol=float_tol,
            path="rebuilt_vs_bundled_exp_js",
        )
    else:
        assert_json_equal_with_tol(rebuilt_exp_js, bundled_exp_js, float_tol=float_tol, path="rebuilt_vs_bundled_exp_js")

    # 3. Compare EVERY bundled chart SVG, CSV, & demo_snapshot.js byte-for-byte (LF-normalized) against archive's own baseline;
    #    AND for legacy archives lacking bundled CSVs, cross-verify CSV row contents numerically against parsed experiment_data.js!
    for rel in expected_outputs:
        ref_file = bundled_snapshot_dir / rel
        if rel in ("reports/summary.json", "data/experiment_data.js"):
            continue
        if ref_file.exists():
            t_reb = (restore_dir / rel).read_text(encoding="utf-8").replace("\r\n", "\n")
            t_ref = ref_file.read_text(encoding="utf-8").replace("\r\n", "\n")
            assert t_reb == t_ref, f"[{env_label}] Rebuilt artifact '{rel}' differs from archive's bundled baseline!"
        elif rel.endswith(".csv"):
            with open(restore_dir / rel, "r", encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
            assert len(rows) > 0, f"[{env_label}] Legacy CSV '{rel}' has 0 rows!"
            if rel == "reports/forgetting_pairs.csv" and "forgetting" in bundled_exp_js:
                assert len(rows) == bundled_exp_js["forgetting"]["nPairs"], f"[{env_label}] forgetting_pairs.csv row count mismatch"
                csv_mean_diff = sum(float(r["diff_5000"]) for r in rows) / len(rows)
                exp_mean_diff = float(bundled_exp_js["forgetting"]["primaryDiff5000"]["mean"])
                assert abs(csv_mean_diff - exp_mean_diff) < 1e-5, (
                    f"[{env_label}] Legacy CSV '{rel}' diff_5000 mean {csv_mean_diff:.6f} != summary {exp_mean_diff:.6f}"
                )
            elif rel == "reports/forgetting_factorial_pairs.csv" and "forgettingFactorial" in bundled_exp_js:
                assert len(rows) == bundled_exp_js["forgettingFactorial"]["nPairs"]
                csv_mean = sum(float(r["interaction_5000"]) for r in rows) / len(rows)
                exp_mean = float(bundled_exp_js["forgettingFactorial"]["primaryInteraction5000"]["mean"])
                assert abs(csv_mean - exp_mean) < 1e-5, (
                    f"[{env_label}] Legacy CSV '{rel}' interaction_5000 mean {csv_mean:.6f} != summary {exp_mean:.6f}"
                )
            elif rel == "reports/forgetting_mechanisms_pairs.csv" and "forgettingMechanisms" in bundled_exp_js:
                assert len(rows) == bundled_exp_js["forgettingMechanisms"]["nPairs"]
                csv_mean = sum(float(r["E_minus_B_5000"]) for r in rows) / len(rows)
                exp_mean = float(bundled_exp_js["forgettingMechanisms"]["primaryDiffEB5000"]["mean"])
                assert abs(csv_mean - exp_mean) < 1e-5, (
                    f"[{env_label}] Legacy CSV '{rel}' E_minus_B_5000 mean {csv_mean:.6f} != summary {exp_mean:.6f}"
                )
            elif rel == "reports/main_pairs.csv" and "main" in bundled_exp_js:
                k8_rows = [r for r in rows if int(r["K"]) == 8]
                assert len(k8_rows) == bundled_exp_js["main"]["byK"]["8"]["ownMean"]["n"]
                csv_own = sum(float(r["ownMean"]) for r in k8_rows) / len(k8_rows)
                exp_own = float(bundled_exp_js["main"]["byK"]["8"]["ownMean"]["mean"])
                assert abs(csv_own - exp_own) < 1e-5, (
                    f"[{env_label}] Legacy CSV '{rel}' K=8 ownMean {csv_own:.6f} != summary {exp_own:.6f}"
                )


def verify_mode_output_content(run_dir: Path, expected_mode: str, expected_experiment: str, expected_count: int) -> None:
    """Prevent 'exit code 0 with wrong mode/content': inspect results.json & manifest directly."""
    res_p = run_dir / "results.json"
    man_p = run_dir / "run_manifest.json"
    assert res_p.exists() and man_p.exists(), f"Missing results/manifest in {run_dir}"
    man = json.loads(man_p.read_text(encoding="utf-8"))
    res = json.loads(res_p.read_text(encoding="utf-8"))
    assert man.get("mode") == expected_mode, f"Manifest mode mismatch: got {man.get('mode')!r}, expected {expected_mode!r}"
    assert res.get("mode") == expected_mode, f"Results mode mismatch: got {res.get('mode')!r}, expected {expected_mode!r}"
    recs = res.get("records") or {}
    assert len(recs) == expected_count, f"Record count mismatch: got {len(recs)}, expected {expected_count}"
    for k, r in recs.items():
        assert r.get("experiment") == expected_experiment, (
            f"Record {k!r} experiment mismatch: got {r.get('experiment')!r}, expected {expected_experiment!r}"
        )


def verify_restore_from_source(source_root: Path, ver_name: str, env_label: str) -> None:
    v_dir = source_root / "versions" / ver_name
    manifest_path = v_dir / "manifest.json"
    zip_path = v_dir / "source_bundle.zip"
    assert manifest_path.exists() and zip_path.exists(), f"[{env_label}] Missing version archive {v_dir}"

    meta = json.loads(manifest_path.read_text(encoding="utf-8"))
    # Binary ZIP archive ALWAYS verified by raw-byte SHA-256!
    assert sha256_file(zip_path) == meta["bundleSha256"], f"[{env_label}] Bundle ZIP binary SHA-256 mismatch!"

    tmp_base = ROOT / ".tmp"
    tmp_base.mkdir(parents=True, exist_ok=True)
    restore_dir = Path(tempfile.mkdtemp(prefix=f"restore_v{ver_name}_{env_label}_", dir=str(tmp_base)))
    bundled_ref = Path(tempfile.mkdtemp(prefix=f"bundle_ref_v{ver_name}_{env_label}_", dir=str(tmp_base)))
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(restore_dir)
            zf.extractall(bundled_ref)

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
                    "scripts/qa_browser_v050.py",
                    "scripts/qa_browser_v060.py",
                    "scripts/qa_browser_v070.py",
                    "scripts/run_browser_tests.py",
                }:
                    for bad in FORBIDDEN_SUBSTRINGS:
                        assert bad not in txt, f"[{env_label}] Forbidden string {bad!r} leaked in public file {rel}"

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

        has_q27 = "runs/010/results.json" in runs_index
        has_q34 = "runs/011/results.json" in runs_index
        has_q44 = "runs/016/results.json" in runs_index and "runs/017/results.json" in runs_index
        has_v070 = "runs/024/results.json" in runs_index and "runs/026/results.json" in runs_index
        has_v080 = "runs/046/results.json" in runs_index
        if int(ver_name) >= 8:
            assert has_v080 and all(f"runs/{i:03d}/results.json" in runs_index for i in range(46,73)), "Incomplete 0.8 evidence"
            assert all(name in meta["files"] for name in [*Q61_EXTRA_FILES, "partners.html", "returns.html"])
        expected_outputs = (
            list(BASELINE_16_FILES)
            + (list(Q27_EXTRA_FILES) if has_q27 else [])
            + (list(Q34_EXTRA_FILES) if has_q34 else [])
            + (list(Q44_EXTRA_FILES) if has_q44 else [])
            + (list(Q53_EXTRA_FILES) if has_v070 else [])
            + (list(Q61_EXTRA_FILES) if has_v080 else [])
        )
        for rel in expected_outputs:
            p = restore_dir / rel
            if p.exists():
                p.unlink()

        if has_q44 and (restore_dir / "scripts/verify_q43_confirmation_independent.py").exists():
            for q43_rel in ("reports/q43_confirmation_results.json", "reports/q43_confirmation_pairs.csv"):
                qp = restore_dir / q43_rel
                if qp.exists():
                    qp.unlink()
            q43_cmd = [sys.executable, "-S", "scripts/verify_q43_confirmation_independent.py"]
            if "--write-default" in (restore_dir / "scripts/verify_q43_confirmation_independent.py").read_text(encoding="utf-8"):
                q43_cmd.append("--write-default")
            p_q43 = subprocess.run(
                q43_cmd,
                cwd=str(restore_dir), text=True, capture_output=True, check=False,
            )
            assert p_q43.returncode == 0, f"[{env_label}] Q43 independent rebuild failed:\n{p_q43.stdout}\n{p_q43.stderr}"

        if has_v070:
            # Blank-slate clean-room rebuild of all v0.7.0 Q50-Q53 derived reports & CSVs directly from archived raw runs!
            for v7_rel in (
                "reports/q50_block1_p50_confirm.json", "reports/q50_block1_pairs.csv",
                "reports/q51_block2_screening.json", "reports/q51_block2_screening.csv",
                "reports/q51_block3_confirm.json", "reports/q51_block3_pairs.csv",
                "reports/q52_return_and_switching.json", "reports/q53_boundaries.json",
            ):
                vp = restore_dir / v7_rel
                if vp.exists():
                    vp.unlink()
            v7_rebuilds = [
                [sys.executable, "-S", "scripts/verify_q50_block1_independent.py", "--out", "reports/q50_block1_p50_confirm.json", "--pairs-csv", "reports/q50_block1_pairs.csv"],
                [sys.executable, "-S", "scripts/analyze_q51_block2_screen.py", "--out", "reports/q51_block2_screening.json", "--csv", "reports/q51_block2_screening.csv"],
                [sys.executable, "-S", "scripts/verify_q51_block3_independent.py", "--out", "reports/q51_block3_confirm.json", "--pairs-csv", "reports/q51_block3_pairs.csv"],
            ]
            if "runs/027/results.json" in runs_index and "runs/028/results.json" in runs_index:
                v7_rebuilds.append([sys.executable, "-S", "scripts/verify_q52_block4_independent.py", "--out", "reports/q52_return_and_switching.json"])
            if "runs/029/results.json" in runs_index and "runs/030/results.json" in runs_index:
                v7_rebuilds.append([sys.executable, "-S", "scripts/verify_q53_boundaries_independent.py", "--out", "reports/q53_boundaries.json"])
            if "runs/041/results.json" in runs_index and (restore_dir / "scripts/verify_y12b_confirm_independent.py").exists():
                p41 = restore_dir / "reports/y12b_local_norm_confirm.json"
                if p41.exists():
                    p41.unlink()
                v7_rebuilds.append([sys.executable, "-S", "scripts/verify_y12b_confirm_independent.py", "--run-dir", "runs/041", "--out", "reports/y12b_local_norm_confirm.json"])
            if "runs/043/results.json" in runs_index and (restore_dir / "scripts/verify_y13b_confirm_independent.py").exists():
                p43 = restore_dir / "reports/y13b_norm1000_lr10_confirm.json"
                if p43.exists():
                    p43.unlink()
                v7_rebuilds.append([sys.executable, "-S", "scripts/verify_y13b_confirm_independent.py", "--run-dir", "runs/043", "--out", "reports/y13b_norm1000_lr10_confirm.json"])
            for rcmd in v7_rebuilds:
                pr7 = subprocess.run(rcmd, cwd=str(restore_dir), text=True, capture_output=True, check=False)
                assert pr7.returncode == 0, f"[{env_label}] v0.7.0 blank-slate rebuild failed ({rcmd}):\n{pr7.stdout}\n{pr7.stderr}"

        if has_v080:
            # The bundled inputs were removed above. Use the four raw builders in
            # empty destinations, with no CSV or viewer cache to copy.
            for builder,expected_count in (("build_bilateral_release.py",4),("build_returns.py",3),("build_selective.py",3),
                                           ("build_deployment.py",4)):
                cold = restore_dir / ".tmp" / (builder + "-cold")
                proc = subprocess.run([sys.executable,"-S","-u","scripts/"+builder,"--out-dir",str(cold)],
                                      cwd=restore_dir, text=True, capture_output=True, timeout=600)
                if proc.returncode:
                    raise RuntimeError(f"[{env_label}] {builder} failed {proc.stdout[-500:]} {proc.stderr[-2000:]}")
                made = [p for p in cold.rglob("*") if p.is_file()]
                assert len(made) == expected_count, f"Cold reconstruction omitted data from {builder}"
                for file in made:
                    rel = file.relative_to(cold).as_posix()
                    dest = restore_dir / rel
                    assert rel in Q61_EXTRA_FILES and not dest.exists(), f"Unexpected artifact {rel}"
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(file,dest)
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
        if has_q34:
            cmd.extend(["--forgetting-mechanisms", "runs/011"])
            for flag_name, run_rel in [
                ("--ext-g2", "runs/012"),
                ("--ext-repl", "runs/013"),
                ("--ext-k4", "runs/014"),
                ("--ext-noise", "runs/015"),
            ]:
                if f"{run_rel}/results.json" in runs_index:
                    cmd.extend([flag_name, run_rel])

        proc = subprocess.run(cmd, cwd=str(restore_dir), text=True, capture_output=True, check=False)
        assert proc.returncode == 0, f"[{env_label}] report.py rebuild failed:\n{proc.stdout}\n{proc.stderr}"

        verify_rebuilt_outputs_against_bundle(
            restore_dir,
            bundled_ref,
            expected_outputs,
            env_label,
            allow_cross_eol_raw_sha=(env_label != "working_copy"),
        )
        # Also verify explicit portable derivedOutputsLfSha256 manifest hashes (for archive v006+)
        derived_lf = meta.get("derivedOutputsLfSha256") or {}
        for d_rel, d_expected_lf in derived_lf.items():
            if d_rel in ("reports/summary.json", "data/experiment_data.js"):
                # Already fully JSON-parsed & verified field-by-field (tol=1e-13, summary==exp_js exact) above;
                # raw LF-SHA256 can differ by 5e-15 ULP between scipy vs stdlib t_crit_95 or cross-EOL raw resultsSha256.
                continue
            dp = restore_dir / d_rel
            assert dp.exists(), f"[{env_label}] Missing derived manifest artifact: {d_rel}"
            actual_lf = sha256_bytes(dp.read_bytes().replace(b"\r\n", b"\n"))
            assert actual_lf == d_expected_lf, f"[{env_label}] Derived LF-SHA256 mismatch on '{d_rel}'"

        # Open restored index.html in real Headless Chrome & check rendered values match parsed summary!
        rebuilt_summary = json.loads((restore_dir / "reports/summary.json").read_text(encoding="utf-8"))
        browser = find_browser()
        with CDPSession(browser, (restore_dir / "index.html").as_uri(), 1440, 900) as cdp:
            cdp.wait_ui_ready()
            st = cdp.eval_js("window.__SIGNALLAB_UI__.getStateSummary()")
            assert st["episodesA"] == 15000 and st["K"] == 8 and st["cross"]["AA"] > 0.99
            cdp.eval_js("document.querySelector('#batch-tabs [data-tab=\"forgetting\"]').click();")
            fg_txt = cdp.eval_js("document.getElementById('batch-panel-body').textContent")
            exp_fg_5k = f"{rebuilt_summary['forgetting']['primaryDiff5000']['mean']*100:+.1f}"
            assert exp_fg_5k in fg_txt and "20/20" in fg_txt, f"[{env_label}] Q19 tab missing {exp_fg_5k}"
            if has_q27:
                cdp.eval_js("document.querySelector('#batch-tabs [data-tab=\"factorial\"]').click();")
                ff_txt = cdp.eval_js("document.getElementById('batch-panel-body').textContent")
                exp_ff_5k = f"{rebuilt_summary['forgettingFactorial']['primaryInteraction5000']['mean']*100:+.2f}"
                assert exp_ff_5k in ff_txt, f"[{env_label}] Q27 tab missing {exp_ff_5k}"
            if has_q34:
                cdp.eval_js("document.querySelector('#batch-tabs [data-tab=\"mechanisms\"]').click();")
                fm_txt = cdp.eval_js("document.getElementById('batch-panel-body').textContent")
                exp_fm_5k = f"{rebuilt_summary['forgettingMechanisms']['primaryDiffEB5000']['mean']*100:+.2f}"
                assert exp_fm_5k in fm_txt, f"[{env_label}] Q34 tab missing {exp_fm_5k}"
            if has_q44:
                cdp.eval_js("document.querySelector('#batch-tabs [data-tab=\"retention\"]').click();")
                rt_txt = cdp.eval_js("document.getElementById('batch-panel-body').textContent")
                exp_g1 = f"{rebuilt_summary['v060RetentionStudies']['q43']['dualGatesAt5000']['gate1_origMeanGainVsE']['mean']*100:+.2f}"
                assert exp_g1 in rt_txt and "SINGLE_SIDE_PROTECTED_ONLY" in rt_txt, f"[{env_label}] v0.6.0 retention tab missing {exp_g1}"
            if has_v070:
                cdp.eval_js("document.querySelector('#batch-tabs [data-tab=\"v070\"]').click();")
                v7_txt = cdp.eval_js("document.getElementById('batch-panel-body').textContent")
                exp_v7 = rebuilt_summary["v070BilateralStudies"]["q50_block1"]["verdict"]
                assert exp_v7 in v7_txt, f"[{env_label}] v0.7.0 tab missing {exp_v7}"
            assert len(cdp.console_errors) == 0 and len(cdp.exceptions) == 0, f"[{env_label}] Browser errors: {cdp.console_errors} {cdp.exceptions}"

            if has_v080:
                cdp.eval_js("document.getElementById('tab-v080').click()")
                gtxt=cdp.eval_js("document.getElementById('partner-guide').textContent")
                primary=rebuilt_summary["v080PartnerStudies"]["primary"]
                assert f"{100*primary['scores']['Keep65']['W']:.2f}%" in gtxt and "Keep65" in gtxt
                assert cdp.eval_js("document.getElementById('guide-case').options.length")==6
                assert not cdp.console_errors and not cdp.exceptions
        if has_v080:
            import time
            for name, selector, expected_value in (
                ("partners.html", "#candidate", "Keep65"), ("returns.html","#scenario","063")
            ):
                with CDPSession(browser, (restore_dir / name).as_uri(), 390, 844) as page:
                    page.set_viewport(390,844,mobile=True)
                    for _ in range(100):
                        if page.eval_js(f"document.querySelector('{selector}')?.value") == expected_value:
                            break
                        time.sleep(.1)
                    else:
                        raise AssertionError(f"[{env_label}] Missing study control in {name}")
                    assert page.eval_js("document.documentElement.scrollWidth<=document.documentElement.clientWidth")
                    if name=="partners.html":
                        assert page.eval_js("document.getElementById('deploy-mode')?.value")=="both"
                    assert not page.exceptions and not page.console_errors
        print(
            f"[RESTORE:{env_label}] PASS — v{ver_name} ({len(meta['files'])} bundled, "
            f"{len(runs_index)} runs verified via {hash_modes}, {len(expected_outputs)}/{len(expected_outputs)} paired & parsed, Chrome 0 errors)"
        )
    finally:
        shutil.rmtree(restore_dir, ignore_errors=True)
        shutil.rmtree(bundled_ref, ignore_errors=True)


def run_negative_detection_tests(ver_name: str) -> None:
    """
    Q32 4 Negative-Detection Self-Tests proving false-green cannot slip past our verifier:
      1. Deleting 1 expected rebuilt artifact -> MUST FAIL
      2. Altering 1 numeric value in data/experiment_data.js (keeping all keywords) -> MUST FAIL
      3. Altering 1 digit in runs/009/results.json -> MUST FAIL
      4. Simulated exit-0 run with wrong mode/experiment type -> MUST FAIL
    """
    v_dir = ROOT / "versions" / ver_name
    meta = json.loads((v_dir / "manifest.json").read_text(encoding="utf-8"))
    zip_path = v_dir / "source_bundle.zip"
    tmp_base = ROOT / ".tmp"
    tmp_base.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="q32_negatives_", dir=str(tmp_base)))
    try:
        # Prepare a valid extracted copy + summary.json
        base_ok = tmp_dir / "base_ok"
        ref_ok = tmp_dir / "ref_ok"
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(base_ok)
            zf.extractall(ref_ok)
        exp_obj = parse_experiment_data_js((base_ok / "data/experiment_data.js").read_text(encoding="utf-8"))
        (base_ok / "reports/summary.json").write_text(json.dumps(exp_obj, indent=2), encoding="utf-8")
        # Populate minimal placeholder CSVs for expected_outputs list check
        expected_outputs = list(BASELINE_16_FILES)
        for rel in expected_outputs:
            p = base_ok / rel
            if not p.exists():
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("placeholder\n", encoding="utf-8")

        # Negative 1: Delete 1 expected file -> MUST FAIL
        neg1 = tmp_dir / "neg1"
        shutil.copytree(base_ok, neg1)
        (neg1 / "reports/forgetting_pairs.csv").unlink()
        caught1 = False
        try:
            verify_rebuilt_outputs_against_bundle(neg1, ref_ok, expected_outputs, "neg1", allow_cross_eol_raw_sha=False)
        except AssertionError:
            caught1 = True
        assert caught1, "Negative 1 FAILED: deleted expected file was not detected!"

        # Negative 2: Alter 1 numeric value in data/experiment_data.js (preserving ALL keywords!) -> MUST FAIL
        neg2 = tmp_dir / "neg2"
        shutil.copytree(base_ok, neg2)
        js_txt = (neg2 / "data/experiment_data.js").read_text(encoding="utf-8")
        tampered_obj = parse_experiment_data_js(js_txt)
        tampered_obj["forgetting"]["primaryDiff5000"]["mean"] = 0.123456
        (neg2 / "data/experiment_data.js").write_text(
            "/* tampered */\nwindow.SIGNALLAB_EXPERIMENTS = " + json.dumps(tampered_obj) + ";\n",
            encoding="utf-8",
        )
        (neg2 / "reports/summary.json").write_text(json.dumps(tampered_obj, indent=2), encoding="utf-8")
        caught2 = False
        try:
            verify_rebuilt_outputs_against_bundle(neg2, ref_ok, expected_outputs, "neg2", allow_cross_eol_raw_sha=True)
        except AssertionError:
            caught2 = True
        assert caught2, "Negative 2 FAILED: altered numeric value inside experiment_data.js was not detected!"

        # Negative 3: Alter 1 digit in runs/009/results.json -> MUST FAIL
        target_rel = "runs/009/results.json"
        info = meta["runsIndex"][target_rel]
        tampered_run = tmp_dir / "tampered_009.json"
        txt = (ROOT / target_rel).read_text(encoding="utf-8")
        idx = txt.find("0.99")
        assert idx > 0
        tampered_run.write_text(txt[:idx] + "0.98" + txt[idx + 4:], encoding="utf-8")
        caught3 = False
        try:
            verify_portable_hash(tampered_run, target_rel, info["sha256"], info.get("lfSha256"))
        except AssertionError:
            caught3 = True
        assert caught3, "Negative 3 FAILED: 1-digit input tamper was not rejected!"

        # Negative 4: Simulated command exit-0 that wrote wrong mode/experiment type -> MUST FAIL
        wrong_mode_dir = tmp_dir / "wrong_mode"
        wrong_mode_dir.mkdir()
        (wrong_mode_dir / "run_manifest.json").write_text(json.dumps({"mode": "smoke"}), encoding="utf-8")
        (wrong_mode_dir / "results.json").write_text(
            json.dumps({"mode": "smoke", "records": {"k0": {"experiment": "pair_swap"}}}),
            encoding="utf-8",
        )
        caught4 = False
        try:
            verify_mode_output_content(wrong_mode_dir, "forgetting", "forgetting", 1)
        except AssertionError:
            caught4 = True
        assert caught4, "Negative 4 FAILED: wrong-mode exit-0 output was not detected!"

        # Negative 5: Alter 1 single number inside a CSV (reports/forgetting_pairs.csv) -> MUST FAIL (both bundled and legacy paths!)
        neg5 = tmp_dir / "neg5"
        shutil.copytree(base_ok, neg5)
        fg_csv_p = neg5 / "reports/forgetting_pairs.csv"
        if not fg_csv_p.exists() or fg_csv_p.read_text(encoding="utf-8").strip() == "placeholder":
            # Build a realistic 20-row CSV with one tampered diff_5000 value (+0.10 higher)
            n_p = exp_obj["forgetting"]["nPairs"]
            m_d = float(exp_obj["forgetting"]["primaryDiff5000"]["mean"])
            lines_csv = ["pairIndex,diff_5000"] + [f"{i},{m_d + (0.20 if i == 0 else 0.0):.6f}" for i in range(n_p)]
            fg_csv_p.write_text("\n".join(lines_csv) + "\n", encoding="utf-8")
        else:
            c_txt = fg_csv_p.read_text(encoding="utf-8")
            c_lines = c_txt.splitlines()
            cols = c_lines[1].split(",")
            cols[-1] = "0.123456"
            c_lines[1] = ",".join(cols)
            fg_csv_p.write_text("\n".join(c_lines) + "\n", encoding="utf-8")
        caught5 = False
        try:
            verify_rebuilt_outputs_against_bundle(
                neg5, ref_ok,
                ["reports/summary.json", "data/experiment_data.js", "reports/forgetting_pairs.csv"],
                "neg5", allow_cross_eol_raw_sha=True,
            )
        except AssertionError as exc5:
            caught5 = "forgetting_pairs.csv" in str(exc5)
        assert caught5, "Negative 5 FAILED: 1-number CSV tamper was not detected!"

        print(f"[RESTORE:negatives] PASS — all 5 negative-detection checks caught (missing file, altered web number, 1-digit input tamper, wrong-mode exit-0, 1-number CSV tamper)")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def run_three_env_verification(ver_name: str) -> int:
    # 1. Working copy
    verify_restore_from_source(ROOT, ver_name, "working_copy")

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
            verify_restore_from_source(git_dir, ver_name, "git_lf_export")

        # 2b. Candidate working copy converted strictly to LF
        cand_lf = env_tmp / "candidate_lf"
        shutil.copytree(ROOT / "versions" / ver_name, cand_lf / "versions" / ver_name)
        meta = json.loads((ROOT / "versions" / ver_name / "manifest.json").read_text(encoding="utf-8"))
        for rel in meta.get("runsIndex", {}):
            dst = cand_lf / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / rel, dst)
        convert_tree_line_endings(cand_lf / "runs", to_crlf=False)
        verify_restore_from_source(cand_lf, ver_name, "candidate_lf")

        # 3. Simulated CRLF checkout of candidate working copy
        cand_crlf = env_tmp / "candidate_crlf"
        shutil.copytree(cand_lf, cand_crlf)
        convert_tree_line_endings(cand_crlf / "runs", to_crlf=True)
        verify_restore_from_source(cand_crlf, ver_name, "candidate_crlf")

        # 4. All 4 negative-detection checks
        run_negative_detection_tests(ver_name)
        return 0
    finally:
        shutil.rmtree(env_tmp, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Clean-room archive restore & cross-line-ending verifier (Q32)")
    parser.add_argument("version", nargs="?", default="004")
    parser.add_argument("--test-line-endings", action="store_true")
    args = parser.parse_args()
    if args.test_line_endings:
        return run_three_env_verification(args.version)
    verify_restore_from_source(ROOT, args.version, "working_copy")
    run_negative_detection_tests(args.version)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
