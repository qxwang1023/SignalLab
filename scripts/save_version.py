"""
Save a reproducible numbered milestone snapshot under versions/NNN/.
Includes source files, configs, tests, SHA-256 manifest (raw bytes + LF-normalized SHA-256
for declared UTF-8 text files), external run index, and changelog note.
Strictly excludes internal prompt/night-loop logs, large raw data, and user paths.
Supports --verify NNN to verify integrity and clean restoration into a temp directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

TEXT_EXTENSIONS = {".py", ".js", ".cjs", ".json", ".csv", ".svg", ".md", ".html", ".css", ".txt"}

PUBLIC_PATHS = [
    "index.html",
    "partners.html",
    "returns.html",
    "experiment.py",
    "experiment.cjs",
    "report.py",
    "report.cjs",
    "README.md",
    "README.zh-CN.md",
    "CHANGELOG.md",
    "src",
    "tests",
    "configs",
    "scripts",
    "data",
    "assets",
    "reports/charts",
    "reports/summary.json",
    "reports/ablation_lr.csv",
    "reports/ablation_anticollapse.csv",
    "reports/main_pairs.csv",
    "reports/readapt_curves.csv",
    "reports/population_groups.csv",
    "reports/noise_pairs.csv",
    "reports/forgetting_pairs.csv",
    "reports/forgetting_factorial_pairs.csv",
    "reports/forgetting_mechanisms_pairs.csv",
    "reports/q42_screening_13arm.csv",
    "reports/q42_screening_pairs.csv",
    "reports/q43_confirmation_pairs.csv",
    "reports/q44_return_retrain_pairs.csv",
    "reports/q14_verification.json",
    "reports/run010_gradient_and_tails.json",
    "reports/run011_gradient_diagnostics.json",
    "reports/run015_gradient_diagnostics.json",
    "reports/b4_sensitivity_and_audit.json",
    "reports/q40_confidence_and_reversibility.json",
    "reports/q42_screening_selection.json",
    "reports/q43_confirmation_results.json",
    "reports/q44_return_retrain_results.json",
    "reports/x1_k4_who_changes_first.json",
    "reports/x2_schedule_decomposition.json",
    "reports/x3_boundary_generalization.json",
    "reports/x4_adversarial_audit.json",
    "reports/x5_bilateral_and_inertia_probe.json",
    "reports/q49_v060_independent_audit.json",
    "reports/q50_block1_p50_confirm.json",
    "reports/q50_block1_pairs.csv",
    "reports/q51_block2_screening.json",
    "reports/q51_block2_screening.csv",
    "reports/q51_block3_confirm.json",
    "reports/q51_block3_pairs.csv",
    "reports/q52_return_and_switching.json",
    "reports/q53_boundaries.json",
    "reports/y1_recoding_and_frontier.json",
    "reports/y2_p50_failure_analysis.json",
    "reports/y3_old_rehearsal.json",
    "reports/y4_switch_sensitivity.json",
    "reports/y5_external_audit.json",
    "reports/y6_gentle_anchor_screen.json",
    "reports/y7_zero_storage_screen.json",
    "reports/y7b_lr_horizon_confirm.json",
    "reports/y8_phase_diagram.json",
    "reports/y9_continual_chain.json",
    "reports/y10_noisy_3cycle.json",
    "reports/y11_gradient_bifurcation.json",
    "reports/y12_norm_clamp.json",
    "reports/y12b_local_norm_confirm.json",
    "reports/y13_norm_control_screen.json",
    "reports/y13b_norm1000_lr10_confirm.json",
    "reports/y13c_stress_test.json",
    "reports/y14_sphere_robustness.json",
    "reports/v070_clean_retrain_spotcheck.json",
    "reports/v080_bilateral.json",
    "reports/v080_directions.csv",
    "reports/v080_switches.csv",
    "reports/v080_returns.json",
    "reports/v080_returns.csv",
    "reports/v080_selective.json",
    "reports/v080_selective.csv",
    "reports/v080_deployment.json",
    "reports/v080_deployment.csv",
    "reports/v080_compact.csv",
    "reports/v080_findings.md",
    "reports/v080_findings.en.md",
]

EXCLUDED_NAMES = {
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
    ".handoff",
    ".tmp",
    "__pycache__",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def lf_sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def is_declared_text(rel_path: str) -> bool:
    return Path(rel_path).suffix.lower() in TEXT_EXTENSIONS


def collect_files() -> list[Path]:
    files: list[Path] = []
    for rel in PUBLIC_PATHS:
        p = ROOT / rel
        if not p.exists():
            continue
        if p.is_file():
            files.append(p)
        else:
            for sub in sorted(p.rglob("*")):
                # Ignore private paths *inside* this checkout. A clean build can itself
                # live under another project's .tmp directory.
                parts = sub.relative_to(ROOT).parts
                if sub.is_file() and not any(part in EXCLUDED_NAMES for part in parts) and sub.suffix != ".pyc":
                    files.append(sub)
    return sorted(set(files))


def next_version_dir() -> Path:
    v_root = ROOT / "versions"
    v_root.mkdir(parents=True, exist_ok=True)
    existing = []
    for d in v_root.iterdir():
        if d.is_dir() and d.name.isdigit():
            existing.append(int(d.name))
    nxt = (max(existing) + 1) if existing else 1
    return v_root / f"{nxt:03d}"


def release_runs():
    """Index only the registered inputs, including early studies used for seed checks."""
    from bilateral_report_bridge import validate_release
    from study_archive import read
    from verify_historical_hashes import verify_history
    verify_history(ROOT)
    validate_release(ROOT)
    required = {*PUBLIC_PATHS, "data/bilateral_data.js", "data/returns_data.js",
                "data/selective_data.js", "data/deployment_data.js",
                "reports/charts/v080_partner_tradeoff.svg", "reports/charts/v080_partner_tradeoff_en.svg"}
    for name in required:
        if not (ROOT / name).exists():
            raise ValueError(f"Missing milestone input {name}")
    old = read(ROOT / "configs/v080_history.json")
    new = read(ROOT / "configs/v080_release.json")["raw"]
    paths = sorted([k for k in old if k.startswith("runs/")] + list(new))
    if len(paths) != len(set(paths)) or any(not (ROOT / k).is_file() for k in paths):
        raise ValueError("Incomplete or duplicated indexed inputs")
    return paths


def create_version(summary: str, runs_index: list[str]) -> Path:
    v_dir = next_version_dir()
    v_dir.mkdir(parents=True, exist_ok=False)
    files = collect_files()
    manifest_raw = {}
    manifest_lf = {}
    zip_path = v_dir / "source_bundle.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            rel = f.relative_to(ROOT).as_posix()
            zf.write(f, arcname=rel)
            manifest_raw[rel] = sha256_file(f)
            if is_declared_text(rel):
                manifest_lf[rel] = lf_sha256_file(f)

    # Index of run artifacts (referenced by relative path + raw sha256 + LF-normalized sha256 for text)
    run_refs = {}
    for r in runs_index:
        rp = ROOT / r
        if rp.exists() and rp.is_file():
            rel = rp.relative_to(ROOT).as_posix()
            entry = {
                "bytes": rp.stat().st_size,
                "sha256": sha256_file(rp),
            }
            if is_declared_text(rel):
                entry["lfSha256"] = lf_sha256_file(rp)
            run_refs[rel] = entry

    derived_lf = {
        rel: h for rel, h in manifest_lf.items()
        if rel.startswith("reports/") or rel.startswith("data/")
    }
    meta = {
        "schemaVersion": "signallab.archive.v2",
        "version": v_dir.name,
        "createdAt": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "summary": summary,
        "fileCount": len(manifest_raw),
        "bundleSha256": sha256_file(zip_path),
        "textNormalizationRule": "Raw byte SHA-256 preserved for ZIP archive and binary files; declared UTF-8 text files additionally verified via LF-normalized SHA-256 (CRLF -> LF).",
        "textExtensions": sorted(TEXT_EXTENSIONS),
        "runsIndex": run_refs,
        "derivedOutputsLfSha256": derived_lf,
        "files": manifest_raw,
        "filesLfSha256": manifest_lf,
    }
    with open(v_dir / "manifest.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    with open(v_dir / "CHANGES.md", "w", encoding="utf-8", newline="\n") as f:
        f.write(f"# Version {v_dir.name}\n\n")
        f.write(f"- Created: `{meta['createdAt']}`\n")
        f.write(f"- Summary: {summary}\n")
        f.write(f"- Files bundled: {len(manifest_raw)}\n")
        f.write(f"- Bundle SHA-256: `{meta['bundleSha256']}`\n")
        if run_refs:
            f.write("- Referenced runs:\n")
            for k, v in run_refs.items():
                lf_note = f", lfSha256 `{v['lfSha256'][:16]}...`" if "lfSha256" in v else ""
                f.write(f"  - `{k}` ({v['bytes']} bytes, sha256 `{v['sha256'][:16]}...`{lf_note})\n")

    print(f"[VERSION] Created versions/{v_dir.name}/ ({len(manifest_raw)} files, bundle {zip_path.stat().st_size} bytes)")
    return v_dir


def verify_version(ver_name: str) -> None:
    v_dir = ROOT / "versions" / ver_name
    meta = json.loads((v_dir / "manifest.json").read_text(encoding="utf-8"))
    zip_path = v_dir / "source_bundle.zip"
    actual_bundle_hash = sha256_file(zip_path)
    assert actual_bundle_hash == meta["bundleSha256"], "Bundle SHA-256 mismatch!"

    tmp = Path(tempfile.mkdtemp(prefix=f"signallab_restore_{ver_name}_"))
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmp)
        lf_map = meta.get("filesLfSha256", {})
        for rel, expected_hash in meta["files"].items():
            restored = tmp / rel
            assert restored.exists(), f"Missing restored file: {rel}"
            assert sha256_file(restored) == expected_hash, f"Restored file hash mismatch: {rel}"
            if rel in lf_map:
                assert lf_sha256_file(restored) == lf_map[rel], f"Restored LF hash mismatch: {rel}"
        print(f"[VERIFY] versions/{ver_name}/ restored cleanly to temp dir: {len(meta['files'])}/{len(meta['files'])} files matched SHA-256!")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=str, default="Milestone snapshot")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--runs", nargs="*", default=[])
    selection.add_argument("--full", action="store_true", help="Index all registered historical and 0.8 run inputs")
    parser.add_argument("--verify", type=str, default=None)
    args = parser.parse_args()
    if args.verify:
        verify_version(args.verify)
        return 0
    v_dir = create_version(args.summary, release_runs() if args.full else args.runs)
    verify_version(v_dir.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
