"""Regenerate v0.7 tables in an isolated checkout, without access to reports/.

Y5 exercises a separate browser download using the bundled demo data. Its
result is checked too. Y2 replays selected trajectories. The other studies
use frozen raw inputs, not another training run. Never amend a historical run.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from study_archive import catalog, file_digest, read_study, verified_reports

ROOT = Path(__file__).resolve().parents[1]
CSV = {
    "q50_block1_pairs.csv": "8da9aa57e7b7aa81591878b76022a85a4e305eebadf3836b13747beb7a5baa2f",
    "q51_block2_screening.csv": "d0f23f825a336c0e4899dae9e74deced43f561ab3c80bf3c9cda5a3326834dae",
    "q51_block3_pairs.csv": "eb3fb3aeda8a0c5757a5e597f8e54b5ce85abea72fe04db1c670fcc07a40b41c",
}

# Every command below gets an explicit, initially missing output filename.
CHECKS = [
    ("q49_", "verify_q49_v060_rebuild.py"),
    ("q50_", "verify_q50_block1_independent.py", "--pairs-csv", "q50_block1_pairs.csv"),
    ("q51_block2_", "analyze_q51_block2_screen.py", "--csv", "q51_block2_screening.csv"),
    ("q51_block3_", "verify_q51_block3_independent.py", "--pairs-csv", "q51_block3_pairs.csv"),
    ("q52_", "verify_q52_block4_independent.py"),
    ("q53_", "verify_q53_boundaries_independent.py"),
    ("y1_", "run_y1_recoding_frontier.py"),
    ("y2_", "run_y2_p50_failure_analysis.py"),
    ("y5_", "run_y5_external_audit.py"),
    ("y12b_", "verify_y12b_confirm_independent.py"),
    ("y13b_", "verify_y13b_confirm_independent.py"),
]


def rebuild(work: Path) -> Path:
    for folder in ("configs", "scripts", "src", "assets", "data"):
        shutil.copytree(ROOT / folder, work / folder, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copyfile(ROOT / "index.html", work / "index.html")
    # Copying the raw data also isolates all resume and corruption probes.
    for n in range(1, 46):
        folder = f"runs/{n:03d}"
        if (ROOT / folder).is_dir():
            shutil.copytree(ROOT / folder, work / folder)
    index = catalog(work)
    pins = index[0]
    commands = list(CHECKS)
    for label, pin in pins["runs"].items():
        name = f"runs/{label}"
        read_study(work / name, int(label), root=work, index=index)
        if int(label) >= 31 and label not in ("041", "043"):
            prefix = pin["runner"].split("_")[1] + "_"
            commands.append((prefix, pin["runner"], "--run-dir", name, "--resume"))
    out = work / "reports"
    out.mkdir()
    for prefix, runner, *args in commands:
        if (ROOT / "STOP_REQUESTED").exists():
            raise InterruptedError("STOP_REQUESTED")
        (target,) = [k for k in pins["studies"] if k.startswith(prefix)]
        if (out / target).exists():
            raise ValueError(f"Unexpected prior output: {target}")
        args = [f"reports/{a}" if a in CSV else a for a in args]
        flags = [] if prefix == "y5_" else ["-S"]
        print(f"[rebuild] {target}", flush=True)
        proc = subprocess.run([sys.executable, *flags, f"scripts/{runner}", *args, "--out", f"reports/{target}"],
                              cwd=work, capture_output=True, timeout=155)
        if proc.returncode or not (out / target).is_file():
            print((proc.stdout + proc.stderr).decode(errors="replace")[-2200:], file=sys.stderr)
            raise RuntimeError(f"Could not reproduce {target}")
    if {p.name for p in out.iterdir()} != set(pins["studies"]) | set(CSV):
        raise ValueError("Incomplete or unexpected output inventory")
    verified_reports(work, out)
    for name, expected in CSV.items():
        if file_digest(out / name) != expected:
            raise ValueError(f"Changed rows in {name}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, help="Optional empty destination for validated output")
    args = ap.parse_args()
    dest = args.out_dir
    if dest and dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        ap.error("Output must be absent or empty")
    scratch = ROOT / ".tmp"
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="rebuild07-", dir=scratch) as tmp:
        out = rebuild(Path(tmp))
        if dest:
            shutil.copytree(out, dest, dirs_exist_ok=True)
        print("[PASS] Rebuilt all 24 JSON studies and 3 CSVs in a blank reports/ directory.")


if __name__ == "__main__":
    main()
