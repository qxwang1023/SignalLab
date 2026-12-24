"""
Isolated Interrupt/Resume Deduplication and STOP_REQUESTED Safe-Shutdown Test (Q21 hardened).

Strict invariants:
- NEVER touches outer workspace `STOP_REQUESTED` or real `runs/`.
- Copies minimal runner files into a unique temporary project workspace under `.tmp/`
  so even if the user has placed a `STOP_REQUESTED` file in the real workspace root,
  this test still runs completely (NEVER skipping as pass!) and preserves the outer
  `STOP_REQUESTED` byte-for-byte across normal, failure, and early-exit paths.
- Cleans up ONLY the unique temporary directory it created.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTER_STOP = ROOT / "STOP_REQUESTED"


def outer_stop_snapshot() -> tuple[bool, str | None]:
    if not OUTER_STOP.exists():
        return False, None
    return True, hashlib.sha256(OUTER_STOP.read_bytes()).hexdigest()


def main() -> int:
    outer_before = outer_stop_snapshot()
    tmp_parent = ROOT / ".tmp"
    tmp_parent.mkdir(parents=True, exist_ok=True)
    iso = Path(tempfile.mkdtemp(prefix="stop_resume_iso_", dir=str(tmp_parent)))

    try:
        (iso / "scripts").mkdir(parents=True)
        for rel in ("experiment.py", "scripts/signallab_py.py", "scripts/run_validation.py"):
            shutil.copy2(ROOT / rel, iso / rel)

        iso_stop = iso / "STOP_REQUESTED"
        iso_run = iso / "runs" / "iso_resume_test"
        iso_cfg = iso / "cfg.json"

        cfg = {
            "methodName": "resume_test",
            "episodesPerTeam": 1000,
            "readaptEpisodes": 0,
            "readaptCheckpoints": [],
            "trainCheckpoints": [0, 500, 1000],
            "mcEvalEpisodes": 200,
            "KList": [4],
            "numSeedPairs": 3,
            "baseSeedA": 9901,
            "baseSeedB": 9951,
            "seedStep": 10,
            "trainer": {"lr": 8.0, "batchSize": 25},
        }
        iso_cfg.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

        # 1. Early-exit path: STOP_REQUESTED inside isolated copy stops safely BEFORE batch 0 and preserves marker
        iso_stop.write_text("ISO_STOP_SENTINEL", encoding="utf-8")
        iso_stop_hash = hashlib.sha256(iso_stop.read_bytes()).hexdigest()
        p1 = subprocess.run(
            [sys.executable, "-u", str(iso / "experiment.py"), "--mode", "smoke", "--config", str(iso_cfg), "--run-dir", str(iso_run), "--minutes", "5", "--resume"],
            cwd=str(iso),
            capture_output=True,
            text=True,
            check=True,
        )
        assert iso_stop.exists(), "Isolated STOP_REQUESTED was unexpectedly deleted!"
        assert hashlib.sha256(iso_stop.read_bytes()).hexdigest() == iso_stop_hash, "Isolated STOP_REQUESTED was altered!"
        assert "STOP_REQUESTED" in p1.stdout, f"Expected STOP_REQUESTED message, got: {p1.stdout}"
        assert outer_stop_snapshot() == outer_before, "Outer workspace STOP_REQUESTED changed during early-exit test!"
        print("[PASS] Isolated STOP_REQUESTED stopped cleanly before batch and preserved stop marker.")
        iso_stop.unlink()

        # 2. Normal completion + simulated crash (missing 1 of 3) -> resume fills ONLY missing 1
        p2 = subprocess.run(
            [sys.executable, "-u", str(iso / "experiment.py"), "--mode", "smoke", "--config", str(iso_cfg), "--run-dir", str(iso_run), "--minutes", "5", "--resume"],
            cwd=str(iso),
            capture_output=True,
            text=True,
            check=True,
        )
        res_path = iso_run / "results.json"
        data = json.loads(res_path.read_text(encoding="utf-8"))
        assert len(data["records"]) == 3, f"Expected 3 records, got {len(data['records'])}"
        keys = sorted(data["records"].keys())
        del data["records"][keys[-1]]
        res_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

        p3 = subprocess.run(
            [sys.executable, "-u", str(iso / "experiment.py"), "--mode", "smoke", "--config", str(iso_cfg), "--run-dir", str(iso_run), "--minutes", "5", "--resume"],
            cwd=str(iso),
            capture_output=True,
            text=True,
            check=True,
        )
        assert "newly_run=1, skipped=2, total=3" in p3.stdout, f"Unexpected resume output: {p3.stdout}"
        assert outer_stop_snapshot() == outer_before, "Outer workspace STOP_REQUESTED changed during resume test!"
        print("[PASS] Interrupt/resume verified: newly_run=1, skipped=2, total=3.")

        # 3. Re-run idempotency (newly_run=0, skipped=3, total=3)
        p4 = subprocess.run(
            [sys.executable, "-u", str(iso / "experiment.py"), "--mode", "smoke", "--config", str(iso_cfg), "--run-dir", str(iso_run), "--minutes", "5", "--resume"],
            cwd=str(iso),
            capture_output=True,
            text=True,
            check=True,
        )
        assert "newly_run=0, skipped=3, total=3" in p4.stdout, f"Unexpected idempotency output: {p4.stdout}"
        print("[PASS] Re-run idempotency verified: newly_run=0, skipped=3, total=3.")

        # 4. Failure path (non-resume overwrite rejected) also leaves outer STOP_REQUESTED & isolated files untouched
        res_hash_before = hashlib.sha256(res_path.read_bytes()).hexdigest()
        p5 = subprocess.run(
            [sys.executable, "-u", str(iso / "experiment.py"), "--mode", "smoke", "--config", str(iso_cfg), "--run-dir", str(iso_run), "--minutes", "5"],
            cwd=str(iso),
            capture_output=True,
            text=True,
            check=False,
        )
        assert p5.returncode != 0, "Non-resume overwrite should fail!"
        assert hashlib.sha256(res_path.read_bytes()).hexdigest() == res_hash_before, "Failure path modified results.json!"
        assert outer_stop_snapshot() == outer_before, "Outer workspace STOP_REQUESTED changed during failure test!"
        print("[PASS] Failure path preserved isolated results and outer STOP_REQUESTED untouched.")
        return 0
    finally:
        shutil.rmtree(iso, ignore_errors=True)
        assert outer_stop_snapshot() == outer_before, "Cleanup modified outer workspace STOP_REQUESTED!"


if __name__ == "__main__":
    raise SystemExit(main())
