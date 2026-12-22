"""
Verify interrupt/resume deduplication and STOP_REQUESTED safe shutdown
without deleting STOP_REQUESTED or permanently blocking later manual runs.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STOP_FILE = ROOT / "STOP_REQUESTED"
TMP_RUN = ROOT / "runs" / "000_resume_test"
TMP_CFG = TMP_RUN / "cfg.json"


def main() -> int:
    if STOP_FILE.exists():
        print("STOP_REQUESTED already exists in workspace; skipping destructive test to respect user stop signal.")
        return 0

    if TMP_RUN.exists():
        shutil.rmtree(TMP_RUN)
    TMP_RUN.mkdir(parents=True, exist_ok=True)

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
        "trainer": {"lr": 8.0, "batchSize": 25},
    }
    TMP_CFG.write_text(json.dumps(cfg), encoding="utf-8")

    try:
        # Step 1: Create STOP_REQUESTED and verify experiment stops safely AND preserves STOP_REQUESTED
        STOP_FILE.write_text("", encoding="utf-8")
        p1 = subprocess.run(
            [sys.executable, str(ROOT / "experiment.py"), "--mode", "smoke", "--config", str(TMP_CFG), "--run-dir", str(TMP_RUN), "--minutes", "5", "--resume"],
            capture_output=True,
            text=True,
            check=True,
        )
        assert STOP_FILE.exists(), "STOP_REQUESTED was unexpectedly deleted!"
        assert "STOP_REQUESTED" in p1.stdout, f"Expected STOP_REQUESTED message, got: {p1.stdout}"
        print("[PASS] STOP_REQUESTED stopped cleanly before batch and preserved STOP_REQUESTED file.")
        STOP_FILE.unlink()

        # Step 2: Run with very short budget or run 1st pass normally, then delete 1 record to simulate mid-run crash
        p2 = subprocess.run(
            [sys.executable, str(ROOT / "experiment.py"), "--mode", "smoke", "--config", str(TMP_CFG), "--run-dir", str(TMP_RUN), "--minutes", "5", "--resume"],
            capture_output=True,
            text=True,
            check=True,
        )
        res_path = TMP_RUN / "results.json"
        data = json.loads(res_path.read_text(encoding="utf-8"))
        assert len(data["records"]) == 3, f"Expected 3 records, got {len(data['records'])}"
        # Simulate crash after 2 of 3 records completed
        keys = sorted(data["records"].keys())
        del data["records"][keys[-1]]
        res_path.write_text(json.dumps(data), encoding="utf-8")

        # Step 3: Resume and verify exactly 1 newly run, 2 skipped
        p3 = subprocess.run(
            [sys.executable, str(ROOT / "experiment.py"), "--mode", "smoke", "--config", str(TMP_CFG), "--run-dir", str(TMP_RUN), "--minutes", "5", "--resume"],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "newly_run=1, skipped=2, total=3" in p3.stdout, f"Unexpected resume output: {p3.stdout}"
        print("[PASS] Interrupt/resume verified: skipped 2 completed units, ran 1 remaining unit atomically.")

        # Step 4: Re-run with fresh manual invocation (confirm historical timestamps never block)
        p4 = subprocess.run(
            [sys.executable, str(ROOT / "experiment.py"), "--mode", "smoke", "--config", str(TMP_CFG), "--run-dir", str(TMP_RUN), "--minutes", "5", "--resume"],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "newly_run=0, skipped=3, total=3" in p4.stdout, f"Unexpected idempotency output: {p4.stdout}"
        print("[PASS] Re-run idempotency and manual re-invocation verified.")
        return 0
    finally:
        if STOP_FILE.exists():
            STOP_FILE.unlink()
        shutil.rmtree(TMP_RUN, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
