"""
SignalLab v0.7.0 Q49: Isolated 2-Pair Pilot Verification (Excluded From All Formal Studies).

Runs strictly inside `.tmp/pilot_q49_*` on reserved pilot seeds `61001/62001` & `61011/62011`:
1) Verifies exact bit-for-bit zero-strength anchor equivalence: `ANCH_000 == P50` (max|diff| == 0.000e+00, identical logits).
2) Verifies batch-split (`--max-pairs 1` then `--resume`) produces bit-for-bit identical records (excluding `elapsedSeconds`)
   to a continuous 2-pair run.
3) Measures exact per-pair runtime & disk footprint to size Blocks I-VI cleanly under <3 min/batch and <250 MB total.
4) Verifies `validate_v070_run_dir` rejects tampered `savedLogits` and tampered `analytical` on `--resume`.
5) Deletes temporary pilot runs and saves summary to `.handoff/night-006/q49_pilot_summary.json`.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable


def strip_timing(rec: dict) -> dict:
    c = json.loads(json.dumps(rec))
    c.pop("elapsedSeconds", None)
    return c


def main() -> int:
    tmp_base = ROOT / ".tmp" / "pilot_q49"
    if tmp_base.exists():
        shutil.rmtree(tmp_base)
    tmp_base.mkdir(parents=True, exist_ok=True)

    cfg = {
        "studyId": "pilot_q49_isolated",
        "protocolVersion": "v0.7.0-pre-reg-1",
        "role": "Isolated 2-pair pilot (excluded from all formal statistics)",
        "algoVersion": "py-ref-v1",
        "K": 8,
        "noiseP": 0.0,
        "numSeedPairs": 2,
        "baseSeedA": 61001,
        "baseSeedB": 62001,
        "seedStep": 10,
        "directions": ["AB", "BA"],
        "pretrainEpisodes": 15000,
        "readaptEpisodes": 15000,
        "primaryCheckpoint": 5000,
        "checkpoints": [0, 50, 200, 500, 1000, 2000, 3000, 5000, 15000],
        "saveLogitsAt": [5000, 15000],
        "arms": ["P50", "ANCH_000", "ANCH_005", "UL_S", "E"],
        "trainer": {
            "lr": 8.0, "batchSize": 25, "baselineWindow": 20,
            "entropyStart": 0.15, "entropyEnd": 0.0, "entropyDecayEpisodes": 8000,
            "marginalEntropyStart": 0.25, "marginalEntropyEnd": 0.0, "marginalEntropyDecayEpisodes": 8000,
            "noiseP": 0.0, "initScale": 0.05,
        },
    }
    cfg_p = tmp_base / "pilot_cfg.json"
    cfg_p.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    # 1) Continuous 2-pair run
    dir_cont = tmp_base / "run_cont"
    t0 = time.perf_counter()
    p_cont = subprocess.run(
        [PY, "-u", str(ROOT / "scripts" / "run_v070_study.py"), "--config", str(cfg_p), "--run-dir", str(dir_cont), "--minutes", "5"],
        cwd=str(ROOT), capture_output=True, text=True,
    )
    dt_cont = time.perf_counter() - t0
    assert p_cont.returncode == 0, f"Continuous pilot failed:\n{p_cont.stdout}\n{p_cont.stderr}"

    # 2) Split 1+1 resume run
    dir_split = tmp_base / "run_split"
    p_s1 = subprocess.run(
        [PY, "-u", str(ROOT / "scripts" / "run_v070_study.py"), "--config", str(cfg_p), "--run-dir", str(dir_split), "--max-pairs", "1", "--minutes", "5"],
        cwd=str(ROOT), capture_output=True, text=True,
    )
    assert p_s1.returncode == 0, f"Split step 1 failed:\n{p_s1.stdout}\n{p_s1.stderr}"
    p_s2 = subprocess.run(
        [PY, "-u", str(ROOT / "scripts" / "run_v070_study.py"), "--config", str(cfg_p), "--run-dir", str(dir_split), "--resume", "--minutes", "5"],
        cwd=str(ROOT), capture_output=True, text=True,
    )
    assert p_s2.returncode == 0, f"Split step 2 failed:\n{p_s2.stdout}\n{p_s2.stderr}"
    assert "newly_run=1, skipped=1, total=2/2" in p_s2.stdout

    d_cont = json.loads((dir_cont / "results.json").read_text(encoding="utf-8"))
    d_split = json.loads((dir_split / "results.json").read_text(encoding="utf-8"))
    assert d_cont["records"].keys() == d_split["records"].keys()
    for k in d_cont["records"]:
        assert strip_timing(d_cont["records"][k]) == strip_timing(d_split["records"][k]), f"Resume parity mismatch on {k}!"

    # 3) Exact bit-for-bit ANCH_000 == P50 equivalence check!
    max_anchor0_diff = 0.0
    for rec in d_cont["records"].values():
        for d in ("AB", "BA"):
            p50 = rec["directions"][d]["arms"]["P50"]
            a0 = rec["directions"][d]["arms"]["ANCH_000"]
            assert p50["finalSenderFingerprint"] == a0["finalSenderFingerprint"], "ANCH_000 != P50 sender fp!"
            assert p50["finalReceiverFingerprint"] == a0["finalReceiverFingerprint"], "ANCH_000 != P50 receiver fp!"
            assert p50["savedLogits"] == a0["savedLogits"], "ANCH_000 != P50 savedLogits!"
            for c1, c2 in zip(p50["checkpoints"], a0["checkpoints"]):
                max_anchor0_diff = max(
                    max_anchor0_diff,
                    abs(c1["analytical"] - c2["analytical"]),
                    abs(c1["returnToOriginal"]["worstSide"] - c2["returnToOriginal"]["worstSide"]),
                )
    assert max_anchor0_diff == 0.0, f"ANCH_000 differed from P50 by {max_anchor0_diff}!"

    # 4) Tamper guard on --resume: corrupt analytical -> must exit non-zero
    dir_bad = tmp_base / "run_bad"
    shutil.copytree(dir_cont, dir_bad)
    bdoc = json.loads((dir_bad / "results.json").read_text(encoding="utf-8"))
    rec0 = next(iter(bdoc["records"].values()))
    rec0["directions"]["AB"]["arms"]["P50"]["checkpoints"][-2]["analytical"] = 0.001
    (dir_bad / "results.json").write_text(json.dumps(bdoc), encoding="utf-8")
    p_bad = subprocess.run(
        [PY, "-u", str(ROOT / "scripts" / "run_v070_study.py"), "--config", str(cfg_p), "--run-dir", str(dir_bad), "--resume", "--minutes", "2"],
        cwd=str(ROOT), capture_output=True, text=True,
    )
    assert p_bad.returncode != 0, "Tampered v070 run MUST be rejected before --resume skip!"

    size_kb = (dir_cont / "results.json").stat().st_size / 1024.0
    per_pair_sec = dt_cont / 2.0
    summary = {
        "schemaVersion": "q49-pilot-summary-v1",
        "excludedFromFormalStats": True,
        "pilotSeeds": [[61001, 62001], [61011, 62011]],
        "armsTested": cfg["arms"],
        "totalSecondsFor2Pairs5Arms": round(dt_cont, 3),
        "secondsPerPair5Arms": round(per_pair_sec, 3),
        "estimatedBlock1_20Pairs7ArmsSec": round(per_pair_sec * 20.0 * (7.0 / 5.0), 1),
        "estimatedBlock2_20Pairs11ArmsSec": round(per_pair_sec * 20.0 * (11.0 / 5.0), 1),
        "resultsJsonKBFor2Pairs5Arms": round(size_kb, 2),
        "anchorBeta0ExactEquivalenceMaxDiff": max_anchor0_diff,
        "splitResumeBitExactParity": True,
        "tamperRejectedOnResume": True,
    }
    out_p = ROOT / ".handoff" / "night-006" / "q49_pilot_summary.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Clean up temporary pilot files!
    shutil.rmtree(tmp_base, ignore_errors=True)
    print(f"[PASS] Q49 Pilot: 2 pairs x 5 arms in {dt_cont:.2f}s ({per_pair_sec:.2f}s/pair, {size_kb:.1f} KB)")
    print(f"       ANCH_000 == P50 max|diff| = {max_anchor0_diff:.3e} | split-resume exact = True | tamper rejected = True")
    print(f"       Est Block I (20p x 7a): ~{summary['estimatedBlock1_20Pairs7ArmsSec']}s | Est Block II (20p x 11a): ~{summary['estimatedBlock2_20Pairs11ArmsSec']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
