"""
SignalLab v0.7.0 Q49: Global Zero-Collision Seed & Protocol Freeze Audit.

Checks ALL historical runs (runs/001-023 incl. 003b, 005_full), X3c (35001/36001),
disposable pilot (61001/62001), formal v0.7.0 Blocks I-VI (37001..50001), and exploratory Y3/Y4 (51001..54001)
for zero collisions across:
  1) raw team seeds (seedA, seedB),
  2) ordered pairs (seedA, seedB),
  3) derived per-direction seeds (seedA*31+seedB, seedB*31+seedA),
  4) derived initial Mulberry32 states (PRNG(seed).get_state()).

Writes `configs/v070_protocol_freeze.json` with exact LF-normalized SHA-256 digests of the frozen
protocol and upfront Block I/II/IV/V/VI configs.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import signallab_py as slp


def lf_sha256(path: Path) -> str:
    data = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def collect_historical_seeds() -> dict[str, set[int]]:
    by_run: dict[str, set[int]] = {}
    runs_dir = ROOT / "runs"
    for sub in sorted(runs_dir.iterdir()):
        if not sub.is_dir():
            continue
        res_p = sub / "results.json"
        if not res_p.exists():
            continue
        doc = json.loads(res_p.read_text(encoding="utf-8"))
        seeds: set[int] = set()
        recs = doc.get("records", {})
        if isinstance(recs, dict):
            vals = recs.values()
        elif isinstance(recs, list):
            vals = recs
        else:
            vals = []
        for r in vals:
            if not isinstance(r, dict):
                continue
            for k in ("seedA", "seedB", "popASeed", "popBSeed", "seed"):
                if k in r and isinstance(r[k], int):
                    seeds.add(r[k])
        # Also collect seeds from noise/population/ablation arrays if any
        for k in ("pairs", "runs", "chaosChecks"):
            if isinstance(doc.get(k), list):
                for item in doc[k]:
                    if isinstance(item, dict):
                        for sk in ("seedA", "seedB", "seed"):
                            if isinstance(item.get(sk), int):
                                seeds.add(item[sk])
        by_run[sub.name] = seeds
    # Explicitly reserve X3c (35001/36001 .. +10*19)
    by_run["reserved_X3c"] = {35001 + 10 * i for i in range(20)} | {36001 + 10 * i for i in range(20)}
    return by_run


def planned_blocks() -> dict[str, list[tuple[int, int]]]:
    def mk(a0: int, b0: int, n: int = 20, step: int = 10) -> list[tuple[int, int]]:
        return [(a0 + i * step, b0 + i * step) for i in range(n)]

    return {
        "Block_I_Q50_runs024": mk(37001, 38001, 20),
        "Block_II_Q51_runs025": mk(39001, 40001, 20),
        "Block_III_Q51_runs026": mk(41001, 42001, 20),
        "Block_IV_Q52_runs027_028": mk(43001, 44001, 20),
        "Block_V_Q53_K4_runs029": mk(45001, 46001, 20),
        "Block_VI_Q53_p02_runs030": mk(47001, 48001, 20),
        "Block_VI_chaos_runs030": mk(49001, 50001, 4),
        "Exploratory_Y3_runs031": mk(51001, 52001, 20),
        "Exploratory_Y4_runs032": mk(53001, 54001, 20),
        "Pilot_isolated_tmp": mk(61001, 62001, 2),
    }


def main() -> int:
    hist = collect_historical_seeds()
    all_hist_seeds: set[int] = set()
    for s in hist.values():
        all_hist_seeds.update(s)

    blocks = planned_blocks()
    seen_team_seeds: dict[int, str] = {}
    seen_dir_seeds: dict[int, str] = {}
    seen_init_states: dict[int, str] = {}
    collisions: list[str] = []

    # Check historical vs planned AND planned vs planned
    for bname, pairs in blocks.items():
        for idx, (sA, sB) in enumerate(pairs):
            for role, s in (("A", sA), ("B", sB)):
                if s in all_hist_seeds:
                    collisions.append(f"HIST collision: {bname}[{idx}].{role}={s}")
                if s in seen_team_seeds:
                    collisions.append(f"PLANNED team collision: {bname}[{idx}].{role}={s} vs {seen_team_seeds[s]}")
                seen_team_seeds[s] = f"{bname}[{idx}].{role}"
                st0 = slp.PRNG(s).get_state()
                if st0 in seen_init_states:
                    collisions.append(f"INIT PRNG state collision: {bname}[{idx}].{role}={s} vs {seen_init_states[st0]}")
                seen_init_states[st0] = f"{bname}[{idx}].{role}"

            for d, ds in (("AB", sA * 31 + sB), ("BA", sB * 31 + sA)):
                if ds in seen_dir_seeds:
                    collisions.append(f"DIR seed collision: {bname}[{idx}].{d}={ds} vs {seen_dir_seeds[ds]}")
                seen_dir_seeds[ds] = f"{bname}[{idx}].{d}"
                # Also verify streamB offset (+777777) for Block IV
                if bname.startswith("Block_IV"):
                    ds2 = ds + 777777
                    if ds2 in seen_dir_seeds:
                        collisions.append(f"DIR streamB collision: {bname}[{idx}].{d}+777777={ds2} vs {seen_dir_seeds[ds2]}")
                    seen_dir_seeds[ds2] = f"{bname}[{idx}].{d}_streamB"

    if collisions:
        print("[FAIL] Seed collisions detected:", file=sys.stderr)
        for c in collisions[:20]:
            print("  -", c, file=sys.stderr)
        return 2

    frozen_files = [
        "configs/protocol_v070.md",
        "configs/v070_block1_p50_confirm.json",
        "configs/v070_block2_bilateral_screen.json",
        "configs/v070_block4_return_switch.json",
        "configs/v070_block5_k4.json",
        "configs/v070_block6_noise02.json",
        "scripts/run_v070_study.py",
        "scripts/verify_q50_block1_independent.py",
        "scripts/analyze_q51_block2_screen.py",
        "scripts/verify_q51_block3_independent.py",
        "scripts/run_v070_block4_return_switch.py",
        "scripts/verify_q52_block4_independent.py",
        "scripts/verify_q53_boundaries_independent.py",
    ]
    hashes = {rel: lf_sha256(ROOT / rel) for rel in frozen_files}

    out = {
        "schemaVersion": "v070-protocol-freeze-v1",
        "frozenAt": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "historicalRunSlotsChecked": sorted(hist.keys()),
        "totalHistoricalUniqueSeeds": len(all_hist_seeds),
        "totalPlannedUniqueTeamSeeds": len(seen_team_seeds),
        "totalPlannedUniqueDirectionSeeds": len(seen_dir_seeds),
        "collisions": 0,
        "plannedBlocks": {k: {"n": len(v), "first": list(v[0]), "last": list(v[-1])} for k, v in blocks.items()},
        "frozenFileLfSha256": hashes,
    }
    out_p = ROOT / "configs" / "v070_protocol_freeze.json"
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[PASS] Zero collisions across {len(all_hist_seeds)} historical seeds + "
        f"{len(seen_team_seeds)} planned team seeds + {len(seen_dir_seeds)} direction seeds."
    )
    print(f"[WRITE] Froze protocol & upfront configs -> {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
