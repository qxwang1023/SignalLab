"""
Round 4 Exploratory Diagnostic Script (Historical Provenance for runs/007).

READ-ONLY PROTECTION (Q21 hardened):
- Historical runs/007 is strictly read-only. Running this script without explicit
  `--run-dir <new_empty_dir> --algo-version <py-ref-v1|py-fast-v2>` refuses to write
  anything, prints historical provenance, and exits with code 2.
- If a fresh re-computation is explicitly requested, it enforces the exact same
  non-empty directory protection as experiment.py (refusing to overwrite any existing
  or non-empty directory, including legacy historical directories without run_manifest.json).
- For the formal bidirectional paired validation study (n=20 fresh seeds, shared per-direction
  RNG), use:
    python experiment.py --mode forgetting --config configs/forgetting.json --run-dir <new_dir>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import signallab_py as slp
import run_validation as rv

CHECKPOINTS = [0, 50, 200, 1000, 2000, 5000, 10000, 15000]


def atomic_write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def train_with_optional_decay(pair_state, target_ep, cfg, decay_rate=0.0, decay_until=2000):
    recorded = []
    idx = 0

    def rec():
        nonlocal idx
        while idx < len(CHECKPOINTS) and pair_state["episodes"] >= CHECKPOINTS[idx]:
            S = slp.softmax_matrix(pair_state["sender"]["logits"])
            R = slp.softmax_matrix(pair_state["receiver"]["logits"])
            recorded.append({
                "episodes": pair_state["episodes"],
                "analytical": slp.compute_analytical_accuracy(S, R, 0.0),
                "greedy": slp.compute_greedy_accuracy(S, R, 0.0),
            })
            idx += 1

    rec()
    while pair_state["episodes"] < target_ep:
        if decay_rate > 0.0 and pair_state["episodes"] < decay_until:
            factor = 1.0 - decay_rate
            for row in pair_state["sender"]["logits"]:
                for j in range(len(row)):
                    row[j] *= factor
            for row in pair_state["receiver"]["logits"]:
                for j in range(len(row)):
                    row[j] *= factor
        slp.train_batch(pair_state, cfg)
        rec()
    return recorded


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Historical Round 4 diagnostic script (runs/007 is read-only). "
            "Requires explicit --run-dir <new_empty_dir> and --algo-version to write new output."
        )
    )
    parser.add_argument("--run-dir", type=str, default=None, help="Brand-new empty directory for fresh recomputation")
    parser.add_argument("--algo-version", type=str, choices=slp.SUPPORTED_ALGO_VERSIONS, default=None)
    parser.add_argument("--n-pairs", type=int, default=10)
    args = parser.parse_args()

    if not args.run_dir or not args.algo_version:
        print(
            "[READ-ONLY GUARD] Historical runs/007 is strictly read-only and will NEVER be overwritten by default.\n"
            "  - Historical provenance: n=10 AB-only diagnostic (seeds 1001/2001..1091/2091, decay rate 0.04/batch = x0.96).\n"
            "  - To run a fresh recomputation into a brand-new empty directory, pass BOTH:\n"
            "      python scripts/analyze_readapt_inertia.py --run-dir <new_empty_dir> --algo-version py-fast-v2\n"
            "  - For the formal bidirectional paired validation study, use:\n"
            "      python experiment.py --mode forgetting --config configs/forgetting.json --run-dir <new_empty_dir>",
            file=sys.stderr,
        )
        return 2

    out_dir = Path(args.run_dir) if os.path.isabs(args.run_dir) else (ROOT / args.run_dir)
    if out_dir.exists() and (out_dir.is_file() or any(out_dir.iterdir())):
        print(
            f"[ERROR] Target directory '{out_dir}' already exists and is non-empty (or is a file).\n"
            f"        Historical and existing run directories are strictly protected. Choose a brand-new --run-dir.",
            file=sys.stderr,
        )
        return 2

    t0 = time.perf_counter()
    algo_version = args.algo_version
    base_cfg = slp.merge_config({"K": 8, "algoVersion": algo_version})
    high_ent_cfg = slp.merge_config({
        "K": 8,
        "algoVersion": algo_version,
        "entropyStart": 0.80,
        "entropyEnd": 0.0,
        "entropyDecayEpisodes": 6000,
    })

    n_pairs = int(args.n_pairs)
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = {
        "script": "analyze_readapt_inertia",
        "algoVersion": algo_version,
        "K": 8,
        "nPairs": n_pairs,
        "baseSeedA": 1001,
        "baseSeedB": 2001,
        "seedStep": 10,
        "decayRate": 0.04,
        "decayUntilEpisodes": 2000,
        "checkpoints": CHECKPOINTS,
    }
    manifest = {
        "schemaVersion": rv.RUN_MANIFEST_SCHEMA,
        "createdAt": rv.now_iso(),
        "mode": "diagnostic_inertia_ab_only",
        "engine": "python",
        "algoVersion": algo_version,
        "seedDerivationRule": slp.SEED_DERIVATION_RULE,
        "provenance": slp.get_engine_provenance(algo_version),
        "planHash": rv.canonical_hash(spec),
        "effectiveSpec": spec,
    }
    atomic_write_json(out_dir / "run_manifest.json", manifest)
    atomic_write_json(out_dir / "config_used.json", spec)

    results = {
        "schemaVersion": rv.RUN_MANIFEST_SCHEMA,
        "algoVersion": algo_version,
        "planHash": manifest["planHash"],
        "checkpoints": CHECKPOINTS,
        "nPairs": n_pairs,
        "conditions": {
            "default_readapt": [],
            "high_entropy_readapt": [],
            "plastic_decay_readapt": [],
            "from_scratch": [],
        },
    }

    for i in range(n_pairs):
        sA = 1001 + i * 10
        sB = 2001 + i * 10
        tA = slp.create_pair_state(sA, "A", base_cfg)
        tB = slp.create_pair_state(sB, "B", base_cfg)
        slp.train_pair_to_episodes(tA, 15000, base_cfg)
        slp.train_pair_to_episodes(tB, 15000, base_cfg)

        p_def = slp.create_readapt_state(tA["sender"], tB["receiver"], sA * 31 + sB, "AB_def")
        p_ent = slp.create_readapt_state(tA["sender"], tB["receiver"], sA * 31 + sB, "AB_ent")
        p_dec = slp.create_readapt_state(tA["sender"], tB["receiver"], sA * 31 + sB, "AB_dec")
        p_scr = slp.create_pair_state(sA * 17 + sB * 13 + 7, "Scratch", base_cfg)

        c_def = train_with_optional_decay(p_def, 15000, base_cfg, 0.0)
        c_ent = train_with_optional_decay(p_ent, 15000, high_ent_cfg, 0.0)
        c_dec = train_with_optional_decay(p_dec, 15000, base_cfg, decay_rate=0.04, decay_until=2000)
        c_scr = train_with_optional_decay(p_scr, 15000, base_cfg, 0.0)

        results["conditions"]["default_readapt"].append(c_def)
        results["conditions"]["high_entropy_readapt"].append(c_ent)
        results["conditions"]["plastic_decay_readapt"].append(c_dec)
        results["conditions"]["from_scratch"].append(c_scr)

    summary = {}
    for cond, curves in results["conditions"].items():
        summary[cond] = {}
        for ci, ep in enumerate(CHECKPOINTS):
            vals = [c[ci]["analytical"] for c in curves]
            summary[cond][str(ep)] = sum(vals) / len(vals)
    results["means"] = summary
    results["elapsedSeconds"] = round(time.perf_counter() - t0, 2)
    atomic_write_json(out_dir / "results.json", results)
    print(f"[DONE] Wrote diagnostic recomputation ({algo_version}, n={n_pairs}) to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
