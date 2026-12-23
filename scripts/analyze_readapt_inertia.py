"""
Round 4 Exploratory Diagnostic Experiment (runs/007): Investigating Convention Inertia
in Cross-Team Re-Adaptation at K = 8 (AB-only, n = 10 pairs).

Working Hypothesis H4 (exploratory, not a directly measured full gradient norm proof):
Swapped experts (AA=99.6%, BB=99.6%) re-adapt far slower than from-scratch novices
at 5,000 ep; a plausible mechanism to test is that strongly peaked softmax distributions
(p ~ 0.998, 1 - p ~ 0.002) attenuate policy updates during early re-adaptation.

NOTE: This script was preserved for provenance of historical runs/007 (n=10, AB-only,
where method labels AB_def/AB_ent/AB_dec entered RNG derivation). For the formal paired
bidirectional (AB & BA, n=20 fresh seeds, identical per-direction initial RNG) validation
of the forgetting mechanism, see configs/forgetting.json and runs/009 via experiment.py --mode forgetting.

Compares on n=10 independent frozen pairs (K=8, seeds 1001/2001..1091/2091):
1. default_readapt (standard locked trainer, extended to 15,000 ep)
2. high_entropy_readapt (condEnt 0.80 -> 0 over 6,000 ep)
3. plastic_decay_readapt (gentle local logit decay rate 0.04/batch, i.e., multiply by 0.96,
   for first 2,000 ep only; no re-initialization and no partner peeking)
4. from_scratch control
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import signallab_py as slp

CHECKPOINTS = [0, 50, 200, 1000, 2000, 5000, 10000, 15000]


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
    t0 = time.perf_counter()
    base_cfg = slp.merge_config({"K": 8})
    high_ent_cfg = slp.merge_config({
        "K": 8,
        "entropyStart": 0.80,
        "entropyEnd": 0.0,
        "entropyDecayEpisodes": 6000,
    })

    n_pairs = 10
    results = {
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

        # Evaluate AB clone across 3 re-adaptation rules + matched scratch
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
        print(
            f"[R4] pair={i} @5k/@15k | "
            f"def={c_def[5]['analytical']*100:5.1f}%/{c_def[7]['analytical']*100:5.1f}% | "
            f"hiEnt={c_ent[5]['analytical']*100:5.1f}%/{c_ent[7]['analytical']*100:5.1f}% | "
            f"decay={c_dec[5]['analytical']*100:5.1f}%/{c_dec[7]['analytical']*100:5.1f}% | "
            f"scratch={c_scr[5]['analytical']*100:5.1f}%/{c_scr[7]['analytical']*100:5.1f}%"
        )

    summary = {}
    for cond, curves in results["conditions"].items():
        summary[cond] = {}
        for ci, ep in enumerate(CHECKPOINTS):
            vals = [c[ci]["analytical"] for c in curves]
            summary[cond][str(ep)] = sum(vals) / len(vals)
    results["means"] = summary
    results["elapsedSeconds"] = round(time.perf_counter() - t0, 2)

    out_dir = ROOT / "runs" / "007"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / f"results.json.tmp.{os.getpid()}"
    tmp.write_text(json.dumps(results, indent=2), encoding="utf-8")
    os.replace(tmp, out_dir / "results.json")

    print("\n=== Round 4 Convention Inertia Diagnostic Means (K=8, n=10) ===")
    header = "Condition               " + " ".join(f"{ep:>7d}" for ep in CHECKPOINTS)
    print(header)
    for cond in ("default_readapt", "high_entropy_readapt", "plastic_decay_readapt", "from_scratch"):
        row = f"{cond:23s} " + " ".join(f"{summary[cond][str(ep)]*100:6.1f}%" for ep in CHECKPOINTS)
        print(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
