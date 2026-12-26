"""
SignalLab v0.7.0 Exploratory Y9: Three-Team Sequential Continual Transfer Chain (A -> B -> C, runs/037).

First multi-partner continual-learning study in SignalLab (3 independent teams per trial, n=20 triples):
- Pretrain 3 independent teams: Team A (sA=63001+10i), Team B (sB=64001+10i), Team C (sC=65001+10i) for 15,000 ep each.
- Stage 1 (5,000 ep): Sender_A pairs with Receiver_B (creating adapted pair S1, R1).
- Stage 2 (5,000 ep): Adapted Sender S1 (carrying history of A & B!) pairs with Receiver_C (from fresh Team C),
  while independently Adapted Receiver R1 pairs with Sender_C (two symmetric 2-hop trajectories per triple, 40 chains total!).
- Evaluates at end of Stage 2:
  * N2: accuracy with current Partner C (Hop 2)
  * Back1: retention of Partner B (1 hop ago) — both S-side (S2 with R_B_orig) and R-side (S_B_orig with R2), plus W1 = min
  * Back0: retention of Original Partner A (2 hops ago!) — both S-side (S2 with R_A_orig) and R-side (S_A_orig with R2), plus W0 = min
  * MinAll3: min(N2, W1, W0) — simultaneous 3-partner worst-case compatibility!
- Compares 6 zero-extra-storage strategies across the 2 hops:
  1) A_EACH:      no shrink on either hop
  2) E_EACH:      full shrink (~0.038) on both hops
  3) UL_S_EACH:   unilateral sender full-shrink on both hops (each new receiver frozen)
  4) P50_EACH:    0.50 bilateral shrink at Hop 1 AND 0.50 at Hop 2 (cumulative 0.25)
  5) P70_EACH:    0.70 bilateral shrink at Hop 1 AND 0.70 at Hop 2 (cumulative 0.49!)
  6) P50_THEN_P70: 0.50 at Hop 1, gentler 0.70 at Hop 2 (cumulative 0.35)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics as st
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import signallab_py as slp
import run_validation as rv
from study_archive import read_resume

STOP_FILE = ROOT / "STOP_REQUESTED"
ONE_SHOT_FULL_ALPHA = 0.96 ** 80
T_CRIT_19 = 2.093024054408263

ARMS = ["A_EACH", "E_EACH", "UL_S_EACH", "P50_EACH", "P70_EACH", "P50_THEN_P70"]
ARM_SPECS = {
    "A_EACH":       {"h1": (1.0, 1.0, True, True),   "h2": (1.0, 1.0, True, True)},
    "E_EACH":       {"h1": (ONE_SHOT_FULL_ALPHA, ONE_SHOT_FULL_ALPHA, True, True), "h2": (ONE_SHOT_FULL_ALPHA, ONE_SHOT_FULL_ALPHA, True, True)},
    "UL_S_EACH":    {"h1": (ONE_SHOT_FULL_ALPHA, 1.0, True, False), "h2": (ONE_SHOT_FULL_ALPHA, 1.0, True, False)},
    "P50_EACH":     {"h1": (0.50, 0.50, True, True), "h2": (0.50, 0.50, True, True)},
    "P70_EACH":     {"h1": (0.70, 0.70, True, True), "h2": (0.70, 0.70, True, True)},
    "P50_THEN_P70": {"h1": (0.50, 0.50, True, True), "h2": (0.70, 0.70, True, True)},
}


def atomic_write_json(path: Path, data: Any, pretty: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        if pretty:
            json.dump(data, f, ensure_ascii=False, indent=2)
        else:
            json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    os.replace(tmp, path)


def clone_pol(pol: Dict[str, Any]) -> Dict[str, Any]:
    return {"role": pol["role"], "id": pol["id"], "K": pol["K"], "logits": slp.clone_matrix(pol["logits"])}


def scale_pol(pol: Dict[str, Any], alpha: float) -> None:
    if alpha != 1.0:
        for row in pol["logits"]:
            for j in range(len(row)):
                row[j] *= alpha


def eval_sr(s_pol: Dict[str, Any], r_pol: Dict[str, Any], noise_p: float = 0.0) -> Tuple[float, float]:
    sm = slp.softmax_matrix(s_pol["logits"])
    rm = slp.softmax_matrix(r_pol["logits"])
    return slp.compute_analytical_accuracy(sm, rm, noise_p), slp.compute_greedy_accuracy(sm, rm, noise_p)


def mean_ci_t19(vals: List[float]) -> Dict[str, Any]:
    n = len(vals)
    m = st.mean(vals)
    sd = st.stdev(vals) if n > 1 else 0.0
    half = (T_CRIT_19 * sd / math.sqrt(n)) if n == 20 else (1.96 * sd / math.sqrt(max(1, n)))
    return {"n": n, "mean": m, "sd": sd, "halfCi95": half, "ci95Low": m - half, "ci95High": m + half, "min": min(vals), "max": max(vals)}


def run_hop(s_in: Dict[str, Any], r_in: Dict[str, Any], aS: float, aR: float, uS: bool, uR: bool, seed: int, tag: str, cfg: Dict[str, Any], episodes: int = 5000) -> Dict[str, Any]:
    sp, rp = clone_pol(s_in), clone_pol(r_in)
    scale_pol(sp, aS)
    scale_pol(rp, aR)
    pair = slp.create_readapt_state(sp, rp, seed, tag, rng_tag=tag)
    while int(pair["episodes"]) < episodes:
        slp.train_batch_selective_instrumented(pair, cfg, decay_factor=1.0, decay_until=0, update_sender=uS, update_receiver=uR)
    return pair


def run_chain_orientation(
    t0: Dict[str, Any], t1: Dict[str, Any], t2: Dict[str, Any],
    base_seed: int, tag: str, cfg: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Track a single focal sender (t0.sender) through 2 sequential partner handoffs:
      Hop 1: (t0.sender, t1.receiver) -> (s_h1, r_h1_of_t1)
      Hop 2: (s_h1,      t2.receiver) -> (s_h2, r_h2_of_t2)
    AND symmetrically track a focal receiver (t0.receiver) through 2 sequential handoffs:
      Hop 1: (t1.sender, t0.receiver) -> (s_h1_of_t1, r_h1)
      Hop 2: (t2.sender, r_h1)        -> (s_h2_of_t2, r_h2)
    Note: At Hop 2, we measure BOTH the focal agent's retention of Hop-0 (orig t0) & Hop-1 (t1)
    AND the fresh Hop-2 partner's (t2) retention of its own original team!
    """
    out = {}
    for arm in ARMS:
        h1 = ARM_SPECS[arm]["h1"]
        h2 = ARM_SPECS[arm]["h2"]

        # --- Focal Sender Chain (t0.sender -> t1.receiver -> t2.receiver) ---
        p1_s = run_hop(t0["sender"], t1["receiver"], *h1, base_seed + 101, f"{tag}-s-h1", cfg)
        n1_s, _ = eval_sr(p1_s["sender"], p1_s["receiver"])
        s1_back0, _ = eval_sr(p1_s["sender"], t0["receiver"])
        r1_back1, _ = eval_sr(t1["sender"], p1_s["receiver"])

        p2_s = run_hop(p1_s["sender"], t2["receiver"], *h2, base_seed + 201, f"{tag}-s-h2", cfg)
        n2_s, n2_sg = eval_sr(p2_s["sender"], p2_s["receiver"])
        s2_back0, _ = eval_sr(p2_s["sender"], t0["receiver"])   # 2 hops ago (Original Team 0!)
        s2_back1, _ = eval_sr(p2_s["sender"], t1["receiver"])   # 1 hop ago (Team 1 original receiver!)
        s2_back1_adapted, _ = eval_sr(p2_s["sender"], p1_s["receiver"])  # 1 hop ago (Team 1 adapted receiver!)
        r2_back2, _ = eval_sr(t2["sender"], p2_s["receiver"])   # Fresh Team 2 receiver's retention of Team 2!

        # --- Focal Receiver Chain (t0.receiver <- t1.sender <- t2.sender) ---
        p1_r = run_hop(t1["sender"], t0["receiver"], *h1, base_seed + 102, f"{tag}-r-h1", cfg)
        n1_r, _ = eval_sr(p1_r["sender"], p1_r["receiver"])
        r1_back0, _ = eval_sr(t0["sender"], p1_r["receiver"])
        s1_back1, _ = eval_sr(p1_r["sender"], t1["receiver"])

        p2_r = run_hop(t2["sender"], p1_r["receiver"], *h2, base_seed + 202, f"{tag}-r-h2", cfg)
        n2_r, n2_rg = eval_sr(p2_r["sender"], p2_r["receiver"])
        r2_back0, _ = eval_sr(t0["sender"], p2_r["receiver"])   # 2 hops ago (Original Team 0!)
        r2_back1, _ = eval_sr(t1["sender"], p2_r["receiver"])   # 1 hop ago (Team 1 original sender!)
        r2_back1_adapted, _ = eval_sr(p1_r["sender"], p2_r["receiver"])
        s2_back2, _ = eval_sr(p2_r["sender"], t2["receiver"])   # Fresh Team 2 sender's retention of Team 2!

        # Bilateral summary metrics across the symmetric sender & receiver 2-hop chains:
        n2_mean = 0.5 * (n2_s + n2_r)
        # Hop-2 bilateral worst-side (focal agent back to Hop-0 vs fresh Partner 2 back to Team 2)
        hop2_w_vs_t2 = 0.5 * (min(s2_back0, r2_back2) + min(r2_back0, s2_back2))
        # Focal agent's own 2-hop retention (min across S-chain & R-chain for Hop-0 and Hop-1)
        focal_back0_w = min(s2_back0, r2_back0)
        focal_back0_m = 0.5 * (s2_back0 + r2_back0)
        focal_back1_orig_w = min(s2_back1, r2_back1)
        focal_back1_adap_w = min(s2_back1_adapted, r2_back1_adapted)
        partner2_back_w = min(r2_back2, s2_back2)
        min_all3_focal = min(n2_s, n2_r, s2_back0, r2_back0, s2_back1_adapted, r2_back1_adapted)

        out[arm] = {
            "hop1": {"N_s": n1_s, "N_r": n1_r, "W_sChain": min(s1_back0, r1_back1), "W_rChain": min(r1_back0, s1_back1)},
            "hop2": {
                "N2_s": n2_s, "N2_r": n2_r, "N2_mean": n2_mean, "N2_greedyMean": 0.5 * (n2_sg + n2_rg),
                "focalS_back0_orig": s2_back0, "focalR_back0_orig": r2_back0,
                "focal_back0_mean": focal_back0_m, "focal_back0_worst": focal_back0_w,
                "focalS_back1_orig": s2_back1, "focalR_back1_orig": r2_back1, "focal_back1_orig_worst": focal_back1_orig_w,
                "focalS_back1_adapted": s2_back1_adapted, "focalR_back1_adapted": r2_back1_adapted, "focal_back1_adapted_worst": focal_back1_adap_w,
                "partner2_R_back": r2_back2, "partner2_S_back": s2_back2, "partner2_back_worst": partner2_back_w,
                "hop2_bilateral_W": hop2_w_vs_t2,
                "minAll3_focal": min_all3_focal,
            },
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="SignalLab Y9 Three-Team Sequential Continual Chain (runs/037)")
    ap.add_argument("--run-dir", default="runs/037")
    ap.add_argument("--out", default="reports/y9_continual_chain.json")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--minutes", type=float, default=2.3)
    args = ap.parse_args()

    study_id = "v070_y9_continual_chain"
    effective = {
        "studyId": study_id, "algoVersion": "py-ref-v1", "K": 8, "noiseP": 0.0,
        "numTriples": 20, "baseSeedA": 63001, "baseSeedB": 64001, "baseSeedC": 65001, "seedStep": 10,
        "pretrainEpisodes": 15000, "hopEpisodes": 5000, "arms": ARMS,
    }
    plan_hash = rv.canonical_hash(effective)
    run_dir = Path(args.run_dir)
    mp, rp = run_dir / "run_manifest.json", run_dir / "results.json"

    if run_dir.exists() and any(run_dir.iterdir()):
        if not args.resume:
            print(f"[ERROR] {run_dir} non-empty; pass --resume.", file=sys.stderr)
            return 2
        try:
            store = read_resume(run_dir, plan_hash, __file__)
        except (KeyError, TypeError, ValueError) as exc:
            print(f"[ERROR] Cannot resume {run_dir}: {exc}", file=sys.stderr)
            return 2
    else:
        run_dir.mkdir(parents=True, exist_ok=True)
        now = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
        manifest = {
            "schemaVersion": "signallab-y9-continual-v1", "createdAt": now, "studyId": study_id, "planHash": plan_hash,
            "coreLfSha256": hashlib.sha256((ROOT / "scripts" / "signallab_py.py").read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
            "runnerLfSha256": hashlib.sha256(Path(__file__).resolve().read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
            "effectiveSpec": effective,
        }
        atomic_write_json(mp, manifest, pretty=True)
        store = {"schemaVersion": "signallab-y9-continual-v1", "studyId": study_id, "planHash": plan_hash, "createdAt": now, "updatedAt": now, "effectiveSpec": effective, "records": {}}
        atomic_write_json(rp, store)

    cfg = slp.merge_config({"K": 8, "noiseP": 0.0, "algoVersion": "py-ref-v1"})
    deadline = time.monotonic() + max(0.2, args.minutes) * 60.0
    for idx in range(20):
        sA, sB, sC = 63001 + idx * 10, 64001 + idx * 10, 65001 + idx * 10
        key = f"{study_id}|{plan_hash[:12]}|triple{idx:02d}|s{sA}_{sB}_{sC}"
        if args.resume and key in store["records"]:
            continue
        if STOP_FILE.exists():
            print(f"[STOP] STOP_REQUESTED. total={len(store['records'])}/20")
            return 0
        if time.monotonic() >= deadline:
            print(f"[STOP] Time budget reached. total={len(store['records'])}/20")
            return 0
        t0_c = time.perf_counter()
        ta = slp.create_pair_state(sA, "A", cfg)
        tb = slp.create_pair_state(sB, "B", cfg)
        tc = slp.create_pair_state(sC, "C", cfg)
        slp.train_pair_to_episodes(ta, 15000, cfg)
        slp.train_pair_to_episodes(tb, 15000, cfg)
        slp.train_pair_to_episodes(tc, 15000, cfg)

        chain_res = run_chain_orientation(ta, tb, tc, sA * 31 + sB * 7 + sC, f"y9-t{idx:02d}", cfg)
        elapsed = time.perf_counter() - t0_c
        store["records"][key] = {"pairIndex": idx, "seedA": sA, "seedB": sB, "seedC": sC, "chain": chain_res, "elapsedSeconds": round(elapsed, 4)}
        store["updatedAt"] = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
        atomic_write_json(rp, store)
        print(f"[{study_id}] triple={idx:02d} ({sA}/{sB}/{sC}) done ({elapsed:.2f}s)")

    if len(store["records"]) == 20:
        rows = sorted(store["records"].values(), key=lambda r: r["pairIndex"])
        by_arm = {}
        for arm in ARMS:
            fields = ["N2_mean", "focal_back0_mean", "focal_back0_worst", "focal_back1_adapted_worst", "partner2_back_worst", "hop2_bilateral_W", "minAll3_focal"]
            agg = {f: mean_ci_t19([r["chain"][arm]["hop2"][f] for r in rows]) for f in fields}
            # Count how many of 40 focal chains (20 S + 20 R) retain > 12.5% on BOTH Hop-0 and Hop-1
            both_above_chance = sum(
                int(r["chain"][arm]["hop2"]["focalS_back0_orig"] > 0.125 and r["chain"][arm]["hop2"]["focalS_back1_adapted"] > 0.125)
                + int(r["chain"][arm]["hop2"]["focalR_back0_orig"] > 0.125 and r["chain"][arm]["hop2"]["focalR_back1_adapted"] > 0.125)
                for r in rows
            )
            agg["focalChainsAboveChanceBothHopsOf40"] = both_above_chance
            by_arm[arm] = agg
        out_doc = {
            "schemaVersion": "y9-continual-chain-v1",
            "sourceRun": "runs/037",
            "seedRange": "63001/64001/65001 (n=20 triples, 40 symmetric 2-hop chains)",
            "byArm": by_arm,
        }
        atomic_write_json(Path(args.out), out_doc, pretty=True)
        print("=== Y9 Three-Team Continual Chain (A -> B -> C, n=20 triples) ===")
        for arm in ARMS:
            a = by_arm[arm]
            print(
                f"  {arm:14s}: N2={a['N2_mean']['mean']*100:5.2f}% | "
                f"Back0(2-hop)={a['focal_back0_mean']['mean']*100:5.2f}% (W={a['focal_back0_worst']['mean']*100:5.2f}%) | "
                f"Back1_adapW={a['focal_back1_adapted_worst']['mean']*100:5.2f}% | "
                f"Part2W={a['partner2_back_worst']['mean']*100:5.2f}% | "
                f"both>12.5%={a['focalChainsAboveChanceBothHopsOf40']:2d}/40"
            )
        print(f"[WRITE] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
