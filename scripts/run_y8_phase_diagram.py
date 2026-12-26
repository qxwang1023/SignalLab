"""
SignalLab v0.7.0 Exploratory Y8: Complete Capacity & Noise Phase Diagram (K=2 p=0 & K=8 p=0.1, runs/036).

Completes the boundary grid alongside Block V (K=4, p=0, runs/029) and Block VI (K=8, p=0.2 + chaos, runs/030):
1. K=2, p=0.0 (extreme 2-symbol bottleneck for M=8 meanings; exact theoretical ceiling = 2/8 = 25.0%, chance = 12.5%).
2. K=8, p=0.1 (intermediate 10% channel noise; exact theoretical ceiling = 1 - 0.1 = 90.0%) to test whether
   P50's noise-induced N penalty grows linearly or nonlinearly between p=0 (-1.6..-2.2pp) and p=0.2 (-4.9pp).
Fresh non-overlapping seed block: baseSeedA=61001, baseSeedB=62001, step=10, n=20 pairs (40 dirs).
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

ARMS = ["A", "E", "UL_S", "P50", "P70"]
ARM_SPECS = {
    "A":    {"alpha": (1.0, 1.0), "upd": (True, True)},
    "E":    {"alpha": (ONE_SHOT_FULL_ALPHA, ONE_SHOT_FULL_ALPHA), "upd": (True, True)},
    "UL_S": {"alpha": (ONE_SHOT_FULL_ALPHA, 1.0), "upd": (True, False)},
    "P50":  {"alpha": (0.50, 0.50), "upd": (True, True)},
    "P70":  {"alpha": (0.70, 0.70), "upd": (True, True)},
}

REGIMES = [
    {"id": "k2_p0",  "K": 2, "noiseP": 0.0, "ceiling": 0.25, "pretrain": 15000, "readapt": 5000},
    {"id": "k8_p01", "K": 8, "noiseP": 0.1, "ceiling": 0.90, "pretrain": 15000, "readapt": 5000},
]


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


def eval_sr(s_pol: Dict[str, Any], r_pol: Dict[str, Any], noise_p: float) -> Tuple[float, float]:
    sm = slp.softmax_matrix(s_pol["logits"])
    rm = slp.softmax_matrix(r_pol["logits"])
    return slp.compute_analytical_accuracy(sm, rm, noise_p), slp.compute_greedy_accuracy(sm, rm, noise_p)


def mean_ci_t19(vals: List[float]) -> Dict[str, Any]:
    n = len(vals)
    m = st.mean(vals)
    sd = st.stdev(vals) if n > 1 else 0.0
    half = (T_CRIT_19 * sd / math.sqrt(n)) if n == 20 else (1.96 * sd / math.sqrt(max(1, n)))
    return {"n": n, "mean": m, "sd": sd, "halfCi95": half, "ci95Low": m - half, "ci95High": m + half, "min": min(vals), "max": max(vals)}


def run_regime_pair(reg: Dict[str, Any], sA: int, sB: int) -> Dict[str, Any]:
    K = int(reg["K"])
    noise_p = float(reg["noiseP"])
    cfg = slp.merge_config({"K": K, "noiseP": noise_p, "algoVersion": "py-ref-v1"})
    ta = slp.create_pair_state(sA, "A", cfg)
    tb = slp.create_pair_state(sB, "B", cfg)
    slp.train_pair_to_episodes(ta, int(reg["pretrain"]), cfg)
    slp.train_pair_to_episodes(tb, int(reg["pretrain"]), cfg)
    pre_cross = slp.compute_cross_team_matrix(ta, tb, noise_p)
    dirs_out = {}
    for d in ("AB", "BA"):
        if d == "AB":
            s_init, r_init, r_orig, s_orig, dseed = ta["sender"], tb["receiver"], ta["receiver"], tb["sender"], sA * 31 + sB
        else:
            s_init, r_init, r_orig, s_orig, dseed = tb["sender"], ta["receiver"], tb["receiver"], ta["sender"], sB * 31 + sA
        arm_out = {}
        for a in ARMS:
            sp = ARM_SPECS[a]
            s_p, r_p = clone_pol(s_init), clone_pol(r_init)
            scale_pol(s_p, sp["alpha"][0])
            scale_pol(r_p, sp["alpha"][1])
            pair = slp.create_readapt_state(s_p, r_p, dseed, f"y8-{reg['id']}-{a}", rng_tag=f"y8-{reg['id']}-{d}")
            while int(pair["episodes"]) < int(reg["readapt"]):
                slp.train_batch_selective_instrumented(
                    pair, cfg, decay_factor=1.0, decay_until=0, update_sender=sp["upd"][0], update_receiver=sp["upd"][1]
                )
            ns, ng = eval_sr(pair["sender"], pair["receiver"], noise_p)
            sa, _ = eval_sr(pair["sender"], r_orig, noise_p)
            ra, _ = eval_sr(s_orig, pair["receiver"], noise_p)
            arm_out[a] = {
                "N": float(ns), "N_greedy": float(ng),
                "S": float(sa), "R": float(ra),
                "M": 0.5 * (float(sa) + float(ra)), "W": min(float(sa), float(ra)),
            }
        dirs_out[d] = arm_out
    return {"pretrainCross": pre_cross, "directions": dirs_out}


def summarize_regime(rows: List[Dict[str, Any]], reg: Dict[str, Any]) -> Dict[str, Any]:
    rid = reg["id"]
    ceil_v = float(reg["ceiling"])
    by_arm = {}
    vecs: Dict[str, Dict[str, List[float]]] = {a: {"N": [], "S": [], "R": [], "M": [], "W": []} for a in ARMS}
    for a in ARMS:
        dirs_le = 0
        for r in rows:
            ab = r["regimes"][rid]["directions"]["AB"][a]
            ba = r["regimes"][rid]["directions"]["BA"][a]
            for k in ("N", "S", "R", "M", "W"):
                vecs[a][k].append(0.5 * (ab[k] + ba[k]))
            dirs_le += int(ab["W"] <= 0.125 + 1e-12) + int(ba["W"] <= 0.125 + 1e-12)
        ns = mean_ci_t19(vecs[a]["N"])
        ws = mean_ci_t19(vecs[a]["W"])
        by_arm[a] = {
            "N": ns, "S": mean_ci_t19(vecs[a]["S"]), "R": mean_ci_t19(vecs[a]["R"]),
            "M": mean_ci_t19(vecs[a]["M"]), "W": ws,
            "N_relToCeiling": ns["mean"] / ceil_v,
            "W_relToCeiling": ws["mean"] / ceil_v,
            "dirsWLeChanceOf40": dirs_le,
        }
    p50_minus_uls = {
        "N_diff": mean_ci_t19([u - v for u, v in zip(vecs["P50"]["N"], vecs["UL_S"]["N"])]),
        "W_diff": mean_ci_t19([u - v for u, v in zip(vecs["P50"]["W"], vecs["UL_S"]["W"])]),
    }
    return {
        "regimeId": rid, "K": reg["K"], "noiseP": reg["noiseP"], "theoreticalCeiling": ceil_v,
        "byArmAt5000": by_arm, "P50_minus_UL_S": p50_minus_uls,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="SignalLab Y8 Phase Diagram (K=2 p=0 & K=8 p=0.1)")
    ap.add_argument("--run-dir", default="runs/036")
    ap.add_argument("--out", default="reports/y8_phase_diagram.json")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--minutes", type=float, default=2.3)
    args = ap.parse_args()

    study_id = "v070_y8_phase_diagram"
    effective = {"studyId": study_id, "algoVersion": "py-ref-v1", "numSeedPairs": 20, "baseSeedA": 61001, "baseSeedB": 62001, "seedStep": 10, "regimes": REGIMES, "arms": ARMS}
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
            "schemaVersion": "signallab-y8-phase-v1", "createdAt": now, "studyId": study_id, "planHash": plan_hash,
            "coreLfSha256": hashlib.sha256((ROOT / "scripts" / "signallab_py.py").read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
            "runnerLfSha256": hashlib.sha256(Path(__file__).resolve().read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
            "effectiveSpec": effective,
        }
        atomic_write_json(mp, manifest, pretty=True)
        store = {"schemaVersion": "signallab-y8-phase-v1", "studyId": study_id, "planHash": plan_hash, "createdAt": now, "updatedAt": now, "effectiveSpec": effective, "records": {}}
        atomic_write_json(rp, store)

    deadline = time.monotonic() + max(0.2, args.minutes) * 60.0
    for idx in range(20):
        sA, sB = 61001 + idx * 10, 62001 + idx * 10
        key = f"{study_id}|{plan_hash[:12]}|pair{idx:02d}|s{sA}_{sB}"
        if args.resume and key in store["records"]:
            continue
        if STOP_FILE.exists():
            print(f"[STOP] STOP_REQUESTED. total={len(store['records'])}/20")
            return 0
        if time.monotonic() >= deadline:
            print(f"[STOP] Time budget reached. total={len(store['records'])}/20")
            return 0
        t0 = time.perf_counter()
        regs_out = {reg["id"]: run_regime_pair(reg, sA, sB) for reg in REGIMES}
        elapsed = time.perf_counter() - t0
        store["records"][key] = {"pairIndex": idx, "seedA": sA, "seedB": sB, "regimes": regs_out, "elapsedSeconds": round(elapsed, 4)}
        store["updatedAt"] = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
        atomic_write_json(rp, store)
        print(f"[{study_id}] pair={idx:02d} ({sA}/{sB}) done ({elapsed:.2f}s)")

    if len(store["records"]) == 20:
        rows = sorted(store["records"].values(), key=lambda r: r["pairIndex"])
        out_doc = {
            "schemaVersion": "y8-phase-diagram-v1",
            "sourceRun": "runs/036",
            "seedRange": "61001/62001 (n=20 unseen pairs)",
            "regimes": {reg["id"]: summarize_regime(rows, reg) for reg in REGIMES},
        }
        atomic_write_json(Path(args.out), out_doc, pretty=True)
        for reg in REGIMES:
            sec = out_doc["regimes"][reg["id"]]
            print(f"=== Y8 Regime {reg['id']} (K={reg['K']}, p={reg['noiseP']}, ceil={reg['ceiling']*100:.0f}%) ===")
            for a in ARMS:
                sa = sec["byArmAt5000"][a]
                print(
                    f"  {a:5s}: N={sa['N']['mean']*100:5.2f}% ({sa['N_relToCeiling']*100:5.1f}% ceil) | "
                    f"W={sa['W']['mean']*100:5.2f}% ({sa['W_relToCeiling']*100:5.1f}% ceil) | dirs<=12.5={sa['dirsWLeChanceOf40']:2d}/40"
                )
            d = sec["P50_minus_UL_S"]
            print(f"  P50 - UL_S: N={d['N_diff']['mean']*100:+.2f}pp [{d['N_diff']['ci95Low']*100:+.2f},{d['N_diff']['ci95High']*100:+.2f}] | W={d['W_diff']['mean']*100:+.2f}pp [{d['W_diff']['ci95Low']*100:+.2f},{d['W_diff']['ci95High']*100:+.2f}]")
        print(f"[WRITE] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
