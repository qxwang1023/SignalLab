"""
SignalLab v0.7.0 Exploratory Y13: Solving P50_LOCAL_NORM_1000's 7/8 Collision Penalty (runs/042 screen, n=20).

Mechanistic diagnosis from Y12b (runs/041, n=40 / 80 dirs):
- P50_LOCAL_NORM_1000 completely eliminated low-score one-sided collapses (0/80 vs 9/80 for P50, 42/80 for UL_S)
  and boosted W by +4.60 pp [+0.65, +8.56] (35.01% vs 30.41%),
- BUT exact equality clamping (||L||_F == s_n0 for 1000 ep) raised 7/8 greedy meaning collisions from 1/80 to 9/80,
  dragging N down by -1.07 pp [-2.13, -0.01].
- Hypothesis: Combining local norm control with:
  1) One-sided LOWER FLOOR only (||L||_F >= s_n0: prevents softening collapse without blocking sharpening!),
  2) Higher marginal-entropy collision breaker (marginalEntropyStart = 0.60, which gave 0/40 collisions in Y7/Y7b),
  3) Shorter clamp window (600 ep) or slightly higher lr (10.0)
  may preserve 0/40 low-score collapses & +4-5 pp W gain while eliminating the 7/8 collisions!
Fresh non-overlapping seed block: baseSeedA=76001, baseSeedB=77001, step=10, n=20 pairs (40 dirs).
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

ARMS = [
    "UL_S",
    "P50",
    "P50_LOCAL_NORM_1000",
    "P50_NORM_FLOOR_1000",
    "P50_NORM_1000_M060",
    "P50_NORM_600_M060",
    "P50_NORM_FLOOR_1000_M060",
    "P50_NORM_1000_LR10",
    "P50_NORM_1000_M060_LR10",
]

ARM_SPECS: Dict[str, Dict[str, Any]] = {
    "UL_S":                     {"mode": "uls",   "until": 0,    "cfgOver": {}},
    "P50":                      {"mode": "none",  "until": 0,    "cfgOver": {}},
    "P50_LOCAL_NORM_1000":      {"mode": "eq",    "until": 1000, "cfgOver": {}},
    "P50_NORM_FLOOR_1000":      {"mode": "floor", "until": 1000, "cfgOver": {}},
    "P50_NORM_1000_M060":       {"mode": "eq",    "until": 1000, "cfgOver": {"marginalEntropyStart": 0.60}},
    "P50_NORM_600_M060":        {"mode": "eq",    "until": 600,  "cfgOver": {"marginalEntropyStart": 0.60}},
    "P50_NORM_FLOOR_1000_M060": {"mode": "floor", "until": 1000, "cfgOver": {"marginalEntropyStart": 0.60}},
    "P50_NORM_1000_LR10":       {"mode": "eq",    "until": 1000, "cfgOver": {"lr": 10.0}},
    "P50_NORM_1000_M060_LR10":  {"mode": "eq",    "until": 1000, "cfgOver": {"marginalEntropyStart": 0.60, "lr": 10.0}},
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


def centered_frob_norm(logits: List[List[float]]) -> float:
    acc = 0.0
    for row in logits:
        m = sum(row) / len(row)
        for x in row:
            d = x - m
            acc += d * d
    return math.sqrt(acc)


def apply_norm_control(pol: Dict[str, Any], target_norm: float, mode: str) -> None:
    cur = centered_frob_norm(pol["logits"])
    if cur <= 1e-12:
        return
    if mode == "floor" and cur >= target_norm:
        return
    s = target_norm / cur
    for i, row in enumerate(pol["logits"]):
        m = sum(row) / len(row)
        pol["logits"][i] = [(x - m) * s for x in row]


def eval_sr(s_pol: Dict[str, Any], r_pol: Dict[str, Any]) -> Tuple[float, float]:
    sm = slp.softmax_matrix(s_pol["logits"])
    rm = slp.softmax_matrix(r_pol["logits"])
    return slp.compute_analytical_accuracy(sm, rm, 0.0), slp.compute_greedy_accuracy(sm, rm, 0.0)


def mean_ci_t19(vals: List[float]) -> Dict[str, Any]:
    n = len(vals)
    m = st.mean(vals)
    sd = st.stdev(vals) if n > 1 else 0.0
    half = T_CRIT_19 * sd / math.sqrt(n) if n == 20 else 1.96 * sd / math.sqrt(max(1, n))
    return {"n": n, "mean": m, "sd": sd, "halfCi95": half, "ci95Low": m - half, "ci95High": m + half, "posCount": sum(v > 0 for v in vals)}


def run_arm(arm: str, s_init: Dict[str, Any], r_init: Dict[str, Any], r_orig: Dict[str, Any], s_orig: Dict[str, Any], dir_seed: int, d: str, base_cfg: Dict[str, Any]) -> Dict[str, Any]:
    sp = ARM_SPECS[arm]
    s_p, r_p = clone_pol(s_init), clone_pol(r_init)
    if sp["mode"] == "uls":
        scale_pol(s_p, ONE_SHOT_FULL_ALPHA)
        upd_s, upd_r = True, False
    else:
        scale_pol(s_p, 0.50)
        scale_pol(r_p, 0.50)
        upd_s, upd_r = True, True
    s_n0 = centered_frob_norm(s_p["logits"])
    r_n0 = centered_frob_norm(r_p["logits"])
    cfg_a = slp.merge_config({**base_cfg, **sp["cfgOver"]})
    pair = slp.create_readapt_state(s_p, r_p, dir_seed, f"y13-{arm}", rng_tag=f"y13-{d}")
    while int(pair["episodes"]) < 5000:
        slp.train_batch_selective_instrumented(pair, cfg_a, decay_factor=1.0, decay_until=0, update_sender=upd_s, update_receiver=upd_r)
        if sp["mode"] in ("eq", "floor") and int(pair["episodes"]) <= sp["until"]:
            apply_norm_control(pair["sender"], s_n0, sp["mode"])
            apply_norm_control(pair["receiver"], r_n0, sp["mode"])
    ns, ng = eval_sr(pair["sender"], pair["receiver"])
    sa, _ = eval_sr(pair["sender"], r_orig)
    ra, _ = eval_sr(s_orig, pair["receiver"])
    return {"N": float(ns), "N_greedy": float(ng), "S": float(sa), "R": float(ra), "M": 0.5 * (float(sa) + float(ra)), "W": min(float(sa), float(ra))}


def main() -> int:
    ap = argparse.ArgumentParser(description="SignalLab Y13 Collision-Free Local Norm Control Screen (runs/042)")
    ap.add_argument("--run-dir", default="runs/042")
    ap.add_argument("--out", default="reports/y13_norm_control_screen.json")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--minutes", type=float, default=2.3)
    args = ap.parse_args()

    study_id = "v070_y13_norm_control_screen"
    effective = {"studyId": study_id, "algoVersion": "py-ref-v1", "K": 8, "noiseP": 0.0, "numSeedPairs": 20, "baseSeedA": 76001, "baseSeedB": 77001, "seedStep": 10, "arms": ARMS}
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
        manifest = {"schemaVersion": "signallab-y13-v1", "createdAt": now, "studyId": study_id, "planHash": plan_hash, "effectiveSpec": effective}
        from study_archive import file_digest
        manifest["coreLfSha256"] = file_digest(ROOT / "scripts/signallab_py.py")
        manifest["runnerLfSha256"] = file_digest(Path(__file__))
        atomic_write_json(mp, manifest, pretty=True)
        store = {"schemaVersion": "signallab-y13-v1", "studyId": study_id, "planHash": plan_hash, "createdAt": now, "updatedAt": now, "effectiveSpec": effective, "records": {}}
        atomic_write_json(rp, store)

    base_cfg = slp.merge_config({"K": 8, "noiseP": 0.0, "algoVersion": "py-ref-v1"})
    deadline = time.monotonic() + max(0.2, args.minutes) * 60.0
    for idx in range(20):
        sA, sB = 76001 + idx * 10, 77001 + idx * 10
        key = f"{study_id}|{plan_hash[:12]}|pair{idx:02d}|s{sA}_{sB}"
        if args.resume and key in store["records"]:
            continue
        if STOP_FILE.exists() or time.monotonic() >= deadline:
            print(f"[STOP] total={len(store['records'])}/20")
            return 0
        t0 = time.perf_counter()
        ta = slp.create_pair_state(sA, "A", base_cfg)
        tb = slp.create_pair_state(sB, "B", base_cfg)
        slp.train_pair_to_episodes(ta, 15000, base_cfg)
        slp.train_pair_to_episodes(tb, 15000, base_cfg)
        dirs_out = {}
        for d in ("AB", "BA"):
            if d == "AB":
                s_init, r_init, r_orig, s_orig, dseed = ta["sender"], tb["receiver"], ta["receiver"], tb["sender"], sA * 31 + sB
            else:
                s_init, r_init, r_orig, s_orig, dseed = tb["sender"], ta["receiver"], tb["receiver"], ta["sender"], sB * 31 + sA
            dirs_out[d] = {a: run_arm(a, s_init, r_init, r_orig, s_orig, dseed, d, base_cfg) for a in ARMS}
        elapsed = time.perf_counter() - t0
        store["records"][key] = {"pairIndex": idx, "seedA": sA, "seedB": sB, "directions": dirs_out, "elapsedSeconds": round(elapsed, 4)}
        store["updatedAt"] = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
        atomic_write_json(rp, store)
        print(f"[{study_id}] pair={idx:02d} ({sA}/{sB}) done ({elapsed:.2f}s)")

    if len(store["records"]) == 20:
        rows = sorted(store["records"].values(), key=lambda r: r["pairIndex"])
        vecs = {a: {"N": [], "W": []} for a in ARMS}
        by_arm = {}
        for a in ARMS:
            dirs_le = coll = 0
            for r in rows:
                ab, ba = r["directions"]["AB"][a], r["directions"]["BA"][a]
                vecs[a]["N"].append(0.5 * (ab["N"] + ba["N"]))
                vecs[a]["W"].append(0.5 * (ab["W"] + ba["W"]))
                dirs_le += int(ab["W"] <= 0.125 + 1e-12) + int(ba["W"] <= 0.125 + 1e-12)
                coll += int(ab["N_greedy"] < 0.999) + int(ba["N_greedy"] < 0.999)
            by_arm[a] = {"N": mean_ci_t19(vecs[a]["N"]), "W": mean_ci_t19(vecs[a]["W"]), "dirsLe125Of40": dirs_le, "collOf40": coll}
        vs_p50, vs_uls = {}, {}
        for a in ARMS:
            if a != "P50":
                vs_p50[a] = {"N": mean_ci_t19([u - v for u, v in zip(vecs[a]["N"], vecs["P50"]["N"])]), "W": mean_ci_t19([u - v for u, v in zip(vecs[a]["W"], vecs["P50"]["W"])])}
            if a != "UL_S":
                nd = mean_ci_t19([u - v for u, v in zip(vecs[a]["N"], vecs["UL_S"]["N"])])
                wd = mean_ci_t19([u - v for u, v in zip(vecs[a]["W"], vecs["UL_S"]["W"])])
                vs_uls[a] = {"N": nd, "W": wd, "dualGatePass": (nd["ci95Low"] > -0.03) and (wd["ci95Low"] > 0.05)}
        out_doc = {"schemaVersion": "y13-norm-control-screen-v1", "sourceRun": "runs/042", "seedRange": "76001/77001 (n=20)", "byArm": by_arm, "vsP50": vs_p50, "vsUL_S": vs_uls}
        atomic_write_json(Path(args.out), out_doc, pretty=True)
        print("=== Y13 Collision-Free Local Norm Control Screen (76001/77001, n=20) ===")
        for a in ARMS:
            x = by_arm[a]
            ps = f" | vsP50 N={vs_p50[a]['N']['mean']*100:+.2f}pp W={vs_p50[a]['W']['mean']*100:+.2f}pp[{vs_p50[a]['W']['ci95Low']*100:+.2f}]" if a in vs_p50 else ""
            us = f" | vsULS N_lo={vs_uls[a]['N']['ci95Low']*100:+.2f} {'PASS' if vs_uls[a]['dualGatePass'] else 'FAIL'}" if a in vs_uls else ""
            print(f"  {a:25s}: N={x['N']['mean']*100:5.2f}% W={x['W']['mean']*100:5.2f}% dirs<=12.5={x['dirsLe125Of40']:2d}/40 coll={x['collOf40']:2d}/40{ps}{us}")
        print(f"[WRITE] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
