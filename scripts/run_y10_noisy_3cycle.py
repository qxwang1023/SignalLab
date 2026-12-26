"""
SignalLab v0.7.0 Exploratory Y10: Three-Cycle Repeated Switching Under Realistic Channel Noise (p = 0.1, runs/038).

Motivation from Block IV (runs/028, p=0) and Y8 (runs/036, p=0.1):
- Under noiseless p=0, P50 and P70 were closely matched on 3-cycle switching (worstOldW=26.97% vs 27.71%).
- Under p=0.1 noise (ceil=90%), Y8 showed P70 slightly led P50 on BOTH N (85.06% vs 84.90%) and W (28.47% vs 26.53%).
- Question: Across 3 full repeated switching cycles (old <-> new) under p=0.1 noise, which zero-storage method
  has the smallest overall loss (comparing P50, P70, P50_LR_12, UL_S, UL_S_reshrink, E)?
Fresh non-overlapping seed block: baseSeedA=67001, baseSeedB=68001, step=10, n=20 pairs (40 dirs).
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

ARMS = ["P50", "P70", "P50_LR_12", "UL_S", "UL_S_reshrink", "E"]
ARM_SPECS = {
    "P50":           {"alpha": (0.50, 0.50), "upd": (True, True),  "lr": 8.0,  "reshrink": False},
    "P70":           {"alpha": (0.70, 0.70), "upd": (True, True),  "lr": 8.0,  "reshrink": False},
    "P50_LR_12":     {"alpha": (0.50, 0.50), "upd": (True, True),  "lr": 12.0, "reshrink": False},
    "UL_S":          {"alpha": (ONE_SHOT_FULL_ALPHA, 1.0), "upd": (True, False), "lr": 8.0, "reshrink": False},
    "UL_S_reshrink": {"alpha": (ONE_SHOT_FULL_ALPHA, 1.0), "upd": (True, False), "lr": 8.0, "reshrink": True},
    "E":             {"alpha": (ONE_SHOT_FULL_ALPHA, ONE_SHOT_FULL_ALPHA), "upd": (True, True), "lr": 8.0, "reshrink": False},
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


def run_noisy_3cycle_arm(
    arm: str, s_init: Dict[str, Any], r_init: Dict[str, Any], s_orig: Dict[str, Any], r_orig: Dict[str, Any],
    dir_seed: int, d: str, base_cfg: Dict[str, Any]
) -> Dict[str, Any]:
    sp = ARM_SPECS[arm]
    cfg = slp.merge_config({**base_cfg, "lr": sp["lr"]})
    noise_p = float(cfg["noiseP"])
    bsz = int(cfg["batchSize"])

    # Initial 5k swap
    s0, r0 = clone_pol(s_init), clone_pol(r_init)
    scale_pol(s0, sp["alpha"][0])
    scale_pol(r0, sp["alpha"][1])
    p0 = slp.create_readapt_state(s0, r0, dir_seed, f"y10-init-{arm}", rng_tag=f"y10-init-{d}")
    for _ in range(5000 // bsz):
        slp.train_batch_selective_instrumented(p0, cfg, update_sender=sp["upd"][0], update_receiver=sp["upd"][1])
    s_act, r_act = clone_pol(p0["sender"]), clone_pol(p0["receiver"])

    segs = []
    worst_n = 1.0
    worst_w = 1.0
    for c in range(1, 4):
        s_st, _ = eval_sr(s_act, r_orig, noise_p)
        r_st, _ = eval_sr(s_orig, r_act, noise_p)
        w_st = min(s_st, r_st)

        # Return segment (1k per active role)
        sw = clone_pol(s_act)
        if sp["reshrink"]:
            scale_pol(sw, ONE_SHOT_FULL_ALPHA)
        ps = slp.create_readapt_state(sw, r_orig, dir_seed + 600000 + c * 100 + 1, "y10RetS", rng_tag=f"y10-c{c}-S-{d}")
        for _ in range(1000 // bsz):
            slp.train_batch_selective_instrumented(ps, cfg, update_sender=True, update_receiver=False)
        s_ret = clone_pol(ps["sender"])

        if sp["upd"][1]:
            rw = clone_pol(r_act)
            pr = slp.create_readapt_state(s_orig, rw, dir_seed + 600000 + c * 100 + 2, "y10RetR", rng_tag=f"y10-c{c}-R-{d}")
            for _ in range(1000 // bsz):
                slp.train_batch_selective_instrumented(pr, cfg, update_sender=False, update_receiver=True)
            r_ret = clone_pol(pr["receiver"])
        else:
            r_ret = clone_pol(r_act)

        s_ed, _ = eval_sr(s_ret, r_orig, noise_p)
        r_ed, _ = eval_sr(s_orig, r_ret, noise_p)
        w_ed = min(s_ed, r_ed)
        sw_both, _ = eval_sr(s_ret, r_ret, noise_p)

        # New-partner segment (2k)
        sn, rn = clone_pol(s_ret), clone_pol(r_ret)
        if sp["reshrink"]:
            scale_pol(sn, ONE_SHOT_FULL_ALPHA)
        pn = slp.create_readapt_state(sn, rn, dir_seed + 600000 + c * 100 + 3, "y10New", rng_tag=f"y10-c{c}-N-{d}")
        for _ in range(2000 // bsz):
            slp.train_batch_selective_instrumented(pn, cfg, update_sender=sp["upd"][0], update_receiver=sp["upd"][1])
        s_next, r_next = clone_pol(pn["sender"]), clone_pol(pn["receiver"])
        n_ed, _ = eval_sr(s_next, r_next, noise_p)
        sa_n, _ = eval_sr(s_next, r_orig, noise_p)
        ra_n, _ = eval_sr(s_orig, r_next, noise_p)
        w_af = min(sa_n, ra_n)

        worst_n = min(worst_n, sw_both, n_ed)
        worst_w = min(worst_w, w_st, w_ed, w_af)
        segs.append({"cycle": c, "retStartW": w_st, "retEndW": w_ed, "swInstant": sw_both, "newEndN": n_ed, "afterNewW": w_af})
        s_act, r_act = s_next, r_next

    return {
        "cycles": segs,
        "worstN": worst_n, "worstOldW": worst_w,
        "meanEndN": sum(x["newEndN"] for x in segs) / 3.0,
        "meanEndOldW": sum(x["retEndW"] for x in segs) / 3.0,
        "meanSwInstant": sum(x["swInstant"] for x in segs) / 3.0,
        "meanAfterNewW": sum(x["afterNewW"] for x in segs) / 3.0,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="SignalLab Y10 Noisy p=0.1 Three-Cycle Switching (runs/038)")
    ap.add_argument("--run-dir", default="runs/038")
    ap.add_argument("--out", default="reports/y10_noisy_3cycle.json")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--minutes", type=float, default=2.3)
    args = ap.parse_args()

    study_id = "v070_y10_noisy_3cycle"
    effective = {"studyId": study_id, "algoVersion": "py-ref-v1", "K": 8, "noiseP": 0.1, "ceiling": 0.90, "numSeedPairs": 20, "baseSeedA": 67001, "baseSeedB": 68001, "seedStep": 10, "arms": ARMS}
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
            "schemaVersion": "signallab-y10-noisy3c-v1", "createdAt": now, "studyId": study_id, "planHash": plan_hash,
            "coreLfSha256": hashlib.sha256((ROOT / "scripts" / "signallab_py.py").read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
            "runnerLfSha256": hashlib.sha256(Path(__file__).resolve().read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
            "effectiveSpec": effective,
        }
        atomic_write_json(mp, manifest, pretty=True)
        store = {"schemaVersion": "signallab-y10-noisy3c-v1", "studyId": study_id, "planHash": plan_hash, "createdAt": now, "updatedAt": now, "effectiveSpec": effective, "records": {}}
        atomic_write_json(rp, store)

    base_cfg = slp.merge_config({"K": 8, "noiseP": 0.1, "algoVersion": "py-ref-v1"})
    deadline = time.monotonic() + max(0.2, args.minutes) * 60.0
    for idx in range(20):
        sA, sB = 67001 + idx * 10, 68001 + idx * 10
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
            dirs_out[d] = {a: run_noisy_3cycle_arm(a, s_init, r_init, s_orig, r_orig, dseed, d, base_cfg) for a in ARMS}
        elapsed = time.perf_counter() - t0
        store["records"][key] = {"pairIndex": idx, "seedA": sA, "seedB": sB, "directions": dirs_out, "elapsedSeconds": round(elapsed, 4)}
        store["updatedAt"] = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
        atomic_write_json(rp, store)
        print(f"[{study_id}] pair={idx:02d} ({sA}/{sB}) done ({elapsed:.2f}s)")

    if len(store["records"]) == 20:
        rows = sorted(store["records"].values(), key=lambda r: r["pairIndex"])
        by_arm = {}
        for a in ARMS:
            agg = {}
            for fld in ("meanEndN", "meanEndOldW", "meanSwInstant", "worstN", "worstOldW", "meanAfterNewW"):
                vals = [0.5 * (r["directions"]["AB"][a][fld] + r["directions"]["BA"][a][fld]) for r in rows]
                agg[fld] = mean_ci_t19(vals)
            by_arm[a] = agg
        p70_vs_p50 = {}
        for fld in ("meanEndN", "meanEndOldW", "worstN", "worstOldW"):
            dvals = [
                0.5 * (r["directions"]["AB"]["P70"][fld] + r["directions"]["BA"]["P70"][fld])
                - 0.5 * (r["directions"]["AB"]["P50"][fld] + r["directions"]["BA"]["P50"][fld])
                for r in rows
            ]
            p70_vs_p50[fld] = mean_ci_t19(dvals)
        out_doc = {
            "schemaVersion": "y10-noisy-3cycle-v1",
            "sourceRun": "runs/038",
            "seedRange": "67001/68001 (n=20 unseen pairs, K=8, p=0.1, ceiling=90%)",
            "byArm": by_arm,
            "P70_minus_P50": p70_vs_p50,
        }
        atomic_write_json(Path(args.out), out_doc, pretty=True)
        print("=== Y10 Noisy p=0.1 Three-Cycle Switching (67001/68001, ceil=90%) ===")
        for a in ARMS:
            x = by_arm[a]
            print(
                f"  {a:14s}: endN={x['meanEndN']['mean']*100:5.2f}% endOldW={x['meanEndOldW']['mean']*100:5.2f}% "
                f"swInst={x['meanSwInstant']['mean']*100:5.2f}% worstN={x['worstN']['mean']*100:5.2f}% worstOldW={x['worstOldW']['mean']*100:5.2f}%"
            )
        print(
            f"  P70 - P50: endN={p70_vs_p50['meanEndN']['mean']*100:+.2f}pp | endOldW={p70_vs_p50['meanEndOldW']['mean']*100:+.2f}pp "
            f"[{p70_vs_p50['meanEndOldW']['ci95Low']*100:+.2f},{p70_vs_p50['meanEndOldW']['ci95High']*100:+.2f}] | "
            f"worstOldW={p70_vs_p50['worstOldW']['mean']*100:+.2f}pp [{p70_vs_p50['worstOldW']['ci95Low']*100:+.2f},{p70_vs_p50['worstOldW']['ci95High']*100:+.2f}]"
        )
        print(f"[WRITE] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
