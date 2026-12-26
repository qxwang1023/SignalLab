"""
SignalLab v0.7.0 Exploratory Y12: Direct Test of Local Logit-Norm Control During the ep 200-1000 Bifurcation Window (runs/040).

Mechanistic prediction derived directly from Y11 (runs/039):
- Y11 Part A showed P50's spontaneous one-sided collapse directions bifurcate specifically during ep 200-1000.
- Y11 Part B causally proved that equalizing Frobenius logit norms (||L_S||_F == ||L_R||_F) at Hop 2 lifts bilateral W
  by +16.36 pp [+13.01, +19.70] with zero extra weight storage.
- Question: On single-hop bilateral adaptation (K=8, p=0, 5,000 ep), can clamping each agent's own centered Frobenius
  logit norm ||L(t)||_F locally to its initial post-shrink norm ||L(0+)||_F during the early bifurcation window
  (0..600 / 0..1000 / 0..1500, strictly 0 opponent access, 0 extra policy storage!), OR syncing the single scalar
  ||L||_F between S and R (disclosed: 1 scalar float exchanged, 0 weight access), suppress P50's one-sided collapses
  and lift W without hurting N?

Fresh non-overlapping seed block: baseSeedA=72001, baseSeedB=73001, step=10, n=20 pairs (40 dirs).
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
    "P50_LOCAL_NORM_600",
    "P50_LOCAL_NORM_1000",
    "P50_LOCAL_NORM_1500",
    "P50_LOCAL_ROWCAP_1000",
    "P50_SYNC_NORM_0",
    "P50_SYNC_NORM_1000",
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


def centered_frob_norm(logits: List[List[float]]) -> float:
    acc = 0.0
    for row in logits:
        m = sum(row) / len(row)
        for x in row:
            d = x - m
            acc += d * d
    return math.sqrt(acc)


def set_centered_frob_norm(pol: Dict[str, Any], target_norm: float) -> None:
    cur = centered_frob_norm(pol["logits"])
    if cur <= 1e-12:
        return
    s = target_norm / cur
    for i, row in enumerate(pol["logits"]):
        m = sum(row) / len(row)
        pol["logits"][i] = [(x - m) * s for x in row]


def clamp_row_norms_to_target(pol: Dict[str, Any], target_row_norms: List[float]) -> None:
    """Purely local per-row L2 norm maintenance (preserves each row's direction/argmax, prevents single-row collapse/runaway)."""
    for i, row in enumerate(pol["logits"]):
        m = sum(row) / len(row)
        c = [x - m for x in row]
        nrm = math.sqrt(sum(x * x for x in c))
        if nrm > 1e-12:
            s = target_row_norms[i] / nrm
            pol["logits"][i] = [x * s for x in c]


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


def run_arm_dir(arm: str, s_init: Dict[str, Any], r_init: Dict[str, Any], r_orig: Dict[str, Any], s_orig: Dict[str, Any], dir_seed: int, d: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
    sp, rp = clone_pol(s_init), clone_pol(r_init)
    if arm == "UL_S":
        scale_pol(sp, ONE_SHOT_FULL_ALPHA)
        upd_s, upd_r = True, False
    else:
        scale_pol(sp, 0.50)
        scale_pol(rp, 0.50)
        upd_s, upd_r = True, True

    s_n0 = centered_frob_norm(sp["logits"])
    r_n0 = centered_frob_norm(rp["logits"])
    s_rn0 = [math.sqrt(sum((x - sum(row)/len(row))**2 for x in row)) for row in sp["logits"]]
    r_rn0 = [math.sqrt(sum((x - sum(row)/len(row))**2 for x in row)) for row in rp["logits"]]

    if arm in ("P50_SYNC_NORM_0", "P50_SYNC_NORM_1000"):
        g0 = math.sqrt(max(1e-12, s_n0 * r_n0))
        set_centered_frob_norm(sp, g0)
        set_centered_frob_norm(rp, g0)

    pair = slp.create_readapt_state(sp, rp, dir_seed, f"y12-{arm}", rng_tag=f"y12-{d}")
    while int(pair["episodes"]) < 5000:
        slp.train_batch_selective_instrumented(pair, cfg, decay_factor=1.0, decay_until=0, update_sender=upd_s, update_receiver=upd_r)
        ep = int(pair["episodes"])
        if arm == "P50_LOCAL_NORM_600" and ep <= 600:
            set_centered_frob_norm(pair["sender"], s_n0)
            set_centered_frob_norm(pair["receiver"], r_n0)
        elif arm == "P50_LOCAL_NORM_1000" and ep <= 1000:
            set_centered_frob_norm(pair["sender"], s_n0)
            set_centered_frob_norm(pair["receiver"], r_n0)
        elif arm == "P50_LOCAL_NORM_1500" and ep <= 1500:
            set_centered_frob_norm(pair["sender"], s_n0)
            set_centered_frob_norm(pair["receiver"], r_n0)
        elif arm == "P50_LOCAL_ROWCAP_1000" and ep <= 1000:
            clamp_row_norms_to_target(pair["sender"], s_rn0)
            clamp_row_norms_to_target(pair["receiver"], r_rn0)
        elif arm == "P50_SYNC_NORM_1000" and ep <= 1000:
            sn = centered_frob_norm(pair["sender"]["logits"])
            rn = centered_frob_norm(pair["receiver"]["logits"])
            gm = math.sqrt(max(1e-12, sn * rn))
            set_centered_frob_norm(pair["sender"], gm)
            set_centered_frob_norm(pair["receiver"], gm)

    ns, ng = eval_sr(pair["sender"], pair["receiver"])
    sa, _ = eval_sr(pair["sender"], r_orig)
    ra, _ = eval_sr(s_orig, pair["receiver"])
    return {"N": float(ns), "N_greedy": float(ng), "S": float(sa), "R": float(ra), "M": 0.5 * (float(sa) + float(ra)), "W": min(float(sa), float(ra))}


def main() -> int:
    ap = argparse.ArgumentParser(description="SignalLab Y12 Local Norm-Clamp & Scalar Sync Bifurcation Control (runs/040)")
    ap.add_argument("--run-dir", default="runs/040")
    ap.add_argument("--out", default="reports/y12_norm_clamp.json")
    ap.add_argument("--base-seed-a", type=int, default=72001)
    ap.add_argument("--base-seed-b", type=int, default=73001)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--minutes", type=float, default=2.3)
    args = ap.parse_args()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    study_id = "v070_y12_norm_clamp"
    effective = {"studyId": study_id, "algoVersion": "py-ref-v1", "K": 8, "noiseP": 0.0, "numSeedPairs": 20, "baseSeedA": args.base_seed_a, "baseSeedB": args.base_seed_b, "seedStep": 10, "arms": arms}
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
            "schemaVersion": "signallab-y12-normclamp-v1", "createdAt": now, "studyId": study_id, "planHash": plan_hash,
            "coreLfSha256": hashlib.sha256((ROOT / "scripts" / "signallab_py.py").read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
            "runnerLfSha256": hashlib.sha256(Path(__file__).resolve().read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
            "effectiveSpec": effective,
        }
        atomic_write_json(mp, manifest, pretty=True)
        store = {"schemaVersion": "signallab-y12-normclamp-v1", "studyId": study_id, "planHash": plan_hash, "createdAt": now, "updatedAt": now, "effectiveSpec": effective, "records": {}}
        atomic_write_json(rp, store)

    cfg = slp.merge_config({"K": 8, "noiseP": 0.0, "algoVersion": "py-ref-v1"})
    deadline = time.monotonic() + max(0.2, args.minutes) * 60.0
    for idx in range(20):
        sA, sB = args.base_seed_a + idx * 10, args.base_seed_b + idx * 10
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
        ta = slp.create_pair_state(sA, "A", cfg)
        tb = slp.create_pair_state(sB, "B", cfg)
        slp.train_pair_to_episodes(ta, 15000, cfg)
        slp.train_pair_to_episodes(tb, 15000, cfg)
        dirs_out = {}
        for d in ("AB", "BA"):
            if d == "AB":
                s_init, r_init, r_orig, s_orig, dseed = ta["sender"], tb["receiver"], ta["receiver"], tb["sender"], sA * 31 + sB
            else:
                s_init, r_init, r_orig, s_orig, dseed = tb["sender"], ta["receiver"], tb["receiver"], ta["sender"], sB * 31 + sA
            dirs_out[d] = {a: run_arm_dir(a, s_init, r_init, r_orig, s_orig, dseed, d, cfg) for a in arms}
        elapsed = time.perf_counter() - t0
        store["records"][key] = {"pairIndex": idx, "seedA": sA, "seedB": sB, "directions": dirs_out, "elapsedSeconds": round(elapsed, 4)}
        store["updatedAt"] = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
        atomic_write_json(rp, store)
        print(f"[{study_id}] pair={idx:02d} ({sA}/{sB}) done ({elapsed:.2f}s)")

    if len(store["records"]) == 20:
        rows = sorted(store["records"].values(), key=lambda r: r["pairIndex"])
        by_arm = {}
        vecs = {a: {"N": [], "W": []} for a in arms}
        for a in arms:
            dirs_le = any_le = coll = 0
            for r in rows:
                ab, ba = r["directions"]["AB"][a], r["directions"]["BA"][a]
                vecs[a]["N"].append(0.5 * (ab["N"] + ba["N"]))
                vecs[a]["W"].append(0.5 * (ab["W"] + ba["W"]))
                dirs_le += int(ab["W"] <= 0.125 + 1e-12) + int(ba["W"] <= 0.125 + 1e-12)
                any_le += int(ab["W"] <= 0.125 + 1e-12 or ba["W"] <= 0.125 + 1e-12)
                coll += int(ab["N_greedy"] < 0.999) + int(ba["N_greedy"] < 0.999)
            by_arm[a] = {
                "N": mean_ci_t19(vecs[a]["N"]),
                "W": mean_ci_t19(vecs[a]["W"]),
                "dirsLe125Of40": dirs_le,
                "anyDirLe125Of20": any_le,
                "collOf40": coll,
                "requiresScalarNormSync": a.startswith("P50_SYNC"),
            }
        vs_p50 = {}
        vs_uls = {}
        for a in arms:
            if a != "P50" and "P50" in vecs:
                vs_p50[a] = {
                    "N_diff": mean_ci_t19([u - v for u, v in zip(vecs[a]["N"], vecs["P50"]["N"])]),
                    "W_diff": mean_ci_t19([u - v for u, v in zip(vecs[a]["W"], vecs["P50"]["W"])]),
                }
            if a != "UL_S" and "UL_S" in vecs:
                nd = mean_ci_t19([u - v for u, v in zip(vecs[a]["N"], vecs["UL_S"]["N"])])
                wd = mean_ci_t19([u - v for u, v in zip(vecs[a]["W"], vecs["UL_S"]["W"])])
                vs_uls[a] = {"N_diff": nd, "W_diff": wd, "dualGatePass": (nd["ci95Low"] > -0.03) and (wd["ci95Low"] > 0.05)}

        out_doc = {
            "schemaVersion": "y12-norm-clamp-v1",
            "sourceRun": str(run_dir).replace("\\", "/"),
            "seedRange": f"{args.base_seed_a}/{args.base_seed_b} (n=20 unseen pairs)",
            "byArm": by_arm,
            "contrastsVsP50": vs_p50,
            "contrastsVsUL_S": vs_uls,
        }
        atomic_write_json(Path(args.out), out_doc, pretty=True)
        print(f"=== Y12 Norm-Clamp & Scalar-Sync Bifurcation Control ({args.base_seed_a}/{args.base_seed_b}, n=20) ===")
        for a in arms:
            x = by_arm[a]
            pstr = ""
            if a in vs_p50:
                pstr = f" | vsP50 N={vs_p50[a]['N_diff']['mean']*100:+.2f}pp W={vs_p50[a]['W_diff']['mean']*100:+.2f}pp[{vs_p50[a]['W_diff']['ci95Low']*100:+.2f},{vs_p50[a]['W_diff']['ci95High']*100:+.2f}]"
            ustr = f" | vsULS {'PASS' if vs_uls[a]['dualGatePass'] else 'FAIL'}" if a in vs_uls else ""
            print(f"  {a:22s}: N={x['N']['mean']*100:5.2f}% W={x['W']['mean']*100:5.2f}% dirs<=12.5={x['dirsLe125Of40']:2d}/40 coll={x['collOf40']:2d}/40{pstr}{ustr}")
        print(f"[WRITE] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
