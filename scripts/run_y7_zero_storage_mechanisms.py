"""
SignalLab v0.7.0 Exploratory Y7: Zero-Extra-Storage Mechanistic Ablations of P50 (runs/034 & optional confirm runs/035).

Scientific motivation from Block I (runs/024), Block II (runs/025), Y2, and Y6 (runs/033):
- Every local self-anchor (ANCH_*) requires 128 floats of extra storage and still follows a strict N-W tradeoff
  (Y6 showed even gentle/decayed anchors yielded 0/7 qualifiers under the Block II bar).
- Why did P50 miss Block I Gate 1 by 0.12 pp (-2.21 [-3.12, -1.31] pp vs -3.0 pp)?
  1) Slower final sharpening / 2/20 pairs stalling at 7/8 signal collisions (N ~ 91% vs UL_S 98.8%).
  2) Spontaneous early one-sided symmetry breaking on 6/40 dirs (W <= 12.5%).
- Question: With STRICTLY ZERO extra storage (0 floats) and ZERO opponent/old-partner access under the exact
  same 5,000-episode budget, can tuning P50's local RL dynamics (marginal entropy collision breaking,
  policy entropy sharpness, learning rate, row-norm equalization at ep=0, or two-stage shrink)
  strictly improve N, W, or low-score risk relative to P50?

Fresh non-overlapping seed blocks:
- Screen (runs/034): baseSeedA=57001, baseSeedB=58001, step=10, n=20 pairs (40 directions).
- Optional independent confirmation (runs/035): baseSeedA=59001, baseSeedB=60001, step=10, n=20 pairs.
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

DEFAULT_ARMS = [
    "UL_S",
    "P50",
    "P50_MARG_040",
    "P50_MARG_060",
    "P50_ENT_005",
    "P50_LR_10",
    "P50_LR_12",
    "P50_LR_WARM",
    "P50_ROW_EQ",
    "P50_STAGE_70x70",
]

ARM_SPECS: Dict[str, Dict[str, Any]] = {
    "UL_S":            {"alpha0": (ONE_SHOT_FULL_ALPHA, 1.0), "upd": (True, False), "cfgOver": {}, "rowEq": False, "stage2": None, "lrWarm": None},
    "P50":             {"alpha0": (0.50, 0.50), "upd": (True, True), "cfgOver": {}, "rowEq": False, "stage2": None, "lrWarm": None},
    "P50_MARG_040":    {"alpha0": (0.50, 0.50), "upd": (True, True), "cfgOver": {"marginalEntropyStart": 0.40}, "rowEq": False, "stage2": None, "lrWarm": None},
    "P50_MARG_060":    {"alpha0": (0.50, 0.50), "upd": (True, True), "cfgOver": {"marginalEntropyStart": 0.60}, "rowEq": False, "stage2": None, "lrWarm": None},
    "P50_ENT_005":     {"alpha0": (0.50, 0.50), "upd": (True, True), "cfgOver": {"entropyStart": 0.05}, "rowEq": False, "stage2": None, "lrWarm": None},
    "P50_LR_10":       {"alpha0": (0.50, 0.50), "upd": (True, True), "cfgOver": {"lr": 10.0}, "rowEq": False, "stage2": None, "lrWarm": None},
    "P50_LR_12":       {"alpha0": (0.50, 0.50), "upd": (True, True), "cfgOver": {"lr": 12.0}, "rowEq": False, "stage2": None, "lrWarm": None},
    "P50_LR_WARM":     {"alpha0": (0.50, 0.50), "upd": (True, True), "cfgOver": {}, "rowEq": False, "stage2": None, "lrWarm": (1000, 4.0, 10.0)},
    "P50_ROW_EQ":      {"alpha0": (0.50, 0.50), "upd": (True, True), "cfgOver": {}, "rowEq": True, "stage2": None, "lrWarm": None},
    "P50_STAGE_70x70": {"alpha0": (0.70, 0.70), "upd": (True, True), "cfgOver": {}, "rowEq": False, "stage2": (500, 0.70), "lrWarm": None},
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


def equalize_row_norms(pol: Dict[str, Any]) -> None:
    """Purely local ep=0 row L2 norm equalization (preserves mean L2 norm and every row's argmax/ordering)."""
    norms = []
    for row in pol["logits"]:
        mean_r = sum(row) / len(row)
        c = [x - mean_r for x in row]
        nrm = math.sqrt(sum(x * x for x in c))
        norms.append((c, nrm))
    nz = [nrm for _, nrm in norms if nrm > 1e-12]
    if not nz:
        return
    target = sum(nz) / len(nz)
    for i, (c, nrm) in enumerate(norms):
        if nrm > 1e-12:
            s = target / nrm
            pol["logits"][i] = [x * s for x in c]


def eval_sr(s_pol: Dict[str, Any], r_pol: Dict[str, Any], noise_p: float) -> Tuple[float, float]:
    sm = slp.softmax_matrix(s_pol["logits"])
    rm = slp.softmax_matrix(r_pol["logits"])
    return slp.compute_analytical_accuracy(sm, rm, noise_p), slp.compute_greedy_accuracy(sm, rm, noise_p)


def eval_pt(pair: Dict[str, Any], r_orig: Dict[str, Any], s_orig: Dict[str, Any], noise_p: float) -> Dict[str, Any]:
    ns, ng = eval_sr(pair["sender"], pair["receiver"], noise_p)
    sa, sg = eval_sr(pair["sender"], r_orig, noise_p)
    ra, rg = eval_sr(s_orig, pair["receiver"], noise_p)
    return {
        "episodes": int(pair["episodes"]),
        "N": float(ns),
        "N_greedy": float(ng),
        "S": float(sa),
        "R": float(ra),
        "M": 0.5 * (float(sa) + float(ra)),
        "W": min(float(sa), float(ra)),
        "W_greedy": min(float(sg), float(rg)),
    }


def mean_ci_t19(vals: List[float]) -> Dict[str, Any]:
    n = len(vals)
    m = st.mean(vals)
    sd = st.stdev(vals) if n > 1 else 0.0
    half = (T_CRIT_19 * sd / math.sqrt(n)) if n == 20 else (1.96 * sd / math.sqrt(max(1, n)))
    return {
        "n": n,
        "mean": m,
        "sd": sd,
        "halfCi95": half,
        "ci95Low": m - half,
        "ci95High": m + half,
        "min": min(vals),
        "max": max(vals),
        "median": st.median(vals),
        "posCount": sum(v > 0 for v in vals),
        "negCount": sum(v < 0 for v in vals),
    }


def run_arm_dir(
    arm: str,
    s_init: Dict[str, Any],
    r_init: Dict[str, Any],
    r_orig: Dict[str, Any],
    s_orig: Dict[str, Any],
    dir_seed: int,
    direction: str,
    base_cfg: Dict[str, Any],
    readapt_ep: int = 5000,
    checkpoints: Tuple[int, ...] = (0, 500, 1500, 3000, 5000),
) -> Dict[str, Any]:
    spec = ARM_SPECS[arm]
    s_p = clone_pol(s_init)
    r_p = clone_pol(r_init)
    scale_pol(s_p, spec["alpha0"][0])
    scale_pol(r_p, spec["alpha0"][1])
    if spec["rowEq"]:
        equalize_row_norms(s_p)
        equalize_row_norms(r_p)

    cfg_arm = slp.merge_config({**base_cfg, **spec["cfgOver"]})
    pair = slp.create_readapt_state(s_p, r_p, dir_seed, f"y7-{arm}", rng_tag=f"y7-{direction}")
    noise_p = float(cfg_arm["noiseP"])
    cp_set = set(checkpoints)
    cps_out = []
    if 0 in cp_set:
        cps_out.append(eval_pt(pair, r_orig, s_orig, noise_p))

    upd_s, upd_r = spec["upd"]
    stage2 = spec["stage2"]
    lr_warm = spec["lrWarm"]

    while int(pair["episodes"]) < readapt_ep:
        ep_before = int(pair["episodes"])
        if stage2 is not None and ep_before == stage2[0]:
            scale_pol(pair["sender"], stage2[1])
            scale_pol(pair["receiver"], stage2[1])
        cur_cfg = cfg_arm
        if lr_warm is not None:
            cut_ep, lr_early, lr_late = lr_warm
            cur_cfg = {**cfg_arm, "lr": (lr_early if ep_before < cut_ep else lr_late)}
        slp.train_batch_selective_instrumented(
            pair, cur_cfg, decay_factor=1.0, decay_until=0, update_sender=upd_s, update_receiver=upd_r
        )
        ep_after = int(pair["episodes"])
        if ep_after in cp_set:
            cps_out.append(eval_pt(pair, r_orig, s_orig, noise_p))

    return {
        "arm": arm,
        "extraStorageFloats": 0,
        "requiresOldPartnerAccess": False,
        "checkpoints": cps_out,
    }


def summarize_y7(store: Dict[str, Any], mode: str) -> Dict[str, Any]:
    rows = sorted(store["records"].values(), key=lambda r: r["pairIndex"])
    arms = list(store["effectiveSpec"]["arms"])
    by_arm = {}
    pair_vecs: Dict[str, Dict[str, List[float]]] = {a: {"N": [], "S": [], "R": [], "M": [], "W": []} for a in arms}
    risk_counts: Dict[str, Dict[str, int]] = {}
    for a in arms:
        pm_le = 0
        any_le = 0
        dirs_le = 0
        coll_dirs = 0
        for r in rows:
            ab = r["directions"]["AB"][a]["checkpoints"][-1]
            ba = r["directions"]["BA"][a]["checkpoints"][-1]
            n_p = 0.5 * (ab["N"] + ba["N"])
            s_p = 0.5 * (ab["S"] + ba["S"])
            r_p = 0.5 * (ab["R"] + ba["R"])
            m_p = 0.5 * (ab["M"] + ba["M"])
            w_p = 0.5 * (ab["W"] + ba["W"])
            pair_vecs[a]["N"].append(n_p)
            pair_vecs[a]["S"].append(s_p)
            pair_vecs[a]["R"].append(r_p)
            pair_vecs[a]["M"].append(m_p)
            pair_vecs[a]["W"].append(w_p)
            if w_p <= 0.125 + 1e-12:
                pm_le += 1
            if ab["W"] <= 0.125 + 1e-12 or ba["W"] <= 0.125 + 1e-12:
                any_le += 1
            dirs_le += int(ab["W"] <= 0.125 + 1e-12) + int(ba["W"] <= 0.125 + 1e-12)
            coll_dirs += int(ab["N_greedy"] < 0.999) + int(ba["N_greedy"] < 0.999)
        risk_counts[a] = {
            "pairMeanWLeChanceOf20": pm_le,
            "anyDirWLeChanceOf20": any_le,
            "totalDirsWLeChanceOf40": dirs_le,
            "incompleteGreedyNDirsOf40": coll_dirs,
        }
        by_arm[a] = {
            "extraStorageFloats": 0,
            "requiresOldPartnerAccess": False,
            "N": mean_ci_t19(pair_vecs[a]["N"]),
            "S": mean_ci_t19(pair_vecs[a]["S"]),
            "R": mean_ci_t19(pair_vecs[a]["R"]),
            "M": mean_ci_t19(pair_vecs[a]["M"]),
            "W": mean_ci_t19(pair_vecs[a]["W"]),
            "lowScoreRisk": risk_counts[a],
        }

    contrasts_vs_p50 = {}
    contrasts_vs_uls = {}
    ranking = []
    p50_any = risk_counts["P50"]["anyDirWLeChanceOf20"] if "P50" in risk_counts else 999
    for a in arms:
        if "P50" in pair_vecs and a != "P50":
            dn = mean_ci_t19([u - v for u, v in zip(pair_vecs[a]["N"], pair_vecs["P50"]["N"])])
            dw = mean_ci_t19([u - v for u, v in zip(pair_vecs[a]["W"], pair_vecs["P50"]["W"])])
            contrasts_vs_p50[a] = {"N_minus_P50": dn, "W_minus_P50": dw}
        if "UL_S" in pair_vecs and a != "UL_S":
            dn_u = mean_ci_t19([u - v for u, v in zip(pair_vecs[a]["N"], pair_vecs["UL_S"]["N"])])
            dw_u = mean_ci_t19([u - v for u, v in zip(pair_vecs[a]["W"], pair_vecs["UL_S"]["W"])])
            contrasts_vs_uls[a] = {
                "N_minus_UL_S": dn_u,
                "W_minus_UL_S": dw_u,
                "passesBlock1DualGates": (dn_u["ci95Low"] > -0.03) and (dw_u["ci95Low"] > 0.05),
            }
        if a not in ("UL_S", "P50"):
            dn_m = contrasts_vs_p50[a]["N_minus_P50"]["mean"]
            dw_m = contrasts_vs_p50[a]["W_minus_P50"]["mean"]
            # Two explicit bars:
            # 1) Block II W-boost bar: W >= P50 + 2.5pp, N >= P50 - 1.0pp, anyDir <= P50
            # 2) Pareto N-closing bar: passes Block I dual gates vs UL_S, N > P50 (CI95 low > 0), W >= P50 - 1.0pp, anyDir <= P50
            w_qual = (dw_m >= 0.025) and (dn_m >= -0.010) and (risk_counts[a]["anyDirWLeChanceOf20"] <= p50_any)
            n_pareto = (
                contrasts_vs_uls[a]["passesBlock1DualGates"]
                and (contrasts_vs_p50[a]["N_minus_P50"]["ci95Low"] > 0.0)
                and (dw_m >= -0.010)
                and (risk_counts[a]["anyDirWLeChanceOf20"] <= p50_any)
            )
            ranking.append({
                "arm": a,
                "N_mean": by_arm[a]["N"]["mean"],
                "W_mean": by_arm[a]["W"]["mean"],
                "N_minus_P50_pp": dn_m * 100.0,
                "W_minus_P50_pp": dw_m * 100.0,
                "N_minus_ULS_ciLow_pp": contrasts_vs_uls[a]["N_minus_UL_S"]["ci95Low"] * 100.0,
                "W_minus_ULS_ciLow_pp": contrasts_vs_uls[a]["W_minus_UL_S"]["ci95Low"] * 100.0,
                "dirsLe125Of40": risk_counts[a]["totalDirsWLeChanceOf40"],
                "incompleteGreedyNDirsOf40": risk_counts[a]["incompleteGreedyNDirsOf40"],
                "passesBlock1DualGatesVsULS": contrasts_vs_uls[a]["passesBlock1DualGates"],
                "qualifiedUnderBlock2WBar": w_qual,
                "qualifiedUnderParetoNBar": n_pareto,
            })
    ranking.sort(key=lambda x: (-int(x["qualifiedUnderBlock2WBar"]), -int(x["qualifiedUnderParetoNBar"]), -x["W_mean"], -x["N_mean"]))
    return {
        "schemaVersion": "y7-zero-storage-mechanisms-v1",
        "mode": mode,
        "sourceStudyId": store["studyId"],
        "seedRange": f"{store['effectiveSpec']['baseSeedA']}/{store['effectiveSpec']['baseSeedB']} (n={len(rows)})",
        "extraStorageDisclosure": "ALL arms strictly use 0 extra floats and 0 opponent/old-partner access.",
        "byArmAt5000": by_arm,
        "contrastsVsP50": contrasts_vs_p50,
        "contrastsVsUL_S": contrasts_vs_uls,
        "candidateRanking": ranking,
        "wBarQualifiers": [x["arm"] for x in ranking if x["qualifiedUnderBlock2WBar"]],
        "nParetoQualifiers": [x["arm"] for x in ranking if x["qualifiedUnderParetoNBar"]],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="SignalLab Y7 Zero-Extra-Storage Mechanistic Ablations")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=("screen", "confirm"), default="screen")
    ap.add_argument("--base-seed-a", type=int, default=57001)
    ap.add_argument("--base-seed-b", type=int, default=58001)
    ap.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--minutes", type=float, default=2.3)
    args = ap.parse_args()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in ARM_SPECS:
            raise ValueError(f"Unknown arm {a}")

    study_id = f"v070_y7_zero_storage_{args.mode}"
    effective = {
        "studyId": study_id,
        "mode": args.mode,
        "algoVersion": "py-ref-v1",
        "K": 8,
        "noiseP": 0.0,
        "numSeedPairs": 20,
        "baseSeedA": int(args.base_seed_a),
        "baseSeedB": int(args.base_seed_b),
        "seedStep": 10,
        "pretrainEpisodes": 15000,
        "readaptEpisodes": 5000,
        "arms": arms,
    }
    plan_hash = rv.canonical_hash(effective)
    run_dir = Path(args.run_dir)
    mp = run_dir / "run_manifest.json"
    rp = run_dir / "results.json"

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
            "schemaVersion": "signallab-y7-zero-storage-v1",
            "createdAt": now,
            "studyId": study_id,
            "planHash": plan_hash,
            "coreLfSha256": hashlib.sha256((ROOT / "scripts" / "signallab_py.py").read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
            "runnerLfSha256": hashlib.sha256(Path(__file__).resolve().read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
            "effectiveSpec": effective,
        }
        atomic_write_json(mp, manifest, pretty=True)
        store = {
            "schemaVersion": "signallab-y7-zero-storage-v1",
            "studyId": study_id,
            "planHash": plan_hash,
            "createdAt": now,
            "updatedAt": now,
            "effectiveSpec": effective,
            "records": {},
        }
        atomic_write_json(rp, store)

    base_cfg = slp.merge_config({"K": 8, "noiseP": 0.0, "algoVersion": "py-ref-v1"})
    deadline = time.monotonic() + max(0.2, args.minutes) * 60.0
    for idx in range(20):
        sA = effective["baseSeedA"] + idx * 10
        sB = effective["baseSeedB"] + idx * 10
        key = f"{study_id}|{plan_hash[:12]}|pair{idx:02d}|s{sA}_{sB}"
        if args.resume and key in store["records"]:
            continue
        if STOP_FILE.exists():
            print(f"[STOP] STOP_REQUESTED present. total={len(store['records'])}/20")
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
            dirs_out[d] = {
                a: run_arm_dir(a, s_init, r_init, r_orig, s_orig, dseed, d, base_cfg)
                for a in arms
            }

        elapsed = time.perf_counter() - t0
        store["records"][key] = {
            "pairIndex": idx,
            "seedA": sA,
            "seedB": sB,
            "directions": dirs_out,
            "elapsedSeconds": round(elapsed, 4),
        }
        store["updatedAt"] = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
        atomic_write_json(rp, store)
        print(f"[{study_id}] pair={idx:02d} ({sA}/{sB}) done ({elapsed:.2f}s)")

    if len(store["records"]) == 20:
        summary = summarize_y7(store, args.mode)
        atomic_write_json(Path(args.out), summary, pretty=True)
        print(f"=== Y7 ({args.mode}) Zero-Extra-Storage Summary ({args.base_seed_a}/{args.base_seed_b}, n=20) ===")
        for a in arms:
            sa = summary["byArmAt5000"][a]
            rk = sa["lowScoreRisk"]
            g_str = ""
            if a in summary["contrastsVsUL_S"]:
                cu = summary["contrastsVsUL_S"][a]
                g_str = f" | vsULS N={cu['N_minus_UL_S']['mean']*100:+.2f}[{cu['N_minus_UL_S']['ci95Low']*100:+.2f}] W={cu['W_minus_UL_S']['mean']*100:+.2f}[{cu['W_minus_UL_S']['ci95Low']*100:+.2f}] {'DUAL_PASS' if cu['passesBlock1DualGates'] else 'FAIL'}"
            print(
                f"  {a:16s}: N={sa['N']['mean']*100:5.2f}% W={sa['W']['mean']*100:5.2f}% | "
                f"dirs<=12.5={rk['totalDirsWLeChanceOf40']:2d}/40 coll={rk['incompleteGreedyNDirsOf40']:2d}/40{g_str}"
            )
        print(f"  [W-BAR QUALIFIERS]    {summary['wBarQualifiers']}")
        print(f"  [N-PARETO QUALIFIERS] {summary['nParetoQualifiers']}")
        print(f"[WRITE] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
