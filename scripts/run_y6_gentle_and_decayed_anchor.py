"""
SignalLab v0.7.0 Exploratory Y6: Gentle & Early-Decayed Local Self-Anchor Frontier (runs/033 & optional confirm runs/034).

Mechanistic hypothesis born from Block II (runs/025):
- Permanent ANCH_005 (beta=0.005 through ep 5000) lifted W to 34.28% (+3.72 pp vs P50) and cut low-score dirs to 1/40,
  but fighting convergence through ep 5000 pulled N down to 92.38% (-3.78 pp vs P50).
- Question: Can a gentler constant beta (0.001, 0.002, 0.003) OR an early-window / decayed local self-anchor
  (active during symmetry-breaking ep 0..1500/2500, then decayed/turned off so final N converges freely)
  preserve or exceed ANCH_005's W & low-risk gain WITHOUT paying the N penalty?
- Strictly disclosed: all ANCH_* arms require 128 floats of local self-snapshot (zero opponent access, zero old-partner access).
- Fresh non-overlapping seed blocks:
  - Screen (runs/033): baseSeedA=55001, baseSeedB=56001, step=10, n=20 pairs (40 directions).
  - Optional independent confirmation (runs/034): baseSeedA=57001, baseSeedB=58001, step=10, n=20 pairs.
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
    "ANCH_001",
    "ANCH_002",
    "ANCH_003",
    "ANCH_DEC_005_1500",
    "ANCH_DEC_010_1500",
    "ANCH_DEC_010_2500",
    "ANCH_STEP_005_1500",
]

ARM_SPECS: Dict[str, Dict[str, Any]] = {
    "UL_S":               {"alphaS": ONE_SHOT_FULL_ALPHA, "alphaR": 1.0,  "updS": True, "updR": False, "beta": 0.0,   "schedule": "none",   "until": 0,    "extraFloats": 0},
    "P50":                {"alphaS": 0.50,                "alphaR": 0.50, "updS": True, "updR": True,  "beta": 0.0,   "schedule": "none",   "until": 0,    "extraFloats": 0},
    "ANCH_001":           {"alphaS": 0.50,                "alphaR": 0.50, "updS": True, "updR": True,  "beta": 0.001, "schedule": "const",  "until": 5000, "extraFloats": 128},
    "ANCH_002":           {"alphaS": 0.50,                "alphaR": 0.50, "updS": True, "updR": True,  "beta": 0.002, "schedule": "const",  "until": 5000, "extraFloats": 128},
    "ANCH_003":           {"alphaS": 0.50,                "alphaR": 0.50, "updS": True, "updR": True,  "beta": 0.003, "schedule": "const",  "until": 5000, "extraFloats": 128},
    "ANCH_DEC_005_1500":  {"alphaS": 0.50,                "alphaR": 0.50, "updS": True, "updR": True,  "beta": 0.005, "schedule": "linear", "until": 1500, "extraFloats": 128},
    "ANCH_DEC_010_1500":  {"alphaS": 0.50,                "alphaR": 0.50, "updS": True, "updR": True,  "beta": 0.010, "schedule": "linear", "until": 1500, "extraFloats": 128},
    "ANCH_DEC_010_2500":  {"alphaS": 0.50,                "alphaR": 0.50, "updS": True, "updR": True,  "beta": 0.010, "schedule": "linear", "until": 2500, "extraFloats": 128},
    "ANCH_STEP_005_1500": {"alphaS": 0.50,                "alphaR": 0.50, "updS": True, "updR": True,  "beta": 0.005, "schedule": "const",  "until": 1500, "extraFloats": 128},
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
    return {k: ([list(row) for row in v] if k == "logits" else v) for k, v in pol.items()}


def scale_pol(pol: Dict[str, Any], alpha: float) -> None:
    if alpha != 1.0:
        pol["logits"] = [[x * alpha for x in row] for row in pol["logits"]]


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


def _eval_pair_sr(s_pol: Dict[str, Any], r_pol: Dict[str, Any], noise_p: float) -> Tuple[float, float]:
    sm = slp.softmax_matrix(s_pol["logits"])
    rm = slp.softmax_matrix(r_pol["logits"])
    return slp.compute_analytical_accuracy(sm, rm, noise_p), slp.compute_greedy_accuracy(sm, rm, noise_p)


def eval_pt(pair: Dict[str, Any], r_orig: Dict[str, Any], s_orig: Dict[str, Any], noise_p: float) -> Dict[str, Any]:
    n_soft, n_g = _eval_pair_sr(pair["sender"], pair["receiver"], noise_p)
    s_acc, s_g = _eval_pair_sr(pair["sender"], r_orig, noise_p)
    r_acc, r_g = _eval_pair_sr(s_orig, pair["receiver"], noise_p)
    return {
        "episodes": int(pair["episodes"]),
        "N": float(n_soft),
        "N_greedy": float(n_g),
        "S": float(s_acc),
        "R": float(r_acc),
        "M": 0.5 * (float(s_acc) + float(r_acc)),
        "W": min(float(s_acc), float(r_acc)),
        "S_greedy": float(s_g),
        "R_greedy": float(r_g),
        "W_greedy": min(float(s_g), float(r_g)),
    }


def run_arm_dir(
    arm: str,
    s_init: Dict[str, Any],
    r_init: Dict[str, Any],
    r_orig: Dict[str, Any],
    s_orig: Dict[str, Any],
    dir_seed: int,
    direction: str,
    cfg: Dict[str, Any],
    readapt_ep: int = 5000,
    checkpoints: Tuple[int, ...] = (0, 500, 1500, 3000, 5000),
) -> Dict[str, Any]:
    spec = ARM_SPECS[arm]
    s_p = clone_pol(s_init)
    r_p = clone_pol(r_init)
    scale_pol(s_p, spec["alphaS"])
    scale_pol(r_p, spec["alphaR"])
    s_ref = [list(row) for row in s_p["logits"]]
    r_ref = [list(row) for row in r_p["logits"]]

    pair = slp.create_readapt_state(s_p, r_p, dir_seed, f"y6-{arm}", rng_tag=f"y6-{direction}")
    bsz = int(cfg["batchSize"])
    noise_p = float(cfg["noiseP"])
    cps_out = []
    cp_set = set(checkpoints)
    if 0 in cp_set:
        cps_out.append(eval_pt(pair, r_orig, s_orig, noise_p))

    base_beta = float(spec["beta"])
    sched = spec["schedule"]
    until = int(spec["until"])

    while int(pair["episodes"]) < readapt_ep:
        ep_before = int(pair["episodes"])
        slp.train_batch_selective_instrumented(
            pair, cfg, decay_factor=1.0, decay_until=0, update_sender=spec["updS"], update_receiver=spec["updR"]
        )
        ep_after = int(pair["episodes"])
        if base_beta > 0.0 and ep_before < until:
            if sched == "const":
                eff_beta = base_beta
            elif sched == "linear":
                eff_beta = base_beta * max(0.0, 1.0 - ep_before / float(until))
            else:
                eff_beta = 0.0
            if eff_beta > 0.0:
                if spec["updS"]:
                    sl = pair["sender"]["logits"]
                    for i in range(len(sl)):
                        row = sl[i]
                        rrow = s_ref[i]
                        for j in range(len(row)):
                            row[j] -= eff_beta * (row[j] - rrow[j])
                if spec["updR"]:
                    rl = pair["receiver"]["logits"]
                    for i in range(len(rl)):
                        row = rl[i]
                        rrow = r_ref[i]
                        for j in range(len(row)):
                            row[j] -= eff_beta * (row[j] - rrow[j])
        if ep_after in cp_set:
            cps_out.append(eval_pt(pair, r_orig, s_orig, noise_p))

    return {
        "arm": arm,
        "extraStorageFloats": int(spec["extraFloats"]),
        "requiresOldPartnerAccess": False,
        "checkpoints": cps_out,
    }


def summarize_y6(store: Dict[str, Any], mode: str) -> Dict[str, Any]:
    rows = sorted(store["records"].values(), key=lambda r: r["pairIndex"])
    arms = list(store["effectiveSpec"]["arms"])
    by_arm = {}
    pair_vecs: Dict[str, Dict[str, List[float]]] = {a: {"N": [], "S": [], "R": [], "M": [], "W": []} for a in arms}
    risk_counts: Dict[str, Dict[str, int]] = {}
    for a in arms:
        pm_le = 0
        any_le = 0
        dirs_le = 0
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
        risk_counts[a] = {
            "pairMeanWLeChanceOf20": pm_le,
            "anyDirWLeChanceOf20": any_le,
            "totalDirsWLeChanceOf40": dirs_le,
        }
        by_arm[a] = {
            "extraStorageFloats": int(ARM_SPECS[a]["extraFloats"]),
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
    p50_risk_any = risk_counts["P50"]["anyDirWLeChanceOf20"] if "P50" in risk_counts else 999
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
            qual = (dw_m >= 0.025) and (dn_m >= -0.010) and (risk_counts[a]["anyDirWLeChanceOf20"] <= p50_risk_any)
            ranking.append({
                "arm": a,
                "N_mean": by_arm[a]["N"]["mean"],
                "W_mean": by_arm[a]["W"]["mean"],
                "N_minus_P50_pp": dn_m * 100.0,
                "W_minus_P50_pp": dw_m * 100.0,
                "dirsLe125Of40": risk_counts[a]["totalDirsWLeChanceOf40"],
                "anyDirLe125Of20": risk_counts[a]["anyDirWLeChanceOf20"],
                "passesBlock1DualGatesVsULS": contrasts_vs_uls[a]["passesBlock1DualGates"],
                "qualifiedUnderBlock2Bar": qual,
            })
    ranking.sort(key=lambda x: (-int(x["qualifiedUnderBlock2Bar"]), -x["W_mean"]))
    qualifiers = [x["arm"] for x in ranking if x["qualifiedUnderBlock2Bar"]]
    return {
        "schemaVersion": "y6-gentle-decayed-anchor-v1",
        "mode": mode,
        "sourceStudyId": store["studyId"],
        "seedRange": f"{store['effectiveSpec']['baseSeedA']}/{store['effectiveSpec']['baseSeedB']} (n={len(rows)})",
        "extraStorageDisclosure": "All ANCH_* arms store 128 floats of local post-shrink self-snapshot (zero opponent/old-partner access).",
        "byArmAt5000": by_arm,
        "contrastsVsP50": contrasts_vs_p50,
        "contrastsVsUL_S": contrasts_vs_uls,
        "candidateRanking": ranking,
        "qualifiersUnderBlock2Bar": qualifiers,
        "topCandidate": qualifiers[0] if qualifiers else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="SignalLab Y6 Gentle & Early-Decayed Local Self-Anchor Frontier")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=("screen", "confirm"), default="screen")
    ap.add_argument("--base-seed-a", type=int, default=55001)
    ap.add_argument("--base-seed-b", type=int, default=56001)
    ap.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--minutes", type=float, default=2.3)
    args = ap.parse_args()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in ARM_SPECS:
            raise ValueError(f"Unknown arm {a}")

    study_id = f"v070_y6_gentle_anchor_{args.mode}"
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
            "schemaVersion": "signallab-y6-anchor-v1",
            "createdAt": now,
            "studyId": study_id,
            "planHash": plan_hash,
            "coreLfSha256": hashlib.sha256((ROOT / "scripts" / "signallab_py.py").read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
            "runnerLfSha256": hashlib.sha256(Path(__file__).resolve().read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
            "effectiveSpec": effective,
        }
        atomic_write_json(mp, manifest, pretty=True)
        store = {
            "schemaVersion": "signallab-y6-anchor-v1",
            "studyId": study_id,
            "planHash": plan_hash,
            "createdAt": now,
            "updatedAt": now,
            "effectiveSpec": effective,
            "records": {},
        }
        atomic_write_json(rp, store)

    cfg = slp.merge_config({"K": 8, "noiseP": 0.0, "algoVersion": "py-ref-v1"})
    deadline = time.monotonic() + max(0.2, args.minutes) * 60.0
    newly_run, skipped = 0, 0
    for idx in range(20):
        sA = effective["baseSeedA"] + idx * 10
        sB = effective["baseSeedB"] + idx * 10
        key = f"{study_id}|{plan_hash[:12]}|pair{idx:02d}|s{sA}_{sB}"
        if args.resume and key in store["records"]:
            skipped += 1
            continue
        if STOP_FILE.exists():
            print(f"[STOP] STOP_REQUESTED present. total={len(store['records'])}/20")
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
            dirs_out[d] = {
                a: run_arm_dir(a, s_init, r_init, r_orig, s_orig, dseed, d, cfg)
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
        newly_run += 1
        print(f"[{study_id}] pair={idx:02d} ({sA}/{sB}) done ({elapsed:.2f}s)")

    if len(store["records"]) == 20:
        summary = summarize_y6(store, args.mode)
        atomic_write_json(Path(args.out), summary, pretty=True)
        print(f"=== Y6 ({args.mode}) Summary ({args.base_seed_a}/{args.base_seed_b}, n=20) ===")
        for a in arms:
            sa = summary["byArmAt5000"][a]
            rk = sa["lowScoreRisk"]
            print(
                f"  {a:20s}: N={sa['N']['mean']*100:5.2f}% [{sa['N']['ci95Low']*100:5.2f},{sa['N']['ci95High']*100:5.2f}] | "
                f"W={sa['W']['mean']*100:5.2f}% [{sa['W']['ci95Low']*100:5.2f},{sa['W']['ci95High']*100:5.2f}] | "
                f"dirs<=12.5={rk['totalDirsWLeChanceOf40']:2d}/40 (any={rk['anyDirWLeChanceOf20']:2d}/20)"
            )
        if summary["qualifiersUnderBlock2Bar"]:
            print(f"  [QUALIFIERS] {summary['qualifiersUnderBlock2Bar']} -> top={summary['topCandidate']}")
        else:
            print("  [QUALIFIERS] NONE passed strict Block II bar (W>=P50+2.5pp, N>=P50-1.0pp, risk<=P50)")
        print(f"[WRITE] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
