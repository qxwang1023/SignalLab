"""
SignalLab v0.7.0 Exploratory Y7b: Fair lr=12.0 & 15,000-Episode Long-Horizon Confirmation (runs/035).

Direct mechanistic follow-up to Y7 (runs/034) on a COMPLETELY FRESH unseen seed block (59001/60001, n=20):
1. Tests whether P50_LR_12 (0 extra floats, 0 opponent access) closes P50's -2 pp N gap at 5,000 ep
   against BOTH canonical UL_S (lr=8.0) AND fair matched UL_S_LR_12 (lr=12.0).
2. Tests combined zero-storage refinements: P50_LR12_M060 (lr=12 + marginalEntropyStart=0.60) and
   P50_LR12_E005 (lr=12 + entropyStart=0.05) and P50_LR12_M060_E005.
3. Extends ALL arms to 15,000 episodes (checkpoints 0, 500, 1500, 3000, 5000, 10000, 15000) to test
   whether P50's N deficit at 5k is transient logit-sharpening lag and whether W remains drift-free to 15k.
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
    "UL_S_LR_12",
    "P50",
    "P50_LR_12",
    "P50_LR12_M060",
    "P50_LR12_E005",
    "P50_LR12_M060_E005",
]

ARM_SPECS: Dict[str, Dict[str, Any]] = {
    "UL_S":               {"alpha0": (ONE_SHOT_FULL_ALPHA, 1.0), "upd": (True, False), "cfgOver": {}},
    "UL_S_LR_12":         {"alpha0": (ONE_SHOT_FULL_ALPHA, 1.0), "upd": (True, False), "cfgOver": {"lr": 12.0}},
    "P50":                {"alpha0": (0.50, 0.50),               "upd": (True, True),  "cfgOver": {}},
    "P50_LR_12":          {"alpha0": (0.50, 0.50),               "upd": (True, True),  "cfgOver": {"lr": 12.0}},
    "P50_LR12_M060":      {"alpha0": (0.50, 0.50),               "upd": (True, True),  "cfgOver": {"lr": 12.0, "marginalEntropyStart": 0.60}},
    "P50_LR12_E005":      {"alpha0": (0.50, 0.50),               "upd": (True, True),  "cfgOver": {"lr": 12.0, "entropyStart": 0.05}},
    "P50_LR12_M060_E005": {"alpha0": (0.50, 0.50),               "upd": (True, True),  "cfgOver": {"lr": 12.0, "marginalEntropyStart": 0.60, "entropyStart": 0.05}},
}

CHECKPOINTS = (0, 500, 1500, 3000, 5000, 10000, 15000)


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
        "n": n, "mean": m, "sd": sd, "halfCi95": half,
        "ci95Low": m - half, "ci95High": m + half,
        "min": min(vals), "max": max(vals), "median": st.median(vals),
        "posCount": sum(v > 0 for v in vals), "negCount": sum(v < 0 for v in vals),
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
) -> Dict[str, Any]:
    spec = ARM_SPECS[arm]
    s_p = clone_pol(s_init)
    r_p = clone_pol(r_init)
    scale_pol(s_p, spec["alpha0"][0])
    scale_pol(r_p, spec["alpha0"][1])
    cfg_arm = slp.merge_config({**base_cfg, **spec["cfgOver"]})
    pair = slp.create_readapt_state(s_p, r_p, dir_seed, f"y7b-{arm}", rng_tag=f"y7b-{direction}")
    noise_p = float(cfg_arm["noiseP"])
    cp_set = set(CHECKPOINTS)
    cps_out = [eval_pt(pair, r_orig, s_orig, noise_p)]
    upd_s, upd_r = spec["upd"]
    while int(pair["episodes"]) < 15000:
        slp.train_batch_selective_instrumented(
            pair, cfg_arm, decay_factor=1.0, decay_until=0, update_sender=upd_s, update_receiver=upd_r
        )
        if int(pair["episodes"]) in cp_set:
            cps_out.append(eval_pt(pair, r_orig, s_orig, noise_p))
    return {"arm": arm, "extraStorageFloats": 0, "requiresOldPartnerAccess": False, "checkpoints": cps_out}


def summarize_at_ep(rows: List[Dict[str, Any]], ep: int) -> Dict[str, Any]:
    by_arm = {}
    vecs: Dict[str, Dict[str, List[float]]] = {a: {"N": [], "S": [], "R": [], "M": [], "W": []} for a in ARMS}
    risks: Dict[str, Dict[str, int]] = {}
    for a in ARMS:
        pm_le = any_le = dirs_le = coll = 0
        for r in rows:
            ab = next(c for c in r["directions"]["AB"][a]["checkpoints"] if c["episodes"] == ep)
            ba = next(c for c in r["directions"]["BA"][a]["checkpoints"] if c["episodes"] == ep)
            np_v = 0.5 * (ab["N"] + ba["N"])
            wp_v = 0.5 * (ab["W"] + ba["W"])
            vecs[a]["N"].append(np_v)
            vecs[a]["S"].append(0.5 * (ab["S"] + ba["S"]))
            vecs[a]["R"].append(0.5 * (ab["R"] + ba["R"]))
            vecs[a]["M"].append(0.5 * (ab["M"] + ba["M"]))
            vecs[a]["W"].append(wp_v)
            if wp_v <= 0.125 + 1e-12:
                pm_le += 1
            if ab["W"] <= 0.125 + 1e-12 or ba["W"] <= 0.125 + 1e-12:
                any_le += 1
            dirs_le += int(ab["W"] <= 0.125 + 1e-12) + int(ba["W"] <= 0.125 + 1e-12)
            coll += int(ab["N_greedy"] < 0.999) + int(ba["N_greedy"] < 0.999)
        risks[a] = {
            "pairMeanWLeChanceOf20": pm_le,
            "anyDirWLeChanceOf20": any_le,
            "totalDirsWLeChanceOf40": dirs_le,
            "incompleteGreedyNDirsOf40": coll,
        }
        by_arm[a] = {
            "N": mean_ci_t19(vecs[a]["N"]),
            "S": mean_ci_t19(vecs[a]["S"]),
            "R": mean_ci_t19(vecs[a]["R"]),
            "M": mean_ci_t19(vecs[a]["M"]),
            "W": mean_ci_t19(vecs[a]["W"]),
            "lowScoreRisk": risks[a],
        }
    contrasts = {}
    for a in ARMS:
        if a in ("UL_S", "UL_S_LR_12"):
            continue
        vs_u8_n = mean_ci_t19([u - v for u, v in zip(vecs[a]["N"], vecs["UL_S"]["N"])])
        vs_u8_w = mean_ci_t19([u - v for u, v in zip(vecs[a]["W"], vecs["UL_S"]["W"])])
        vs_u12_n = mean_ci_t19([u - v for u, v in zip(vecs[a]["N"], vecs["UL_S_LR_12"]["N"])])
        vs_u12_w = mean_ci_t19([u - v for u, v in zip(vecs[a]["W"], vecs["UL_S_LR_12"]["W"])])
        vs_p50_n = mean_ci_t19([u - v for u, v in zip(vecs[a]["N"], vecs["P50"]["N"])])
        vs_p50_w = mean_ci_t19([u - v for u, v in zip(vecs[a]["W"], vecs["P50"]["W"])])
        contrasts[a] = {
            "vs_UL_S_lr8": {
                "N_diff": vs_u8_n, "W_diff": vs_u8_w,
                "dualGatePass": (vs_u8_n["ci95Low"] > -0.03) and (vs_u8_w["ci95Low"] > 0.05),
            },
            "vs_UL_S_lr12": {
                "N_diff": vs_u12_n, "W_diff": vs_u12_w,
                "dualGatePass": (vs_u12_n["ci95Low"] > -0.03) and (vs_u12_w["ci95Low"] > 0.05),
            },
            "vs_P50_lr8": {"N_diff": vs_p50_n, "W_diff": vs_p50_w},
        }
    return {"episodes": ep, "byArm": by_arm, "contrasts": contrasts}


def main() -> int:
    ap = argparse.ArgumentParser(description="SignalLab Y7b Fair lr=12 & 15k Long-Horizon Confirmation")
    ap.add_argument("--run-dir", default="runs/035")
    ap.add_argument("--out", default="reports/y7b_lr_horizon_confirm.json")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--minutes", type=float, default=2.3)
    args = ap.parse_args()

    study_id = "v070_y7b_lr_horizon_confirm"
    effective = {
        "studyId": study_id, "algoVersion": "py-ref-v1", "K": 8, "noiseP": 0.0,
        "numSeedPairs": 20, "baseSeedA": 59001, "baseSeedB": 60001, "seedStep": 10,
        "pretrainEpisodes": 15000, "readaptEpisodes": 15000, "arms": ARMS,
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
            "schemaVersion": "signallab-y7b-lr-horizon-v1", "createdAt": now, "studyId": study_id, "planHash": plan_hash,
            "coreLfSha256": hashlib.sha256((ROOT / "scripts" / "signallab_py.py").read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
            "runnerLfSha256": hashlib.sha256(Path(__file__).resolve().read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
            "effectiveSpec": effective,
        }
        atomic_write_json(mp, manifest, pretty=True)
        store = {"schemaVersion": "signallab-y7b-lr-horizon-v1", "studyId": study_id, "planHash": plan_hash, "createdAt": now, "updatedAt": now, "effectiveSpec": effective, "records": {}}
        atomic_write_json(rp, store)

    base_cfg = slp.merge_config({"K": 8, "noiseP": 0.0, "algoVersion": "py-ref-v1"})
    deadline = time.monotonic() + max(0.2, args.minutes) * 60.0
    for idx in range(20):
        sA, sB = 59001 + idx * 10, 60001 + idx * 10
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
            dirs_out[d] = {a: run_arm_dir(a, s_init, r_init, r_orig, s_orig, dseed, d, base_cfg) for a in ARMS}
        elapsed = time.perf_counter() - t0
        store["records"][key] = {"pairIndex": idx, "seedA": sA, "seedB": sB, "directions": dirs_out, "elapsedSeconds": round(elapsed, 4)}
        store["updatedAt"] = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
        atomic_write_json(rp, store)
        print(f"[{study_id}] pair={idx:02d} ({sA}/{sB}) done ({elapsed:.2f}s)")

    if len(store["records"]) == 20:
        rows = sorted(store["records"].values(), key=lambda r: r["pairIndex"])
        s5 = summarize_at_ep(rows, 5000)
        s15 = summarize_at_ep(rows, 15000)
        out_doc = {
            "schemaVersion": "y7b-lr-horizon-confirm-v1",
            "sourceRun": "runs/035",
            "seedRange": "59001/60001 (n=20 unseen pairs)",
            "extraStorageDisclosure": "ALL 7 arms use strictly 0 extra floats and 0 opponent/old-partner access.",
            "at5000": s5,
            "at15000": s15,
        }
        atomic_write_json(Path(args.out), out_doc, pretty=True)
        for tag, sec in (("5k", s5), ("15k", s15)):
            print(f"=== Y7b Fresh Unseen Confirmation @{tag} (59001/60001, n=20) ===")
            for a in ARMS:
                sa = sec["byArm"][a]
                rk = sa["lowScoreRisk"]
                extra = ""
                if a in sec["contrasts"]:
                    c8 = sec["contrasts"][a]["vs_UL_S_lr8"]
                    c12 = sec["contrasts"][a]["vs_UL_S_lr12"]
                    extra = (
                        f" | vsU8 N={c8['N_diff']['mean']*100:+.2f}[{c8['N_diff']['ci95Low']*100:+.2f}] W={c8['W_diff']['mean']*100:+.2f}[{c8['W_diff']['ci95Low']*100:+.2f}] {'PASS' if c8['dualGatePass'] else 'FAIL'}"
                        f" | vsU12 N={c12['N_diff']['mean']*100:+.2f}[{c12['N_diff']['ci95Low']*100:+.2f}] {'PASS' if c12['dualGatePass'] else 'FAIL'}"
                    )
                print(f"  {a:18s}: N={sa['N']['mean']*100:5.2f}% W={sa['W']['mean']*100:5.2f}% dirs<=12.5={rk['totalDirsWLeChanceOf40']:2d}/40 coll={rk['incompleteGreedyNDirsOf40']:2d}/40{extra}")
        print(f"[WRITE] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
