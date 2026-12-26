"""
SignalLab v0.7.0 Exploratory Y11: Exact Gradient-Norm Bifurcation Dynamics & Causal Hop-2 Norm-Match Test (runs/039).

Two tightly linked mechanistic investigations on fresh unseen seeds (69001/70001/71001, n=20):
1. Part A (Single-hop gradient bifurcation, 69001/70001, n=20 pairs / 40 dirs):
   Directly instruments every batch across ep=0..5000 for [SH_S, AS_35_65, AS_65_35, P50, P70, E] to measure:
   - Exact single-batch update L2 norms ||dL_S||_F and ||dL_R||_F at checkpoints [25, 50, 100, 200, 500, 1000, 2000, 5000]
   - Instantaneous sender gradient share s_share = ||dL_S|| / (||dL_S|| + ||dL_R||)
   - Cumulative Frobenius displacement ||L(t) - L(0+)||_F and absolute asymmetry |s_disp - r_disp| / (s_disp + r_disp)
   - Separates P50's balanced directions (W > 12.5%) vs spontaneous symmetry-breaking collapse directions (W <= 12.5%)
     to reveal the EXACT episode window where symmetry breaks!
2. Part B (Causal test of Y9's Veteran-Agent Asymmetry Trap, 69001/70001/71001, n=20 triples):
   Tests whether matching the fresh Hop-2 partner's logit Frobenius norm to the veteran agent's post-Hop-1 norm
   (P50_HOP2_NORM_MATCH, strictly 0 extra floats) causally eliminates the 87%-vs-13% one-sided veteran overwrite
   observed in Y9 (P50_HOP2_RAW)!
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

PART_A_ARMS = ["SH_S", "AS_35_65", "AS_65_35", "P50", "P70", "E"]
PART_A_SPECS = {
    "SH_S":     (ONE_SHOT_FULL_ALPHA, 1.0),
    "AS_35_65": (0.35, 0.65),
    "AS_65_35": (0.65, 0.35),
    "P50":      (0.50, 0.50),
    "P70":      (0.70, 0.70),
    "E":        (ONE_SHOT_FULL_ALPHA, ONE_SHOT_FULL_ALPHA),
}
TRAJ_CPS = (25, 50, 100, 200, 500, 1000, 2000, 5000)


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


def frob_diff(a: List[List[float]], b: List[List[float]]) -> float:
    acc = 0.0
    for ra, rb in zip(a, b):
        # Center each row difference since softmax is shift-invariant per row
        diffs = [x - y for x, y in zip(ra, rb)]
        md = sum(diffs) / len(diffs)
        for d in diffs:
            c = d - md
            acc += c * c
    return math.sqrt(acc)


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


def trace_arm(
    arm: str, s_init: Dict[str, Any], r_init: Dict[str, Any], r_orig: Dict[str, Any], s_orig: Dict[str, Any],
    dir_seed: int, d: str, cfg: Dict[str, Any]
) -> Dict[str, Any]:
    aS, aR = PART_A_SPECS[arm]
    sp, rp = clone_pol(s_init), clone_pol(r_init)
    scale_pol(sp, aS)
    scale_pol(rp, aR)
    s0 = slp.clone_matrix(sp["logits"])
    r0 = slp.clone_matrix(rp["logits"])
    norm_s0 = centered_frob_norm(s0)
    norm_r0 = centered_frob_norm(r0)

    pair = slp.create_readapt_state(sp, rp, dir_seed, f"y11-{arm}", rng_tag=f"y11-{d}")
    cp_set = set(TRAJ_CPS)
    traj = []
    cum_step_s = 0.0
    cum_step_r = 0.0

    while int(pair["episodes"]) < 5000:
        prev_s = slp.clone_matrix(pair["sender"]["logits"])
        prev_r = slp.clone_matrix(pair["receiver"]["logits"])
        slp.train_batch_selective_instrumented(pair, cfg, decay_factor=1.0, decay_until=0, update_sender=True, update_receiver=True)
        step_s = frob_diff(pair["sender"]["logits"], prev_s)
        step_r = frob_diff(pair["receiver"]["logits"], prev_r)
        cum_step_s += step_s
        cum_step_r += step_r
        ep = int(pair["episodes"])
        if ep in cp_set:
            disp_s = frob_diff(pair["sender"]["logits"], s0)
            disp_r = frob_diff(pair["receiver"]["logits"], r0)
            ns, _ = eval_sr(pair["sender"], pair["receiver"])
            sa, _ = eval_sr(pair["sender"], r_orig)
            ra, _ = eval_sr(s_orig, pair["receiver"])
            g_tot = step_s + step_r
            c_tot = cum_step_s + cum_step_r
            d_tot = disp_s + disp_r
            traj.append({
                "ep": ep,
                "stepS": step_s, "stepR": step_r,
                "stepShareS": (step_s / g_tot) if g_tot > 1e-15 else 0.5,
                "cumStepShareS": (cum_step_s / c_tot) if c_tot > 1e-15 else 0.5,
                "dispS": disp_s, "dispR": disp_r,
                "dispAsym": abs(disp_s - disp_r) / d_tot if d_tot > 1e-15 else 0.0,
                "normS": centered_frob_norm(pair["sender"]["logits"]),
                "normR": centered_frob_norm(pair["receiver"]["logits"]),
                "N": ns, "S": sa, "R": ra, "W": min(sa, ra),
            })
    return {"normS0": norm_s0, "normR0": norm_r0, "normRatioS0": norm_s0 / max(1e-12, norm_r0), "traj": traj}


def run_part_b_causal_hop2(ta: Dict[str, Any], tb: Dict[str, Any], tc: Dict[str, Any], base_seed: int, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Compare Hop-2 RAW (0.50/0.50 on mismatched norms) vs NORM_MATCH (match fresh Team C's norm to veteran before 0.50)."""
    # Hop 1: P50 on (ta.sender, tb.receiver) and symmetrically (tb.sender, ta.receiver)
    def run_hop_p(si, ri, aS, aR, sd, tag):
        sp, rp = clone_pol(si), clone_pol(ri)
        scale_pol(sp, aS); scale_pol(rp, aR)
        p = slp.create_readapt_state(sp, rp, sd, tag, rng_tag=tag)
        while int(p["episodes"]) < 5000:
            slp.train_batch_selective_instrumented(p, cfg, update_sender=True, update_receiver=True)
        return p

    p1_s = run_hop_p(ta["sender"], tb["receiver"], 0.50, 0.50, base_seed + 11, "y11b-s1")
    p1_r = run_hop_p(tb["sender"], ta["receiver"], 0.50, 0.50, base_seed + 12, "y11b-r1")

    vet_s_norm = centered_frob_norm(p1_s["sender"]["logits"])
    fresh_rc_norm = centered_frob_norm(tc["receiver"]["logits"])
    vet_r_norm = centered_frob_norm(p1_r["receiver"]["logits"])
    fresh_sc_norm = centered_frob_norm(tc["sender"]["logits"])

    res = {
        "normRatio_vetS_over_freshRC": vet_s_norm / max(1e-12, fresh_rc_norm),
        "normRatio_vetR_over_freshSC": vet_r_norm / max(1e-12, fresh_sc_norm),
    }

    for mode in ("P50_HOP2_RAW", "P50_HOP2_NORM_MATCH", "P50_HOP2_TARGET_NORM"):
        if mode == "P50_HOP2_RAW":
            a_vet_s, a_fc_r = 0.50, 0.50
            a_fc_s, a_vet_r = 0.50, 0.50
        elif mode == "P50_HOP2_NORM_MATCH":
            # Shrink fresh partner C down to match veteran's post-Hop-1 norm, THEN apply 0.50 to both!
            a_vet_s, a_fc_r = 0.50, 0.50 * (vet_s_norm / max(1e-12, fresh_rc_norm))
            a_fc_s, a_vet_r = 0.50 * (vet_r_norm / max(1e-12, fresh_sc_norm)), 0.50
        else:
            # Equalize BOTH agents to exact 0.50 * fresh_norm (boosting veteran up instead of over-shrinking!)
            target_s = 0.50 * fresh_rc_norm
            target_r = 0.50 * fresh_sc_norm
            a_vet_s, a_fc_r = target_s / max(1e-12, vet_s_norm), 0.50
            a_fc_s, a_vet_r = 0.50, target_r / max(1e-12, vet_r_norm)

        p2_s = run_hop_p(p1_s["sender"], tc["receiver"], a_vet_s, a_fc_r, base_seed + 21, f"y11b-{mode}-s2")
        p2_r = run_hop_p(tc["sender"], p1_r["receiver"], a_fc_s, a_vet_r, base_seed + 22, f"y11b-{mode}-r2")

        n2_s, _ = eval_sr(p2_s["sender"], p2_s["receiver"])
        n2_r, _ = eval_sr(p2_r["sender"], p2_r["receiver"])
        s2_b0, _ = eval_sr(p2_s["sender"], ta["receiver"])
        s2_b1a, _ = eval_sr(p2_s["sender"], p1_s["receiver"])
        r2_c, _ = eval_sr(tc["sender"], p2_s["receiver"])
        r2_b0, _ = eval_sr(ta["sender"], p2_r["receiver"])
        r2_b1a, _ = eval_sr(p1_r["sender"], p2_r["receiver"])
        s2_c, _ = eval_sr(p2_r["sender"], tc["receiver"])

        res[mode] = {
            "N2": 0.5 * (n2_s + n2_r),
            "vetBack0_mean": 0.5 * (s2_b0 + r2_b0),
            "vetBack1_adap_mean": 0.5 * (s2_b1a + r2_b1a),
            "freshC_back_mean": 0.5 * (r2_c + s2_c),
            "hop2_W_vetB1_vs_freshC": 0.5 * (min(s2_b1a, r2_c) + min(r2_b1a, s2_c)),
            "hop2_W_vetB0_vs_freshC": 0.5 * (min(s2_b0, r2_c) + min(r2_b0, s2_c)),
        }
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="SignalLab Y11 Gradient-Norm Bifurcation & Causal Hop-2 Norm-Match (runs/039)")
    ap.add_argument("--run-dir", default="runs/039")
    ap.add_argument("--out", default="reports/y11_gradient_bifurcation.json")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--minutes", type=float, default=2.3)
    args = ap.parse_args()

    study_id = "v070_y11_gradient_bifurcation"
    effective = {"studyId": study_id, "algoVersion": "py-ref-v1", "K": 8, "noiseP": 0.0, "numTriples": 20, "baseSeedA": 69001, "baseSeedB": 70001, "baseSeedC": 71001, "seedStep": 10, "partAArms": PART_A_ARMS}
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
            "schemaVersion": "signallab-y11-gradbif-v1", "createdAt": now, "studyId": study_id, "planHash": plan_hash,
            "coreLfSha256": hashlib.sha256((ROOT / "scripts" / "signallab_py.py").read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
            "runnerLfSha256": hashlib.sha256(Path(__file__).resolve().read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
            "effectiveSpec": effective,
        }
        atomic_write_json(mp, manifest, pretty=True)
        store = {"schemaVersion": "signallab-y11-gradbif-v1", "studyId": study_id, "planHash": plan_hash, "createdAt": now, "updatedAt": now, "effectiveSpec": effective, "records": {}}
        atomic_write_json(rp, store)

    cfg = slp.merge_config({"K": 8, "noiseP": 0.0, "algoVersion": "py-ref-v1"})
    deadline = time.monotonic() + max(0.2, args.minutes) * 60.0
    for idx in range(20):
        sA, sB, sC = 69001 + idx * 10, 70001 + idx * 10, 71001 + idx * 10
        key = f"{study_id}|{plan_hash[:12]}|triple{idx:02d}|s{sA}_{sB}_{sC}"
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
        tc = slp.create_pair_state(sC, "C", cfg)
        slp.train_pair_to_episodes(ta, 15000, cfg)
        slp.train_pair_to_episodes(tb, 15000, cfg)
        slp.train_pair_to_episodes(tc, 15000, cfg)

        part_a = {}
        for d in ("AB", "BA"):
            if d == "AB":
                s_init, r_init, r_orig, s_orig, dseed = ta["sender"], tb["receiver"], ta["receiver"], tb["sender"], sA * 31 + sB
            else:
                s_init, r_init, r_orig, s_orig, dseed = tb["sender"], ta["receiver"], tb["receiver"], ta["sender"], sB * 31 + sA
            part_a[d] = {a: trace_arm(a, s_init, r_init, r_orig, s_orig, dseed, d, cfg) for a in PART_A_ARMS}

        part_b = run_part_b_causal_hop2(ta, tb, tc, sA * 31 + sB * 7 + sC, cfg)
        elapsed = time.perf_counter() - t0
        store["records"][key] = {"pairIndex": idx, "seedA": sA, "seedB": sB, "seedC": sC, "partA": part_a, "partB": part_b, "elapsedSeconds": round(elapsed, 4)}
        store["updatedAt"] = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
        atomic_write_json(rp, store)
        print(f"[{study_id}] triple={idx:02d} ({sA}/{sB}/{sC}) done ({elapsed:.2f}s)")

    if len(store["records"]) == 20:
        rows = sorted(store["records"].values(), key=lambda r: r["pairIndex"])
        # Summarize Part A trajectory by arm
        pa_sum = {}
        for a in PART_A_ARMS:
            by_ep = {}
            for ci, ep in enumerate(TRAJ_CPS):
                sh = [0.5 * (r["partA"]["AB"][a]["traj"][ci]["cumStepShareS"] + r["partA"]["BA"][a]["traj"][ci]["cumStepShareS"]) for r in rows]
                as_v = [0.5 * (r["partA"]["AB"][a]["traj"][ci]["dispAsym"] + r["partA"]["BA"][a]["traj"][ci]["dispAsym"]) for r in rows]
                wv = [0.5 * (r["partA"]["AB"][a]["traj"][ci]["W"] + r["partA"]["BA"][a]["traj"][ci]["W"]) for r in rows]
                by_ep[str(ep)] = {
                    "cumStepShareS_mean": st.mean(sh),
                    "dispAsym_mean": st.mean(as_v),
                    "W_mean": st.mean(wv),
                }
            pa_sum[a] = {
                "normRatioS0_mean": st.mean([0.5 * (r["partA"]["AB"][a]["normRatioS0"] + r["partA"]["BA"][a]["normRatioS0"]) for r in rows]),
                "trajectory": by_ep,
            }

        # P50 balanced vs collapsed directions trajectory comparison!
        p50_bal, p50_col = [], []
        for r in rows:
            for d in ("AB", "BA"):
                tr = r["partA"][d]["P50"]["traj"]
                if tr[-1]["W"] <= 0.125 + 1e-12:
                    p50_col.append(tr)
                else:
                    p50_bal.append(tr)
        p50_split = {
            "balancedDirs": len(p50_bal),
            "collapsedDirs": len(p50_col),
            "byEp": {
                str(ep): {
                    "balanced_dispAsym": st.mean([t[ci]["dispAsym"] for t in p50_bal]) if p50_bal else None,
                    "collapsed_dispAsym": st.mean([t[ci]["dispAsym"] for t in p50_col]) if p50_col else None,
                }
                for ci, ep in enumerate(TRAJ_CPS)
            },
        }

        # Summarize Part B causal Hop-2 norm-match test!
        pb_sum = {
            "vetOverFreshNormRatio": mean_ci_t19([0.5 * (r["partB"]["normRatio_vetS_over_freshRC"] + r["partB"]["normRatio_vetR_over_freshSC"]) for r in rows]),
            "byMode": {},
        }
        for m in ("P50_HOP2_RAW", "P50_HOP2_NORM_MATCH", "P50_HOP2_TARGET_NORM"):
            pb_sum["byMode"][m] = {
                fld: mean_ci_t19([r["partB"][m][fld] for r in rows])
                for fld in ("N2", "vetBack0_mean", "vetBack1_adap_mean", "freshC_back_mean", "hop2_W_vetB1_vs_freshC", "hop2_W_vetB0_vs_freshC")
            }
        # Paired contrast: TARGET_NORM - RAW & NORM_MATCH - RAW on hop2_W_vetB1_vs_freshC
        pb_sum["contrasts"] = {
            "TARGET_NORM_minus_RAW_W_B1vsC": mean_ci_t19([r["partB"]["P50_HOP2_TARGET_NORM"]["hop2_W_vetB1_vs_freshC"] - r["partB"]["P50_HOP2_RAW"]["hop2_W_vetB1_vs_freshC"] for r in rows]),
            "NORM_MATCH_minus_RAW_W_B1vsC": mean_ci_t19([r["partB"]["P50_HOP2_NORM_MATCH"]["hop2_W_vetB1_vs_freshC"] - r["partB"]["P50_HOP2_RAW"]["hop2_W_vetB1_vs_freshC"] for r in rows]),
        }

        out_doc = {
            "schemaVersion": "y11-gradient-bifurcation-v1",
            "sourceRun": "runs/039",
            "seedRange": "69001/70001/71001 (n=20 triples)",
            "partA_gradientBifurcation": pa_sum,
            "partA_p50BalancedVsCollapsed": p50_split,
            "partB_causalHop2NormMatch": pb_sum,
        }
        atomic_write_json(Path(args.out), out_doc, pretty=True)
        print("=== Y11 Part A: Gradient-Norm Bifurcation (cumStepShareS @25 -> @500 -> @5000 | dispAsym@5k | W@5k) ===")
        for a in PART_A_ARMS:
            t = pa_sum[a]["trajectory"]
            print(
                f"  {a:10s}: normRatioS0={pa_sum[a]['normRatioS0_mean']:5.2f} | "
                f"cumShareS 25={t['25']['cumStepShareS_mean']*100:5.1f}% -> 500={t['500']['cumStepShareS_mean']*100:5.1f}% -> 5k={t['5000']['cumStepShareS_mean']*100:5.1f}% | "
                f"dispAsym@5k={t['5000']['dispAsym_mean']:.3f} | W@5k={t['5000']['W_mean']*100:5.2f}%"
            )
        print(f"  P50 split: balanced={p50_split['balancedDirs']}/40 vs collapsed={p50_split['collapsedDirs']}/40 | dispAsym @200/@500/@1000/@5000:")
        for ep in ("200", "500", "1000", "5000"):
            e = p50_split["byEp"][ep]
            print(f"    ep={ep:4s}: bal={e['balanced_dispAsym']} vs col={e['collapsed_dispAsym']}")
        print(f"=== Y11 Part B: Causal Hop-2 Norm-Match Test (vet/fresh norm ratio = {pb_sum['vetOverFreshNormRatio']['mean']:.3f}) ===")
        for m in ("P50_HOP2_RAW", "P50_HOP2_NORM_MATCH", "P50_HOP2_TARGET_NORM"):
            x = pb_sum["byMode"][m]
            print(
                f"  {m:22s}: N2={x['N2']['mean']*100:5.2f}% | vetBack1={x['vetBack1_adap_mean']['mean']*100:5.2f}% | "
                f"freshC={x['freshC_back_mean']['mean']*100:5.2f}% | W(B1,C)={x['hop2_W_vetB1_vs_freshC']['mean']*100:5.2f}% | vetBack0={x['vetBack0_mean']['mean']*100:5.2f}%"
            )
        c1 = pb_sum["contrasts"]["TARGET_NORM_minus_RAW_W_B1vsC"]
        c2 = pb_sum["contrasts"]["NORM_MATCH_minus_RAW_W_B1vsC"]
        print(f"  Causal lift W(B1,C): TARGET_NORM - RAW = {c1['mean']*100:+.2f}pp [{c1['ci95Low']*100:+.2f},{c1['ci95High']*100:+.2f}] | NORM_MATCH - RAW = {c2['mean']*100:+.2f}pp [{c2['ci95Low']*100:+.2f},{c2['ci95High']*100:+.2f}]")
        print(f"[WRITE] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
