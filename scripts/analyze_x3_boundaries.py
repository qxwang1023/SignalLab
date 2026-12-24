#!/usr/bin/env python3
"""
Exploratory Extension X3: Out-of-Domain Noise & Capacity Generalization + Chaos 12.5% Invariant.

Analyzes:
  - X3a (runs/021): Locked candidate UL_S vs A, B, C, E under K=8, channel noise p=0.20 (ceiling 80.0%).
    Strictly uses noisy channel transition matrix T(p) — NEVER zero-noise formulas!
  - X3b (runs/022): Locked candidate UL_S vs A, B, C, E under capacity bottleneck K=4, p=0.0 (ceiling 50.0%).
  - X3c (chaos invariant): Independent small-sample check (n=4 fresh pairs 35001/36001) at p=(K-1)/K
    for K in {2, 4, 8}, verifying analytical accuracy == 0.125, noisy greedy accuracy == 0.125,
    and mutual information == 0.0 bits across pretrain + training trajectories.

Outputs: reports/x3_boundary_generalization.json
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import run_validation as rv
import signallab_py as slp

T_CRIT_95 = {
    1: 12.706205, 2: 4.302653, 3: 3.182446, 4: 2.776445, 5: 2.570582,
    9: 2.262157, 14: 2.144787, 18: 2.100922, 19: 2.093024, 20: 2.085963,
}


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def summarize(vals: List[float]) -> Dict[str, Any]:
    n = len(vals)
    if n == 0:
        return {"n": 0, "mean": 0.0}
    mean = sum(vals) / n
    s = sorted(vals)
    med = s[n // 2] if n % 2 == 1 else 0.5 * (s[n // 2 - 1] + s[n // 2])
    var = sum((x - mean) ** 2 for x in vals) / (n - 1) if n > 1 else 0.0
    sd = math.sqrt(max(0.0, var))
    se = sd / math.sqrt(n) if n > 0 else 0.0
    t_crit = T_CRIT_95.get(n - 1, 1.959964)
    half = t_crit * se
    return {
        "n": n,
        "mean": round(mean, 6),
        "median": round(med, 6),
        "sd": round(sd, 6),
        "halfCi95": round(half, 6),
        "ci95Low": round(mean - half, 6),
        "ci95High": round(mean + half, 6),
        "min": round(s[0], 6),
        "max": round(s[-1], 6),
        "posCount": sum(1 for x in vals if x > 1e-12),
        "negCount": sum(1 for x in vals if x < -1e-12),
        "eqCount": sum(1 for x in vals if abs(x) <= 1e-12),
    }


def analyze_retention_domain(run_dir: Path, cfg_path: Path, expected_k: int, expected_noise_p: float) -> Dict[str, Any]:
    store = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    man = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    run_lbl = str(run_dir.relative_to(ROOT)).replace("\\", "/")
    rv.validate_study_against_config(run_dir, run_lbl, cfg_path, mode="retention_study", slot_label=run_lbl)

    spec = man["effectiveSpec"]
    K = int(spec["K"])
    noise_p = float(spec["trainer"]["noiseP"])
    assert K == expected_k and abs(noise_p - expected_noise_p) < 1e-12
    # Exact analytical ceiling under discrete symmetric channel T(p) with 8 equiprobable targets and K symbols:
    # Optimal deterministic bijection/partition yields min(K, 8)/8 * (1 - p) + (1 - min(K, 8)/8) * 0?
    # Careful! Under symmetric flip noise p to K-1 other symbols:
    # Each receiver symbol decodes at most 1 target; each target mapped to symbol m achieves:
    #   (1 - p) if R(m) == t, else p/(K-1) if some other symbol decodes t!
    # Wait: for K=8, bijection achieves exactly (1 - p) = 0.80.
    # For K=4, p=0, 4 targets map cleanly -> 4/8 = 0.50.
    # General exact deterministic optimum for K<=8, p <= (K-1)/K:
    #   Pick K distinct targets, assign bijection on those K targets -> each of those K targets gets (1-p),
    #   and the remaining (8 - K) targets get 0 because R only has K rows (at most K distinct decoded targets)!
    #   Wait: can a leftover target hit via noise? Only if R decodes it, which steals a row from the K targets!
    #   Since sum_t max_m P(m -> t) <= sum_m sum_t T[m, m'] R[m', t] <= K * (1 - p) when (1-p) >= p/(K-1),
    #   Wait: for a single target t assigned to symbol m_t with R[m_t, t] = 1, P(correct|t) = 1 - p.
    #   The sum over all 8 targets is bounded by sum_t max_m sum_{m'} T[m, m'] R[m', t] <= (1-p) * min(K, 8)
    #   (when p <= (K-1)/K), so exact analytical ceiling is (min(K, 8) / 8.0) * (1.0 - noise_p)!
    #   Check: K=8, p=0.20 -> (8/8)*0.80 = 0.80. K=4, p=0.0 -> (4/8)*1.0 = 0.50.
    #   Check: K=8, p=0.875 -> 1/8 = 0.125 = (8/8)*(1-0.875)!
    #   Check: K=4, p=0.75 -> wait: at p=0.75, T[m, m']=0.25 for all m, m', so sum_{m'} 0.25 * R[m', t]
    #   Wait: sum_t sum_{m'} 0.25 * R[m', t] = 0.25 * 4 = 1.0 -> average = 1/8 = 0.125 = (4/8)*(1-0.75)!
    #   YES! For ALL K <= 8 and 0 <= p <= (K-1)/K, the exact global ceiling is (K / 8.0) * (1.0 - p)!
    #   Let's verify: if R assigns all K rows to ONE target t*, then P(t*) = 1, others 0 -> avg = 1/8.
    #   If R assigns K distinct targets, each of those K targets can get (1-p) -> avg = (K/8)*(1-p).
    #   And (K/8)*(1-p) >= 1/8 iff 1 - p >= 1/K iff p <= (K-1)/K! Exact!
    exact_ceiling = max(1.0 / 8.0, (min(K, 8) / 8.0) * (1.0 - noise_p))

    records = sorted(store["records"].values(), key=lambda r: int(r["pairIndex"]))
    cps = spec["checkpoints"]
    cp_idx = {c: i for i, c in enumerate(cps)}
    arms = spec["arms"]

    # Verify noisy greedy accuracy consistency on every checkpoint directly from stored greedySenderMap/greedyReceiverMap
    max_noisy_greedy_err = 0.0
    for rec in records:
        for d in ("AB", "BA"):
            for arm in arms:
                for pt in rec["directions"][d]["arms"][arm]["checkpoints"]:
                    s_map = pt["greedySenderMap"]
                    r_map = pt["greedyReceiverMap"]
                    p_stay = 1.0 - noise_p
                    p_flip = (noise_p / (K - 1)) if K > 1 else 0.0
                    recomp = 0.0
                    for t in range(8):
                        sm = s_map[t]
                        for rm in range(K):
                            if r_map[rm] == t:
                                recomp += p_stay if rm == sm else p_flip
                    recomp /= 8.0
                    max_noisy_greedy_err = max(max_noisy_greedy_err, abs(recomp - pt["greedy"]))
    assert max_noisy_greedy_err < 1e-9, f"Noisy greedy formula mismatch: {max_noisy_greedy_err}"

    def arm_pt_vals(arm: str, ep: int) -> Dict[str, List[float]]:
        ci = cp_idx[ep]
        out: Dict[str, List[float]] = {
            "newSoft": [], "newGreedy": [], "origMean": [], "senderBack": [], "receiverBack": [], "worstSide": []
        }
        for rec in records:
            ab = rec["directions"]["AB"]["arms"][arm]["checkpoints"][ci]
            ba = rec["directions"]["BA"]["arms"][arm]["checkpoints"][ci]
            out["newSoft"].append(0.5 * (ab["analytical"] + ba["analytical"]))
            out["newGreedy"].append(0.5 * (ab["greedy"] + ba["greedy"]))
            if "returnToOriginal" in ab:
                ab_r = ab["returnToOriginal"]
                ba_r = ba["returnToOriginal"]
                out["origMean"].append(0.5 * (ab_r["meanRetention"] + ba_r["meanRetention"]))
                out["senderBack"].append(0.5 * (ab_r["senderBack"] + ba_r["senderBack"]))
                out["receiverBack"].append(0.5 * (ab_r["receiverBack"] + ba_r["receiverBack"]))
                out["worstSide"].append(0.5 * (min(ab_r["senderBack"], ab_r["receiverBack"]) + min(ba_r["senderBack"], ba_r["receiverBack"])))
        return out

    ep_summaries = {}
    for ep in (5000, 15000):
        arm_map = {}
        vals_by_arm = {a: arm_pt_vals(a, ep) for a in arms}
        for a in arms:
            v = vals_by_arm[a]
            arm_map[a] = {
                "newSoft": summarize(v["newSoft"]),
                "newSoftPctOfCeiling": round(100.0 * (sum(v["newSoft"]) / len(v["newSoft"])) / exact_ceiling, 2),
                "newGreedy": summarize(v["newGreedy"]),
                "origMean": summarize(v["origMean"]) if v["origMean"] else None,
                "senderBack": summarize(v["senderBack"]) if v["senderBack"] else None,
                "receiverBack": summarize(v["receiverBack"]) if v["receiverBack"] else None,
                "worstSide": summarize(v["worstSide"]) if v["worstSide"] else None,
            }

        uls_vs_e = {}
        for k in ("newSoft", "newGreedy", "origMean", "senderBack", "receiverBack", "worstSide"):
            diffs = [vals_by_arm["UL_S"][k][i] - vals_by_arm["E"][k][i] for i in range(len(records))]
            uls_vs_e[k] = summarize(diffs)

        e_vs_b = {}
        for k in ("newSoft", "origMean"):
            diffs = [vals_by_arm["E"][k][i] - vals_by_arm["B"][k][i] for i in range(len(records))]
            e_vs_b[k] = summarize(diffs)

        ep_summaries[f"ep{ep}"] = {
            "arms": arm_map,
            "UL_S_minus_E": uls_vs_e,
            "E_minus_B": e_vs_b,
        }

    # Check pretrain mean own accuracy vs ceiling
    pre_own = [0.5 * (r["pretrainCross"]["AA"] + r["pretrainCross"]["BB"]) for r in records]
    gate1 = ep_summaries["ep5000"]["UL_S_minus_E"]["origMean"]
    gate2 = ep_summaries["ep5000"]["UL_S_minus_E"]["newSoft"]
    dual_pass = (gate1["ci95Low"] > 0.05) and (gate2["ci95Low"] > -0.03)

    # Check pair-level failures / lowest quantiles on UL_S @5k
    pair_rows = []
    v_uls5 = arm_pt_vals("UL_S", 5000)
    v_e5 = arm_pt_vals("E", 5000)
    v_uls15 = arm_pt_vals("UL_S", 15000)
    v_e15 = arm_pt_vals("E", 15000)
    for i, rec in enumerate(records):
        pair_rows.append({
            "pairIndex": rec["pairIndex"],
            "seedA": rec["seedA"],
            "seedB": rec["seedB"],
            "pretrainOwn": round(pre_own[i], 6),
            "E_new5k": round(v_e5["newSoft"][i], 6),
            "UL_S_new5k": round(v_uls5["newSoft"][i], 6),
            "diff_new5k": round(v_uls5["newSoft"][i] - v_e5["newSoft"][i], 6),
            "E_orig5k": round(v_e5["origMean"][i], 6),
            "UL_S_orig5k": round(v_uls5["origMean"][i], 6),
            "UL_S_senderBack5k": round(v_uls5["senderBack"][i], 6),
            "UL_S_receiverBack5k": round(v_uls5["receiverBack"][i], 6),
            "diff_orig5k": round(v_uls5["origMean"][i] - v_e5["origMean"][i], 6),
            "E_new15k": round(v_e15["newSoft"][i], 6),
            "UL_S_new15k": round(v_uls15["newSoft"][i], 6),
            "diff_new15k": round(v_uls15["newSoft"][i] - v_e15["newSoft"][i], 6),
        })

    return {
        "sourceRun": str(run_dir.relative_to(ROOT)).replace("\\", "/"),
        "sourceResultsContentSha256": rv.canonical_results_content_sha256(store),
        "K": K,
        "noiseP": noise_p,
        "exactAnalyticalCeiling": round(exact_ceiling, 6),
        "noisyChannelGreedyMaxErr": max_noisy_greedy_err,
        "nPairs": len(records),
        "pretrainOwn": summarize(pre_own),
        "exploratoryDualGateReference": {
            "passedBothFrozenThresholds": dual_pass,
            "origGainCi95Low": gate1["ci95Low"],
            "newDiffCi95Low": gate2["ci95Low"],
            "bilateralCaveat": "SINGLE_SIDE_PROTECTED_ONLY (receiverBack frozen; senderBack rewritten)",
        },
        "summary": ep_summaries,
        "pairDetails": pair_rows,
    }


def run_chaos_invariance_check() -> Dict[str, Any]:
    """
    Independent small-sample check at the exact chaos channel boundary p = (K - 1) / K
    for K in {2, 4, 8} on fresh unseen pairs (35001/36001, n=4 pairs, 2,000 ep each).
    Verifies exact 1/8 = 12.5% analytical & noisy greedy accuracy and 0.0 bits mutual info.
    """
    results_by_k = {}
    for K in (2, 4, 8):
        p_chaos = (K - 1.0) / float(K)
        cfg = slp.merge_config({
            "K": K,
            "noiseP": p_chaos,
            "batchSize": 25,
            "lr": 8.0,
            "entropyStart": 0.15,
            "entropyEnd": 0.0,
            "entropyDecayEpisodes": 8000,
            "marginalEntropyStart": 0.25,
            "marginalEntropyEnd": 0.0,
            "marginalEntropyDecayEpisodes": 8000,
            "baselineWindow": 20,
            "initScale": 0.05,
            "algoVersion": "py-ref-v1",
        })
        max_ana_err = 0.0
        max_greedy_err = 0.0
        max_mi_err = 0.0
        sampled_accs = []
        pair_details = []
        for idx in range(4):
            sa = 35001 + idx * 10
            sb = 36001 + idx * 10
            team_a = slp.create_pair_state(sa, "A", cfg)
            curve = slp.train_pair_to_episodes(team_a, 2000, cfg, [0, 500, 1000, 2000])
            for pt in curve:
                max_ana_err = max(max_ana_err, abs(pt["analyticalAccuracy"] - 0.125))
                max_greedy_err = max(max_greedy_err, abs(pt["greedyAccuracy"] - 0.125))
                max_mi_err = max(max_mi_err, abs(pt["mutualInfoBits"] - 0.0))
            SA = slp.softmax_matrix(team_a["sender"]["logits"])
            RA = slp.softmax_matrix(team_a["receiver"]["logits"])
            eval_rng = slp.PRNG(slp.derive_seed(f"x3-chaos-K{K}-{sa}-{sb}", "mc-eval"))
            mc = slp.sample_accuracy(SA, RA, 2000, eval_rng, p_chaos)
            sampled_accs.append(mc["sampledAccuracy"])
            pair_details.append({
                "pairIndex": idx,
                "seedA": sa,
                "seedB": sb,
                "finalAnalytical": curve[-1]["analyticalAccuracy"],
                "finalNoisyGreedy": curve[-1]["greedyAccuracy"],
                "finalMutualInfoBits": curve[-1]["mutualInfoBits"],
                "mcSampled2000": mc["sampledAccuracy"],
            })
        assert max_ana_err < 1e-12, f"Chaos analytical invariant violated at K={K}: {max_ana_err}"
        assert max_greedy_err < 1e-12, f"Chaos noisy greedy invariant violated at K={K}: {max_greedy_err}"
        assert max_mi_err < 1e-12, f"Chaos MI invariant violated at K={K}: {max_mi_err}"
        results_by_k[f"K{K}"] = {
            "K": K,
            "chaosNoiseP": p_chaos,
            "nPairs": 4,
            "episodesTrained": 2000,
            "maxAbsAnalyticalErrFrom0125": max_ana_err,
            "maxAbsNoisyGreedyErrFrom0125": max_greedy_err,
            "maxAbsMutualInfoErrFrom0": max_mi_err,
            "mcSampled2000Summary": summarize(sampled_accs),
            "pairs": pair_details,
        }
    return {
        "formulaNote": "At p=(K-1)/K, every channel entry T[m,m']=1/K, so channel output is independent of input and exact analytical accuracy == noisy greedy accuracy == 1/8 = 12.5%, MI == 0 bits for any S, R.",
        "seedRange": "35001/36001 (n=4 pairs, step=10)",
        "byK": results_by_k,
    }


def main() -> int:
    x3a = analyze_retention_domain(ROOT / "runs" / "021", ROOT / "configs" / "ext_x3a_noise02.json", expected_k=8, expected_noise_p=0.2)
    x3b = analyze_retention_domain(ROOT / "runs" / "022", ROOT / "configs" / "ext_x3b_k4.json", expected_k=4, expected_noise_p=0.0)
    x3c = run_chaos_invariance_check()

    out = {
        "schemaVersion": "signallab.x3.boundary_generalization.v1",
        "generatedAt": now_iso(),
        "exploratoryNote": "Exploratory out-of-domain boundary studies; never retroactively modify Q43 K=8, p=0 confirmation.",
        "x3a_noise02_K8": x3a,
        "x3b_capacity_K4": x3b,
        "x3c_chaos_invariant": x3c,
    }
    out_path = ROOT / "reports" / "x3_boundary_generalization.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    for label, d in (("X3a (K=8, p=0.20, ceiling=80%)", x3a), ("X3b (K=4, p=0.0, ceiling=50%)", x3b)):
        e5 = d["summary"]["ep5000"]
        e15 = d["summary"]["ep15000"]
        print(f"\n=== {label} | {d['sourceRun']} ===")
        for arm in ("A", "B", "C", "E", "UL_S"):
            a5 = e5["arms"][arm]
            a15 = e15["arms"][arm]
            orig5 = f"{a5['origMean']['mean']*100:5.2f}%" if a5["origMean"] else "  N/A "
            sb5 = f"{a5['senderBack']['mean']*100:5.2f}%" if a5["senderBack"] else "  N/A "
            rb5 = f"{a5['receiverBack']['mean']*100:5.2f}%" if a5["receiverBack"] else "  N/A "
            print(f"  {arm:4s} | @5k new={a5['newSoft']['mean']*100:5.2f}% ({a5['newSoftPctOfCeiling']:5.1f}% ceil) orig={orig5} (S={sb5}, R={rb5}) | @15k new={a15['newSoft']['mean']*100:5.2f}%")
        u = e5["UL_S_minus_E"]
        print(f"  UL_S - E @5k: new={u['newSoft']['mean']*100:+6.2f} +/- {u['newSoft']['halfCi95']*100:5.2f} pp (pos={u['newSoft']['posCount']}/20) | orig={u['origMean']['mean']*100:+6.2f} +/- {u['origMean']['halfCi95']*100:5.2f} pp (pos={u['origMean']['posCount']}/20)")
        u15 = e15["UL_S_minus_E"]
        print(f"  UL_S - E @15k: new={u15['newSoft']['mean']*100:+6.2f} +/- {u15['newSoft']['halfCi95']*100:5.2f} pp (pos={u15['newSoft']['posCount']}/20) | orig={u15['origMean']['mean']*100:+6.2f} +/- {u15['origMean']['halfCi95']*100:5.2f} pp")
    print("\n=== X3c Chaos Invariant p=(K-1)/K ===")
    for kname, kd in x3c["byK"].items():
        print(f"  {kname} (p={kd['chaosNoiseP']}): maxAnaErr={kd['maxAbsAnalyticalErrFrom0125']:.1e}, maxGreedyErr={kd['maxAbsNoisyGreedyErrFrom0125']:.1e}, maxMIErr={kd['maxAbsMutualInfoErrFrom0']:.1e}, mc2k={kd['mcSampled2000Summary']['mean']*100:.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
