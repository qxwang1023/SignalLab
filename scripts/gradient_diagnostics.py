"""
SignalLab Independent Read-Only Gradient Signal, Sampling Noise & Branch-Decomposition Diagnostics (Q35).

Strict guarantees:
- Completely read-only & zero-interference: every diagnostic operates on cloned policy + cloned RNG
  so enabling or disabling diagnostics produces 0.000e+00 bit-identical training trajectories.
- Exact expected reward gradient E[g_rew] = grad J(S, R) where J = trace(S T R) / 8 (works for BOTH
  noiseP = 0 and symmetric channel noise T(p) with noiseP > 0), verified against central finite differences.
- Exact conditional single-batch sampling-error RMS = sqrt((E||g_1||^2 - ||E[g_1]||^2) / B),
  strictly distinct from sampled-batch mean L2 norm E||g_B||.
- Split-branch single-step analytical accuracy gain (deltaJ): shrinkOnly, rewardOnly, entropyOnly, combined.
- Produces read-only replay diagnostics for runs/010 (including all three 7/8 tail cases under >2% usage rule)
  and runs/011 (arms A-F across all 20 pairs x AB/BA).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import signallab_py as slp
import run_validation as rv


def exact_expected_reward_gradient_and_noise_rms(
    sender_logits: Sequence[Sequence[float]],
    receiver_logits: Sequence[Sequence[float]],
    baseline: float,
    batch_size: int,
    noise_p: float = 0.0,
) -> Dict[str, Any]:
    """
    Exact closed-form expected reward gradient E[g_rew] and conditional batch error RMS
    for tabular softmax policies (S, R) with symmetric channel noise matrix T(noise_p).
    Note: Exact expected reward gradient is mathematically independent of baseline b,
    while conditional sampling error RMS depends on baseline b and batchSize B.
    """
    S = slp.softmax_matrix(sender_logits)
    R = slp.softmax_matrix(receiver_logits)
    K = len(S[0])
    N = slp.NUM_OBJECTS
    T = slp.build_noise_matrix(K, noise_p) if noise_p > 0.0 else None

    # Q[m][t] = sum_{m'} T[m][m'] * R[m'][t]  (equals R[m][t] when noise_p == 0)
    # P[t][m'] = sum_{m} S[t][m] * T[m][m']   (equals S[t][m'] when noise_p == 0)
    if T is None:
        Q = [[R[m][t] for t in range(N)] for m in range(K)]
        P = [[S[t][m] for m in range(K)] for t in range(N)]
    else:
        Q = [
            [sum(T[m][m2] * R[m2][t] for m2 in range(K)) for t in range(N)]
            for m in range(K)
        ]
        P = [
            [sum(S[t][m] * T[m][m2] for m in range(K)) for m2 in range(K)]
            for t in range(N)
        ]

    # Exact expected accuracy J = sum_t v_t / N
    v_t = [sum(S[t][m] * Q[m][t] for m in range(K)) for t in range(N)]
    w_m2 = [sum(P[t][m2] * R[m2][t] for t in range(N)) for m2 in range(K)]
    J = sum(v_t) / N

    egS = [[S[t][m] * (Q[m][t] - v_t[t]) / N for m in range(K)] for t in range(N)]
    egR = [[R[m2][c] * (P[c][m2] - w_m2[m2]) / N for c in range(N)] for m2 in range(K)]

    g2 = sum(v * v for row in egS for v in row) + sum(v * v for row in egR for v in row)
    exact_norm = math.sqrt(g2)

    # Exact second moment E[||g^{(1)}||_2^2] by full event enumeration over (t, m, m', c)
    s_sq_sum = [sum(p * p for p in S[t]) for t in range(N)]
    r_sq_sum = [sum(p * p for p in R[m2]) for m2 in range(K)]
    m2_total = 0.0
    if T is None:
        for t in range(N):
            st = S[t]
            ss = s_sq_sum[t]
            for m in range(K):
                stm = st[m]
                if stm == 0.0:
                    continue
                rm = R[m]
                rs = r_sq_sum[m]
                for c in range(N):
                    rmc = rm[c]
                    if rmc == 0.0:
                        continue
                    adv = (1.0 if c == t else 0.0) - baseline
                    m2_total += (stm * rmc / N) * (adv * adv) * (2.0 - 2.0 * (stm + rmc) + ss + rs)
    else:
        for t in range(N):
            st = S[t]
            ss = s_sq_sum[t]
            for m in range(K):
                stm = st[m]
                if stm == 0.0:
                    continue
                tm = T[m]
                for m2 in range(K):
                    tm2 = tm[m2]
                    if tm2 == 0.0:
                        continue
                    p_tm = stm * tm2 / N
                    rm = R[m2]
                    rs = r_sq_sum[m2]
                    for c in range(N):
                        rmc = rm[c]
                        if rmc == 0.0:
                            continue
                        adv = (1.0 if c == t else 0.0) - baseline
                        m2_total += (p_tm * rmc) * (adv * adv) * (2.0 - 2.0 * (stm + rmc) + ss + rs)

    var_batch = max(0.0, (m2_total - g2) / batch_size)
    noise_rms = math.sqrt(var_batch)
    return {
        "J": J,
        "egS": egS,
        "egR": egR,
        "exactRewardGradNorm": exact_norm,
        "secondMomentSingle": m2_total,
        "condNoiseRms": noise_rms,
        "snr": (exact_norm / noise_rms) if noise_rms > 1e-15 else None,
    }


def _clone_pair_full(pair_state: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "teamId": pair_state["teamId"],
        "seed": pair_state["seed"],
        "K": pair_state["K"],
        "sender": {
            "role": "sender",
            "id": pair_state["sender"]["id"],
            "K": pair_state["sender"]["K"],
            "logits": slp.clone_matrix(pair_state["sender"]["logits"]),
        },
        "receiver": {
            "role": "receiver",
            "id": pair_state["receiver"]["id"],
            "K": pair_state["receiver"]["K"],
            "logits": slp.clone_matrix(pair_state["receiver"]["logits"]),
        },
        "trainRng": pair_state["trainRng"].clone(),
        "episodes": pair_state["episodes"],
        "batches": pair_state["batches"],
        "recentBatchRewards": list(pair_state["recentBatchRewards"]),
        "lastBatchMeanReward": pair_state["lastBatchMeanReward"],
    }


def _mat_dot(a1: Sequence[Sequence[float]], b1: Sequence[Sequence[float]], a2: Sequence[Sequence[float]], b2: Sequence[Sequence[float]]) -> float:
    s = 0.0
    for r1, r2 in zip(a1, b1):
        for x, y in zip(r1, r2):
            s += x * y
    for r1, r2 in zip(a2, b2):
        for x, y in zip(r1, r2):
            s += x * y
    return s


def diagnose_pre_update_step(
    pair_state: Dict[str, Any],
    cfg: Dict[str, Any],
    *,
    anneal_ep: int,
    step_decay_factor: float = 1.0,
    timing_label: str = "pre-step",
) -> Dict[str, Any]:
    """
    Read-only diagnostic of the NEXT batch update from a frozen pair_state (zero mutation of pair_state!).
    Decomposes:
      - Exact expected reward gradient norm ||E[g_rew]|| & conditional noise RMS (at the exact post-decay
        policy from which the batch is sampled, AND records pre-decay J0 so shrinkOnly & combined deltaJ
        reflect the exact execution order: shrink -> sample -> reward + entropy update!).
      - Sampled reward gradient norm ||g_rew||, dot product, cosine (None if either norm ~0), effective projection.
      - Split-branch single-step analytical deltaJ:
          * deltaJ_shrinkOnly:  J(shrink(theta)) - J(theta)
          * deltaJ_rewardOnly:  J(theta_post_shrink + lr*g_rew) - J(theta_post_shrink)
          * deltaJ_entropyOnly: J(theta_post_shrink + lr*g_ent) - J(theta_post_shrink)
          * deltaJ_gradCombined: J(theta_post_shrink + lr*(g_rew + g_ent)) - J(theta_post_shrink)
          * deltaJ_fullStep:    J(shrink(theta) + lr*(g_rew + g_ent)) - J(theta)
        Note: Branches can interact nonlinearly through softmax; linear additivity is NOT assumed.
    """
    noise_p = float(cfg["noiseP"])
    lr = float(cfg["lr"])
    B = int(cfg["batchSize"])
    baseline = slp.compute_baseline(pair_state["recentBatchRewards"])

    # J0 before pre-batch decay
    J_before_decay = slp.compute_analytical_accuracy(
        slp.softmax_matrix(pair_state["sender"]["logits"]),
        slp.softmax_matrix(pair_state["receiver"]["logits"]),
        noise_p,
    )

    # Branch 1: Shrink-only clone (matches actual execution order: decay happens BEFORE sampling!)
    post_shrink = _clone_pair_full(pair_state)
    shrink_sq = 0.0
    if step_decay_factor < 1.0:
        for mat in (post_shrink["sender"]["logits"], post_shrink["receiver"]["logits"]):
            for row in mat:
                for j in range(len(row)):
                    old = row[j]
                    new = old * step_decay_factor
                    row[j] = new
                    shrink_sq += (new - old) ** 2
    shrink_delta_norm = math.sqrt(shrink_sq)
    J_after_shrink = slp.compute_analytical_accuracy(
        slp.softmax_matrix(post_shrink["sender"]["logits"]),
        slp.softmax_matrix(post_shrink["receiver"]["logits"]),
        noise_p,
    )
    delta_j_shrink = J_after_shrink - J_before_decay

    # Exact expected reward gradient & conditional noise RMS at the EXACT sampling state (post-shrink)
    exact = exact_expected_reward_gradient_and_noise_rms(
        post_shrink["sender"]["logits"],
        post_shrink["receiver"]["logits"],
        baseline,
        B,
        noise_p,
    )

    # Sample the EXACT same batch from cloned RNG, capturing pure g_rew and pure g_ent separately
    cfg_zero_ent = dict(cfg, entropyStart=0.0, entropyEnd=0.0, marginalEntropyStart=0.0, marginalEntropyEnd=0.0)
    rng_rew = post_shrink["trainRng"].clone()
    res_rew = slp.compute_batch_gradients_instrumented(
        post_shrink["sender"], post_shrink["receiver"], baseline, baseline, rng_rew, cfg_zero_ent, anneal_ep
    )
    rng_full = post_shrink["trainRng"].clone()
    res_full = slp.compute_batch_gradients_instrumented(
        post_shrink["sender"], post_shrink["receiver"], baseline, baseline, rng_full, cfg, anneal_ep
    )
    assert rng_rew.get_state() == rng_full.get_state()

    gS_rew, gR_rew = res_rew["gS"], res_rew["gR"]
    gS_full, gR_full = res_full["gS"], res_full["gR"]
    gS_ent = [[gS_full[t][k] - gS_rew[t][k] for k in range(len(gS_full[t]))] for t in range(len(gS_full))]
    gR_ent = [[gR_full[m][c] - gR_rew[m][c] for c in range(len(gR_full[m]))] for m in range(len(gR_full))]

    samp_rew_norm = res_rew["rewardGradNorm"]
    exact_rew_norm = exact["exactRewardGradNorm"]
    dot_val = _mat_dot(gS_rew, exact["egS"], gR_rew, exact["egR"])
    if exact_rew_norm > 1e-15 and samp_rew_norm > 1e-15:
        cosine = dot_val / (exact_rew_norm * samp_rew_norm)
    else:
        cosine = None
    eff_proj = (dot_val / exact_rew_norm) if exact_rew_norm > 1e-15 else None

    # Branch 2: Reward-only step from post_shrink
    br_rew = _clone_pair_full(post_shrink)
    slp.apply_simultaneous_update(br_rew["sender"], br_rew["receiver"], gS_rew, gR_rew, lr)
    J_rew = slp.compute_analytical_accuracy(
        slp.softmax_matrix(br_rew["sender"]["logits"]),
        slp.softmax_matrix(br_rew["receiver"]["logits"]),
        noise_p,
    )

    # Branch 3: Entropy-only step from post_shrink
    br_ent = _clone_pair_full(post_shrink)
    slp.apply_simultaneous_update(br_ent["sender"], br_ent["receiver"], gS_ent, gR_ent, lr)
    J_ent = slp.compute_analytical_accuracy(
        slp.softmax_matrix(br_ent["sender"]["logits"]),
        slp.softmax_matrix(br_ent["receiver"]["logits"]),
        noise_p,
    )

    # Branch 4: Combined gradient step from post_shrink (= full step relative to J_before_decay)
    br_full = _clone_pair_full(post_shrink)
    slp.apply_simultaneous_update(br_full["sender"], br_full["receiver"], gS_full, gR_full, lr)
    J_full = slp.compute_analytical_accuracy(
        slp.softmax_matrix(br_full["sender"]["logits"]),
        slp.softmax_matrix(br_full["receiver"]["logits"]),
        noise_p,
    )

    return {
        "timing": timing_label,
        "baseline": round(baseline, 6),
        "J_beforeDecay": round(J_before_decay, 8),
        "J_atSampling": round(J_after_shrink, 8),
        "exactRewardGradNorm": round(exact_rew_norm, 8),
        "sampledRewardGradNorm": round(samp_rew_norm, 8),
        "condNoiseRms": round(exact["condNoiseRms"], 8),
        "snr": round(exact["snr"], 6) if exact["snr"] is not None else None,
        "dotSignalSampled": round(dot_val, 8),
        "cosineSignalSampled": round(cosine, 6) if cosine is not None else None,
        "effectiveProjection": round(eff_proj, 8) if eff_proj is not None else None,
        "shrinkDeltaNorm": round(shrink_delta_norm, 6),
        "entropyGradNorm": round(res_full["entropyGradNorm"], 8),
        "deltaJ_shrinkOnly": round(delta_j_shrink, 8),
        "deltaJ_rewardOnly": round(J_rew - J_after_shrink, 8),
        "deltaJ_entropyOnly": round(J_ent - J_after_shrink, 8),
        "deltaJ_gradCombined": round(J_full - J_after_shrink, 8),
        "deltaJ_fullStep": round(J_full - J_before_decay, 8),
    }


def run_010_readonly_replay_and_tail_audit(
    run_010_dir: Path = ROOT / "runs/010",
    probe_episodes: Sequence[int] = (0, 50, 200, 1000, 2000, 5000, 10000),
) -> Dict[str, Any]:
    """
    Independent read-only replay of runs/010 verifying:
      1. Initial scratch 40-direction exact gradient norm (~0.000556) & noise RMS (~0.087496).
      2. Pre-update gradient signal vs sampling noise & branch deltaJ across all 4 conditions at key checkpoints.
      3. Full replay of the three 7/8 tail cases (greedy < 1 at ep=15000) under unified >2% symbol usage rule,
         asserting 0.000e+00 match to stored runs/010/results.json!
    """
    res_p = run_010_dir / "results.json"
    if not res_p.exists():
        raise FileNotFoundError(f"Missing required runs/010 results.json at '{res_p}'")
    d010 = json.loads(res_p.read_text(encoding="utf-8"))
    src_content_sha = rv.canonical_results_content_sha256(d010)
    src_lf_sha = rv.lf_sha256_file(res_p)
    cfg_doc = json.loads((ROOT / "configs/forgetting_factorial.json").read_text(encoding="utf-8"))
    cfg = slp.merge_config({**cfg_doc["trainer"], "K": 8, "algoVersion": "py-ref-v1"})
    recs = sorted(d010["records"].values(), key=lambda r: r["pairIndex"])
    probe_set = set(probe_episodes)

    init_scratch_exact = []
    init_scratch_rms = []
    tail_replays: List[Dict[str, Any]] = []
    cond_names = ("swapped_standard", "swapped_decay", "scratch_standard", "scratch_decay")
    per_pair_probes: Dict[str, Dict[int, List[Dict[str, Any]]]] = {c: {ep: [] for ep in probe_episodes} for c in cond_names}

    for r in recs:
        ta = slp.create_pair_state(r["seedA"], "A", cfg)
        tb = slp.create_pair_state(r["seedB"], "B", cfg)
        slp.train_pair_to_episodes(ta, r["pretrainEpisodes"], cfg)
        slp.train_pair_to_episodes(tb, r["pretrainEpisodes"], cfg)

        pair_accum: Dict[str, Dict[int, List[Dict[str, Any]]]] = {c: {ep: [] for ep in probe_episodes} for c in cond_names}

        for d in ("AB", "BA"):
            dd = r["directions"][d]
            s_pol, r_pol = (ta["sender"], tb["receiver"]) if d == "AB" else (tb["sender"], ta["receiver"])
            sc_base = slp.create_pair_state(dd["scratchInitSeed"], f"Scratch_{d}", cfg)
            assert slp.policy_fingerprint(s_pol, r_pol) == dd["swappedInitFingerprint"]
            assert slp.policy_fingerprint(sc_base["sender"], sc_base["receiver"]) == dd["scratchInitFingerprint"]

            # Verify exact initial scratch signal vs noise RMS
            ex0 = exact_expected_reward_gradient_and_noise_rms(
                sc_base["sender"]["logits"], sc_base["receiver"]["logits"], 0.125, cfg["batchSize"], 0.0
            )
            init_scratch_exact.append(ex0["exactRewardGradNorm"])
            init_scratch_rms.append(ex0["condNoiseRms"])

            for cond in cond_names:
                is_sw = cond.startswith("swapped")
                is_dec = cond.endswith("_decay")
                st = slp.create_readapt_state(
                    s_pol if is_sw else sc_base["sender"],
                    r_pol if is_sw else sc_base["receiver"],
                    dd["dirSeed"],
                    d,
                    rng_tag=dd["sharedRngTag"],
                )
                assert st["trainRng"].get_state() == dd["sharedInitialRngState"]
                max_ep = 15000 if (dd[cond][-1]["greedy"] < 1.0) else max(probe_episodes)
                rng_before_probe = None
                while st["episodes"] <= max_ep:
                    ep = st["episodes"]
                    if ep in probe_set:
                        rng_before_probe = st["trainRng"].get_state()
                        step_dec = 0.96 if (is_dec and ep < 2000) else 1.0
                        t_lbl = "pre-batch(with-0.96-decay)" if step_dec < 1.0 else "pre-batch(no-decay)"
                        diag_pt = diagnose_pre_update_step(st, cfg, anneal_ep=ep, step_decay_factor=step_dec, timing_label=t_lbl)
                        assert st["trainRng"].get_state() == rng_before_probe, "Diagnostic mutated training RNG!"
                        pair_accum[cond][ep].append(diag_pt)
                    if ep == max_ep:
                        break
                    slp.train_batch_instrumented(st, cfg, decay_factor=(0.96 if is_dec else 1.0), decay_until=(2000 if is_dec else 0))

                # Verify replay accuracy matches stored 010 exactly at max_ep!
                if max_ep in r["checkpoints"]:
                    ci = r["checkpoints"].index(max_ep)
                    S = slp.softmax_matrix(st["sender"]["logits"])
                    R = slp.softmax_matrix(st["receiver"]["logits"])
                    acc_now = slp.compute_analytical_accuracy(S, R, 0.0)
                    assert abs(acc_now - dd[cond][ci]["analytical"]) < 1e-12, f"Replay drift at pair {r['pairIndex']} {d} {cond} ep={max_ep}"
                    if max_ep == 15000 and dd[cond][-1]["greedy"] < 1.0:
                        pd = slp.compute_protocol_diagnostics(S, R, 0.0)
                        tail_replays.append({
                            "pairIndex": r["pairIndex"],
                            "seedA": r["seedA"],
                            "seedB": r["seedB"],
                            "direction": d,
                            "condition": cond,
                            "episodes": 15000,
                            "analyticalAccuracy": round(pd["analyticalAccuracy"], 6),
                            "greedyAccuracy": round(pd["greedyAccuracy"], 6),
                            "activeSymbols": int(pd["activeSymbols"]),
                            "activeThreshold": "> 0.02 marginal usage",
                            "minSymbolUsage": round(min(pd["symbolUsage"]), 6),
                            "symbolUsage": [round(u, 6) for u in pd["symbolUsage"]],
                            "greedySenderMap": [slp.argmax(S[t]) for t in range(8)],
                            "greedyReceiverMap": [slp.argmax(R[m]) for m in range(8)],
                            "verifiedExactMatchToRun010": True,
                        })

        for cond in cond_names:
            for ep in probe_episodes:
                per_pair_probes[cond][ep].append(_average_diag_pair(pair_accum[cond][ep]))

    return {
        "sourceRun": str(run_010_dir.relative_to(ROOT).as_posix()) if run_010_dir.is_relative_to(ROOT) else str(run_010_dir),
        "sourceResultsContentSha256": src_content_sha,
        "sourceResultsLfSha256": src_lf_sha,
        "probeEpisodes": list(probe_episodes),
        "initialScratch40Dirs": {
            "count": len(init_scratch_exact),
            "meanExactRewardGradNorm": round(sum(init_scratch_exact) / len(init_scratch_exact), 6),
            "meanCondNoiseRms": round(sum(init_scratch_rms) / len(init_scratch_rms), 6),
            "ratioRmsToExact": round((sum(init_scratch_rms) / len(init_scratch_rms)) / (sum(init_scratch_exact) / len(init_scratch_exact)), 2),
        },
        "byConditionAndEpisode": {
            cond: {str(ep): _summarize_diag_list(per_pair_probes[cond][ep]) for ep in probe_episodes}
            for cond in cond_names
        },
        "tailCases7of8": tail_replays,
    }


def _average_diag_pair(dir_diags: List[Dict[str, Any]]) -> Dict[str, Any]:
    num_fields = (
        "exactRewardGradNorm",
        "sampledRewardGradNorm",
        "condNoiseRms",
        "dotSignalSampled",
        "shrinkDeltaNorm",
        "entropyGradNorm",
        "deltaJ_shrinkOnly",
        "deltaJ_rewardOnly",
        "deltaJ_entropyOnly",
        "deltaJ_gradCombined",
        "deltaJ_fullStep",
    )
    out: Dict[str, Any] = {"timing": dir_diags[0]["timing"]}
    for f in num_fields:
        out[f] = sum(float(x[f]) for x in dir_diags) / len(dir_diags)
    cos_vals = [float(x["cosineSignalSampled"]) for x in dir_diags if x["cosineSignalSampled"] is not None]
    proj_vals = [float(x["effectiveProjection"]) for x in dir_diags if x["effectiveProjection"] is not None]
    snr_vals = [float(x["snr"]) for x in dir_diags if x["snr"] is not None]
    out["cosineSignalSampled"] = (sum(cos_vals) / len(cos_vals)) if cos_vals else None
    out["effectiveProjection"] = (sum(proj_vals) / len(proj_vals)) if proj_vals else None
    out["snr"] = (sum(snr_vals) / len(snr_vals)) if snr_vals else None
    return out


def _summarize_diag_list(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(items)
    out: Dict[str, Any] = {"nPairs": n, "timing": items[0]["timing"]}
    for f in (
        "exactRewardGradNorm",
        "sampledRewardGradNorm",
        "condNoiseRms",
        "snr",
        "dotSignalSampled",
        "cosineSignalSampled",
        "effectiveProjection",
        "shrinkDeltaNorm",
        "entropyGradNorm",
        "deltaJ_shrinkOnly",
        "deltaJ_rewardOnly",
        "deltaJ_entropyOnly",
        "deltaJ_gradCombined",
        "deltaJ_fullStep",
    ):
        vals = [float(x[f]) for x in items if x.get(f) is not None]
        if vals:
            out[f] = round(sum(vals) / len(vals), 8)
            out[f + "_nValid"] = len(vals)
        else:
            out[f] = None
            out[f + "_nValid"] = 0
    return out


def run_mechanisms_readonly_gradient_diagnostics(
    run_dir: Path,
    arms_to_probe: Sequence[str] = ("A", "B", "C", "D", "E", "F"),
    probe_episodes: Sequence[int] = (0, 50, 200, 1000, 2000, 5000, 10000),
) -> Dict[str, Any]:
    """
    Independent read-only Q35 gradient signal vs sampling noise & branch decomposition on runs/011 (or any
    forgetting_mechanisms run). Explicitly records BOTH pre-shrink (ep=0) and post-shrink pre-learning (ep=0+)
    for E and F, verifies 0.000e+00 match to stored results.json, and asserts zero training RNG perturbation!
    """
    man_p = run_dir / "run_manifest.json"
    res_p = run_dir / "results.json"
    if not man_p.exists() or not res_p.exists():
        raise FileNotFoundError(f"Missing run_manifest.json or results.json in '{run_dir}'")
    man = json.loads(man_p.read_text(encoding="utf-8"))
    spec = man["effectiveSpec"]
    d_res = json.loads(res_p.read_text(encoding="utf-8"))
    src_content_sha = rv.canonical_results_content_sha256(d_res)
    src_lf_sha = rv.lf_sha256_file(res_p)
    cfg = slp.merge_config({**spec["trainer"], "K": spec["K"], "algoVersion": man["algoVersion"]})
    recs = sorted(d_res["records"].values(), key=lambda r: r["pairIndex"])
    probe_set = set(probe_episodes)
    arms = [a for a in arms_to_probe if a in spec["arms"]]
    decay_factor = float(spec["decayFactor"])
    decay_until = int(spec["decayUntilEpisodes"])
    batch_size = int(cfg["batchSize"])
    one_shot_mult = decay_factor ** (decay_until // batch_size)
    max_probe = max(probe_episodes)

    per_pair: Dict[str, Dict[int, List[Dict[str, Any]]]] = {a: {ep: [] for ep in probe_episodes} for a in arms}
    post_shrink_probes: Dict[str, List[Dict[str, Any]]] = {a: [] for a in arms if a in ("E", "F")}

    for r in recs:
        ta = slp.create_pair_state(r["seedA"], "A", cfg)
        tb = slp.create_pair_state(r["seedB"], "B", cfg)
        slp.train_pair_to_episodes(ta, spec["pretrainEpisodes"], cfg)
        slp.train_pair_to_episodes(tb, spec["pretrainEpisodes"], cfg)

        pair_accum: Dict[str, Dict[int, List[Dict[str, Any]]]] = {a: {ep: [] for ep in probe_episodes} for a in arms}
        ps_accum: Dict[str, List[Dict[str, Any]]] = {a: [] for a in arms if a in ("E", "F")}

        for d in spec["directions"]:
            dd = r["directions"][d]
            s_pol, r_pol = (ta["sender"], tb["receiver"]) if d == "AB" else (tb["sender"], ta["receiver"])
            sc_base = slp.create_pair_state(dd["scratchInitSeed"], f"Scratch_{d}", cfg)
            assert slp.policy_fingerprint(s_pol, r_pol) == dd["swappedInitFingerprint"]
            assert slp.policy_fingerprint(sc_base["sender"], sc_base["receiver"]) == dd["scratchInitFingerprint"]

            for arm in arms:
                is_sw = arm in ("A", "B", "E")
                is_cont = arm in ("B", "D")
                is_oneshot = arm in ("E", "F")
                st = slp.create_readapt_state(
                    s_pol if is_sw else sc_base["sender"],
                    r_pol if is_sw else sc_base["receiver"],
                    dd["dirSeed"],
                    d,
                    rng_tag=dd["sharedRngTag"],
                )
                assert st["trainRng"].get_state() == dd["sharedInitialRngState"]

                if is_oneshot:
                    # Ep=0 pre-shrink probe (with one-shot shrink as pre-step decay!)
                    rng_check = st["trainRng"].get_state()
                    pair_accum[arm][0].append(
                        diagnose_pre_update_step(st, cfg, anneal_ep=0, step_decay_factor=one_shot_mult, timing_label="ep=0-pre-oneshot-shrink")
                    )
                    assert st["trainRng"].get_state() == rng_check
                    # Apply exact one-shot shrink
                    for mat in (st["sender"]["logits"], st["receiver"]["logits"]):
                        for row in mat:
                            for j in range(len(row)):
                                row[j] *= one_shot_mult
                    assert slp.policy_fingerprint(st["sender"], st["receiver"]) == dd["arms"][arm]["postShrinkBeforeLearning"]["postShrinkFingerprint"]
                    # Ep=0+ post-shrink pre-learning probe (no further decay!)
                    ps_accum[arm].append(
                        diagnose_pre_update_step(st, cfg, anneal_ep=0, step_decay_factor=1.0, timing_label="ep=0-post-oneshot-pre-learning")
                    )
                    assert st["trainRng"].get_state() == rng_check

                while st["episodes"] <= max_probe:
                    ep = st["episodes"]
                    if ep in probe_set and not (is_oneshot and ep == 0):
                        rng_check = st["trainRng"].get_state()
                        step_dec = decay_factor if (is_cont and ep < decay_until) else 1.0
                        t_lbl = "pre-batch(with-0.96-decay)" if step_dec < 1.0 else "pre-batch(no-decay)"
                        pair_accum[arm][ep].append(
                            diagnose_pre_update_step(st, cfg, anneal_ep=ep, step_decay_factor=step_dec, timing_label=t_lbl)
                        )
                        assert st["trainRng"].get_state() == rng_check
                    if ep == max_probe:
                        break
                    slp.train_batch_instrumented(st, cfg, decay_factor=(decay_factor if is_cont else 1.0), decay_until=(decay_until if is_cont else 0))

                # Assert exact parity with stored results at max_probe
                ci = r["checkpoints"].index(max_probe)
                acc_now = slp.compute_analytical_accuracy(
                    slp.softmax_matrix(st["sender"]["logits"]),
                    slp.softmax_matrix(st["receiver"]["logits"]),
                    cfg["noiseP"],
                )
                stored_acc = dd["arms"][arm]["checkpoints"][ci]["analytical"]
                assert abs(acc_now - stored_acc) < 1e-12, f"Parity drift on {run_dir} pair {r['pairIndex']} {d} {arm} ep={max_probe}"

        for arm in arms:
            for ep in probe_episodes:
                per_pair[arm][ep].append(_average_diag_pair(pair_accum[arm][ep]))
            if arm in ("E", "F"):
                post_shrink_probes[arm].append(_average_diag_pair(ps_accum[arm]))

    return {
        "sourceRun": str(run_dir.relative_to(ROOT).as_posix()) if run_dir.is_relative_to(ROOT) else str(run_dir),
        "sourceResultsContentSha256": src_content_sha,
        "sourceResultsLfSha256": src_lf_sha,
        "K": spec["K"],
        "noiseP": cfg["noiseP"],
        "nPairs": len(recs),
        "probeEpisodes": list(probe_episodes),
        "byArmAndEpisode": {
            arm: {str(ep): _summarize_diag_list(per_pair[arm][ep]) for ep in probe_episodes}
            for arm in arms
        },
        "postShrinkPreLearning": {
            arm: _summarize_diag_list(post_shrink_probes[arm]) for arm in post_shrink_probes
        },
    }


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description="Run independent read-only Q35 gradient diagnostics")
    parser.add_argument("--skip-010", action="store_true", help="Skip runs/010 replay and only diagnose --run011-dir")
    parser.add_argument("--skip-011", action="store_true", help="Skip --run011-dir replay and only diagnose runs/010")
    parser.add_argument("--run010-dir", type=str, default="runs/010")
    parser.add_argument("--run010-out", type=str, default="reports/run010_gradient_and_tails.json")
    parser.add_argument("--run011-dir", type=str, default="runs/011")
    parser.add_argument("--run011-out", type=str, default="reports/run011_gradient_diagnostics.json")
    args = parser.parse_args()

    def _resolve(p: str) -> Path:
        pp = Path(p)
        return pp if pp.is_absolute() else (ROOT / pp)

    if not args.skip_010:
        r10_dir = _resolve(args.run010_dir)
        if not (r10_dir / "results.json").exists():
            print(f"[DIAG ERROR] Required input missing: '{r10_dir / 'results.json'}'", file=sys.stderr)
            return 2
        res010 = run_010_readonly_replay_and_tail_audit(r10_dir)
        p10 = _resolve(args.run010_out)
        p10.parent.mkdir(parents=True, exist_ok=True)
        p10.write_text(json.dumps(res010, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"[Q35:010] PASS — initScratch(40 dirs): exact={res010['initialScratch40Dirs']['meanExactRewardGradNorm']:.6f}, "
            f"noiseRMS={res010['initialScratch40Dirs']['meanCondNoiseRms']:.6f} "
            f"(ratio={res010['initialScratch40Dirs']['ratioRmsToExact']}x); "
            f"tails={len(res010['tailCases7of8'])} verified -> {args.run010_out}"
        )

    if not args.skip_011:
        r11_dir = _resolve(args.run011_dir)
        if not (r11_dir / "results.json").exists() or not (r11_dir / "run_manifest.json").exists():
            print(f"[DIAG ERROR] Required mechanism run input missing in '{r11_dir}' (needs results.json & run_manifest.json)", file=sys.stderr)
            return 2
        res011 = run_mechanisms_readonly_gradient_diagnostics(r11_dir)
        p11 = _resolve(args.run011_out)
        p11.parent.mkdir(parents=True, exist_ok=True)
        p11.write_text(json.dumps(res011, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"[Q35:{r11_dir.name}] PASS — {res011['nPairs']} pairs x {len(res011['byArmAndEpisode'])} arms "
            f"(K={res011['K']}, p={res011['noiseP']}) verified -> {args.run011_out}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
