"""
SignalLab Q40 Independent Read-Only Replay & Mechanism Decomposition on runs/011 and runs/013.

Strictly read-only & zero-interference (replays from raw seeds, asserts <1e-12 parity with archived
runs/011/results.json and runs/013/results.json at every checkpoint, never mutates any archived run).

Computes and reports separately for runs/011 (discovery, n=20 pairs) and runs/013 (replication, n=20 pairs):
  1. Soft vs greedy accuracy, argmax mapping preservation (incl. 640/640 invariance check on E post-shrink),
     top1-top2 probability margin, entropy, and active symbols across pre-shrink(0-), post-shrink(0+),
     after-batch-1(25), 50, 200, 1000, 2000, 5000, 10000, 15000.
     Tie-breaking rule: deterministic smallest-index argmax (strict '>' scan), matching signallab_py & JS core.
  2. Reversibility / fixed-inverse temperature calibration control on Arm E using ONLY the pre-specified
     inverse multiplier 1 / (0.96 ** 80) applied read-only to the updated agent's logits (stable softmax,
     frozen original partner untouched, zero per-point temperature tuning).
  3. Complete 40-batch (1,000 -> 2,000) decomposition of Arm B: exact sequential sum of shrink-only +
     joint learning updates (verifying <1e-12 endpoint reconstruction error), same-batch reward-only /
     entropy-only / explicit nonlinear interaction residual, and soft-drop vs greedy-rise contributions.
  4. Exact per-state noise variance share: condNoiseRms^2 / (condNoiseRms^2 + ||E[g_rew]||^2) computed
     per state FIRST (None if denominator == 0) before averaging within pairs, never dividing pre-averaged norms.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import gradient_diagnostics as gd
import run_validation as rv
import signallab_py as slp

T95_19 = 2.093024054408263


def summarize_20(vals: Sequence[float]) -> Dict[str, Any]:
    arr = [float(x) for x in vals]
    n = len(arr)
    mean = sum(arr) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in arr) / (n - 1)) if n > 1 else 0.0
    half = T95_19 * sd / math.sqrt(n) if n == 20 else 0.0
    s_arr = sorted(arr)
    med = 0.5 * (s_arr[n // 2 - 1] + s_arr[n // 2]) if n % 2 == 0 else s_arr[n // 2]
    return {
        "n": n,
        "mean": round(mean, 8),
        "sd": round(sd, 8),
        "halfCi95": round(half, 8),
        "ci95Low": round(mean - half, 8),
        "ci95High": round(mean + half, 8),
        "median": round(med, 8),
        "min": round(s_arr[0], 8),
        "max": round(s_arr[-1], 8),
    }


def deterministic_argmax_rows(probs: Sequence[Sequence[float]]) -> List[int]:
    return [slp.argmax(row) for row in probs]


def mean_top1_top2_margin(probs: Sequence[Sequence[float]]) -> float:
    margins = []
    for row in probs:
        s = sorted(row, reverse=True)
        margins.append(s[0] - s[1] if len(s) >= 2 else s[0])
    return sum(margins) / len(margins)


def scaled_softmax_matrix(logits: Sequence[Sequence[float]], scale: float) -> List[List[float]]:
    return [slp.softmax_row([v * scale for v in row]) for row in logits]


def eval_snapshot_metrics(
    pair_state: Dict[str, Any],
    *,
    noise_p: float,
    orig_sender_init: Optional[Dict[str, Any]] = None,
    orig_recv_init: Optional[Dict[str, Any]] = None,
    orig_sender_partner_recv: Optional[Dict[str, Any]] = None,
    orig_recv_partner_sender: Optional[Dict[str, Any]] = None,
    inv_scale: Optional[float] = None,
) -> Dict[str, Any]:
    S = slp.softmax_matrix(pair_state["sender"]["logits"])
    R = slp.softmax_matrix(pair_state["receiver"]["logits"])
    diag = slp.compute_protocol_diagnostics(S, R, noise_p)
    ent = slp.compute_policy_entropy_stats(S, R)
    out: Dict[str, Any] = {
        "newSoft": diag["analyticalAccuracy"],
        "newGreedy": diag["greedyAccuracy"],
        "senderEntropyNats": ent["senderEntropyNats"],
        "receiverEntropyNats": ent["receiverEntropyNats"],
        "activeSymbols": float(diag["activeSymbols"]),
        "senderMargin": mean_top1_top2_margin(S),
        "receiverMargin": mean_top1_top2_margin(R),
        "logitL2Norm": slp.matrix_l2_norm(pair_state["sender"]["logits"], pair_state["receiver"]["logits"]),
    }

    if (
        orig_sender_init is not None
        and orig_recv_init is not None
        and orig_sender_partner_recv is not None
        and orig_recv_partner_sender is not None
    ):
        S_o0 = slp.softmax_matrix(orig_sender_init["logits"])
        R_o0 = slp.softmax_matrix(orig_recv_init["logits"])
        R_partner = slp.softmax_matrix(orig_sender_partner_recv["logits"])
        S_partner = slp.softmax_matrix(orig_recv_partner_sender["logits"])

        sb_soft = slp.compute_analytical_accuracy(S, R_partner, noise_p)
        rb_soft = slp.compute_analytical_accuracy(S_partner, R, noise_p)
        sb_greedy = slp.compute_greedy_accuracy(S, R_partner, noise_p)
        rb_greedy = slp.compute_greedy_accuracy(S_partner, R, noise_p)

        s_map_cur = deterministic_argmax_rows(S)
        s_map_0 = deterministic_argmax_rows(S_o0)
        r_map_cur = deterministic_argmax_rows(R)
        r_map_0 = deterministic_argmax_rows(R_o0)
        s_same = sum(1 for a, b in zip(s_map_cur, s_map_0) if a == b)
        r_same = sum(1 for a, b in zip(r_map_cur, r_map_0) if a == b)

        out.update({
            "origSenderSoft": sb_soft,
            "origReceiverSoft": rb_soft,
            "origMeanSoft": 0.5 * (sb_soft + rb_soft),
            "origSenderGreedy": sb_greedy,
            "origReceiverGreedy": rb_greedy,
            "origMeanGreedy": 0.5 * (sb_greedy + rb_greedy),
            "senderArgmaxSameCount": s_same,  # out of 8
            "receiverArgmaxSameCount": r_same,  # out of 8
            "totalArgmaxSameCount": s_same + r_same,  # out of 16
            "senderArgmaxPreservedRate": s_same / 8.0,
            "receiverArgmaxPreservedRate": r_same / 8.0,
            "totalArgmaxPreservedRate": (s_same + r_same) / 16.0,
        })

        if inv_scale is not None:
            # Fixed inverse temperature calibration on ONLY the updated evaluated agent (frozen partner untouched!)
            S_cal = scaled_softmax_matrix(pair_state["sender"]["logits"], inv_scale)
            R_cal = scaled_softmax_matrix(pair_state["receiver"]["logits"], inv_scale)
            sb_cal = slp.compute_analytical_accuracy(S_cal, R_partner, noise_p)
            rb_cal = slp.compute_analytical_accuracy(S_partner, R_cal, noise_p)
            new_cal = slp.compute_analytical_accuracy(S_cal, R_cal, noise_p)
            out.update({
                "calOrigSenderSoft": sb_cal,
                "calOrigReceiverSoft": rb_cal,
                "calOrigMeanSoft": 0.5 * (sb_cal + rb_cal),
                "calNewSoft": new_cal,
            })

    return out


def analyze_b_single_batch_decomposition(
    pair_state: Dict[str, Any],
    cfg: Dict[str, Any],
    *,
    decay_factor: float,
    anneal_ep: int,
) -> Dict[str, float]:
    """
    Exact read-only decomposition of ONE Arm-B batch (pre-batch decay -> sample -> simultaneous reward+entropy update).
    Returns exact soft (J) and greedy (G) pre/post values, shrink vs joint-learning deltas,
    and same-batch counterfactual reward-only, entropy-only, and explicit interaction residual.
    """
    noise_p = float(cfg["noiseP"])
    lr = float(cfg["lr"])
    baseline = slp.compute_baseline(pair_state["recentBatchRewards"])

    S0 = slp.softmax_matrix(pair_state["sender"]["logits"])
    R0 = slp.softmax_matrix(pair_state["receiver"]["logits"])
    J_pre = slp.compute_analytical_accuracy(S0, R0, noise_p)
    G_pre = slp.compute_greedy_accuracy(S0, R0, noise_p)

    # 1. Pre-batch decay clone
    post_dec = gd._clone_pair_full(pair_state)
    for mat in (post_dec["sender"]["logits"], post_dec["receiver"]["logits"]):
        for row in mat:
            for j in range(len(row)):
                row[j] *= decay_factor
    Sd = slp.softmax_matrix(post_dec["sender"]["logits"])
    Rd = slp.softmax_matrix(post_dec["receiver"]["logits"])
    J_post_dec = slp.compute_analytical_accuracy(Sd, Rd, noise_p)
    G_post_dec = slp.compute_greedy_accuracy(Sd, Rd, noise_p)

    # 2. Sample exact same batch from cloned RNG, splitting pure reward vs pure entropy gradients
    cfg_zero_ent = dict(cfg, entropyStart=0.0, entropyEnd=0.0, marginalEntropyStart=0.0, marginalEntropyEnd=0.0)
    rng_r = post_dec["trainRng"].clone()
    res_r = slp.compute_batch_gradients_instrumented(
        post_dec["sender"], post_dec["receiver"], baseline, baseline, rng_r, cfg_zero_ent, anneal_ep
    )
    rng_f = post_dec["trainRng"].clone()
    res_f = slp.compute_batch_gradients_instrumented(
        post_dec["sender"], post_dec["receiver"], baseline, baseline, rng_f, cfg, anneal_ep
    )
    assert rng_r.get_state() == rng_f.get_state()

    gS_rew, gR_rew = res_r["gS"], res_r["gR"]
    gS_full, gR_full = res_f["gS"], res_f["gR"]
    gS_ent = [[gS_full[t][k] - gS_rew[t][k] for k in range(len(gS_full[t]))] for t in range(len(gS_full))]
    gR_ent = [[gR_full[m][c] - gR_rew[m][c] for c in range(len(gR_full[m]))] for m in range(len(gR_full))]

    def apply_eval(gS, gR) -> Tuple[float, float]:
        cl = gd._clone_pair_full(post_dec)
        slp.apply_simultaneous_update(cl["sender"], cl["receiver"], gS, gR, lr)
        Sc = slp.softmax_matrix(cl["sender"]["logits"])
        Rc = slp.softmax_matrix(cl["receiver"]["logits"])
        return slp.compute_analytical_accuracy(Sc, Rc, noise_p), slp.compute_greedy_accuracy(Sc, Rc, noise_p)

    J_rew, G_rew = apply_eval(gS_rew, gR_rew)
    J_ent, G_ent = apply_eval(gS_ent, gR_ent)
    J_full, G_full = apply_eval(gS_full, gR_full)

    dJ_shrink = J_post_dec - J_pre
    dJ_learn = J_full - J_post_dec
    dJ_rew = J_rew - J_post_dec
    dJ_ent = J_ent - J_post_dec
    dJ_inter = dJ_learn - (dJ_rew + dJ_ent)

    dG_shrink = G_post_dec - G_pre
    dG_learn = G_full - G_post_dec
    dG_rew = G_rew - G_post_dec
    dG_ent = G_ent - G_post_dec
    dG_inter = dG_learn - (dG_rew + dG_ent)

    return {
        "J_pre": J_pre,
        "J_postDec": J_post_dec,
        "J_postStep": J_full,
        "G_pre": G_pre,
        "G_postDec": G_post_dec,
        "G_postStep": G_full,
        "dJ_shrink": dJ_shrink,
        "dJ_learn": dJ_learn,
        "dJ_rewardOnly": dJ_rew,
        "dJ_entropyOnly": dJ_ent,
        "dJ_interactionResidual": dJ_inter,
        "dJ_total": J_full - J_pre,
        "dG_shrink": dG_shrink,
        "dG_learn": dG_learn,
        "dG_rewardOnly": dG_rew,
        "dG_entropyOnly": dG_ent,
        "dG_interactionResidual": dG_inter,
        "dG_total": G_full - G_pre,
    }


def analyze_study(run_rel: str) -> Dict[str, Any]:
    run_dir = ROOT / run_rel
    man = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    raw = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    spec = man["effectiveSpec"]
    cfg = slp.merge_config({**spec["trainer"], "K": spec["K"], "algoVersion": man["algoVersion"]})
    recs = sorted(raw["records"].values(), key=lambda r: r["pairIndex"])
    arms_avail = [a for a in ("A", "B", "C", "D", "E", "F") if a in spec["arms"]]
    decay_factor = float(spec["decayFactor"])
    decay_until = int(spec["decayUntilEpisodes"])
    bsz = int(cfg["batchSize"])
    one_shot_mult = decay_factor ** (decay_until // bsz)
    inv_one_shot_mult = 1.0 / one_shot_mult

    cp_keys = ["0", "25", "50", "200", "1000", "2000", "5000", "10000", "15000"]
    cp_int_set = {int(k) for k in cp_keys}
    noise_probe_eps = [0, 50, 200, 1000, 2000, 5000, 10000]
    noise_probe_set = set(noise_probe_eps)

    # Accumulators: per_pair[arm][stage_key] -> list of 20 pair-averaged dicts
    stages_by_arm: Dict[str, List[str]] = {
        a: (["0-", "0+"] + cp_keys[1:] if a in ("E", "F") else cp_keys)
        for a in arms_avail
    }
    per_pair_metrics: Dict[str, Dict[str, List[Dict[str, float]]]] = {
        a: {sk: [] for sk in stages_by_arm[a]} for a in arms_avail
    }
    # Exact integer argmax counts summed across all 40 directions (out of 640!)
    argmax_counts_40dir: Dict[str, Dict[str, Dict[str, int]]] = {
        a: {sk: {"senderSame": 0, "receiverSame": 0, "totalSame": 0, "totalRows": 0} for sk in stages_by_arm[a]}
        for a in arms_avail if a in ("A", "B", "E")
    }
    # 40-batch B decomposition accumulators
    b_40_pair_sums: List[Dict[str, float]] = []
    b_40_batch_profiles: List[List[Dict[str, float]]] = [[] for _ in range(40)]  # per batch index 0..39, 20 pair values
    b_max_soft_recon_err = 0.0
    b_max_greedy_recon_err = 0.0

    # Per-state noise variance share accumulators: pair-averaged
    noise_share_per_pair: Dict[str, Dict[str, List[Optional[float]]]] = {
        a: {str(ep): [] for ep in noise_probe_eps} for a in arms_avail
    }
    noise_share_postshrink_e: List[Optional[float]] = []

    max_parity_err = 0.0

    for r in recs:
        ta = slp.create_pair_state(r["seedA"], "A", cfg)
        tb = slp.create_pair_state(r["seedB"], "B", cfg)
        slp.train_pair_to_episodes(ta, spec["pretrainEpisodes"], cfg)
        slp.train_pair_to_episodes(tb, spec["pretrainEpisodes"], cfg)

        pair_stage_dirs: Dict[str, Dict[str, List[Dict[str, float]]]] = {
            a: {sk: [] for sk in stages_by_arm[a]} for a in arms_avail
        }
        pair_ns_dirs: Dict[str, Dict[str, List[Optional[float]]]] = {
            a: {str(ep): [] for ep in noise_probe_eps} for a in arms_avail
        }
        pair_ns_ps_e: List[Optional[float]] = []
        pair_b40_dir_sums: List[Dict[str, float]] = []
        pair_b40_dir_batches: List[List[Dict[str, float]]] = [[] for _ in range(40)]

        for d in ("AB", "BA"):
            dd = r["directions"][d]
            if d == "AB":
                s_pol, r_pol = ta["sender"], tb["receiver"]
                r_partner, s_partner = ta["receiver"], tb["sender"]
            else:
                s_pol, r_pol = tb["sender"], ta["receiver"]
                r_partner, s_partner = tb["receiver"], ta["sender"]
            assert slp.policy_fingerprint(s_pol, r_pol) == dd["swappedInitFingerprint"]

            sc_base = None
            if any(a in ("C", "D", "F") for a in arms_avail):
                sc_base = slp.create_pair_state(dd["scratchInitSeed"], f"Scratch_{d}", cfg)
                assert slp.policy_fingerprint(sc_base["sender"], sc_base["receiver"]) == dd["scratchInitFingerprint"]

            for arm in arms_avail:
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

                eval_kw = dict(
                    noise_p=cfg["noiseP"],
                    orig_sender_init=(s_pol if is_sw else None),
                    orig_recv_init=(r_pol if is_sw else None),
                    orig_sender_partner_recv=(r_partner if is_sw else None),
                    orig_recv_partner_sender=(s_partner if is_sw else None),
                    inv_scale=(inv_one_shot_mult if arm == "E" else None),
                )

                def rec_stage(sk: str) -> None:
                    m = eval_snapshot_metrics(st, **eval_kw)
                    pair_stage_dirs[arm][sk].append(m)
                    if is_sw:
                        ac = argmax_counts_40dir[arm][sk]
                        ac["senderSame"] += int(m["senderArgmaxSameCount"])
                        ac["receiverSame"] += int(m["receiverArgmaxSameCount"])
                        ac["totalSame"] += int(m["totalArgmaxSameCount"])
                        ac["totalRows"] += 16

                def compute_noise_share(pair_st: Dict[str, Any], step_dec: float) -> Optional[float]:
                    cl = gd._clone_pair_full(pair_st)
                    if step_dec < 1.0:
                        for mat in (cl["sender"]["logits"], cl["receiver"]["logits"]):
                            for row in mat:
                                for j in range(len(row)):
                                    row[j] *= step_dec
                    bl = slp.compute_baseline(cl["recentBatchRewards"])
                    ex = gd.exact_expected_reward_gradient_and_noise_rms(
                        cl["sender"]["logits"], cl["receiver"]["logits"], bl, bsz, cfg["noiseP"]
                    )
                    num = ex["condNoiseRms"] ** 2
                    den = num + (ex["exactRewardGradNorm"] ** 2)
                    return (num / den) if den > 0.0 else None

                if is_oneshot:
                    rec_stage("0-")
                    err_0m = abs(
                        slp.compute_analytical_accuracy(
                            slp.softmax_matrix(st["sender"]["logits"]),
                            slp.softmax_matrix(st["receiver"]["logits"]),
                            cfg["noiseP"],
                        )
                        - dd["arms"][arm]["checkpoints"][0]["analytical"]
                    )
                    max_parity_err = max(max_parity_err, err_0m)
                    assert err_0m < 1e-12, f"0- parity error {err_0m} at {run_rel} p{r['pairIndex']} {d} {arm}"
                    # Pre-shrink ep=0 noise share is measured at the post-shrink sampling point (consistent with execution order!)
                    pair_ns_dirs[arm]["0"].append(compute_noise_share(st, one_shot_mult))
                    for mat in (st["sender"]["logits"], st["receiver"]["logits"]):
                        for row in mat:
                            for j in range(len(row)):
                                row[j] *= one_shot_mult
                    assert slp.policy_fingerprint(st["sender"], st["receiver"]) == dd["arms"][arm]["postShrinkBeforeLearning"]["postShrinkFingerprint"]
                    err_0p = abs(
                        slp.compute_analytical_accuracy(
                            slp.softmax_matrix(st["sender"]["logits"]),
                            slp.softmax_matrix(st["receiver"]["logits"]),
                            cfg["noiseP"],
                        )
                        - dd["arms"][arm]["postShrinkBeforeLearning"]["analytical"]
                    )
                    max_parity_err = max(max_parity_err, err_0p)
                    assert err_0p < 1e-12, f"0+ parity error {err_0p} at {run_rel} p{r['pairIndex']} {d} {arm}"
                    rec_stage("0+")
                    if arm == "E":
                        pair_ns_ps_e.append(compute_noise_share(st, 1.0))
                else:
                    rec_stage("0")

                b40_accum: Optional[Dict[str, float]] = None
                b_J1000 = b_G1000 = None
                b_idx = 0

                while st["episodes"] <= 15000:
                    ep = st["episodes"]
                    if ep in cp_int_set and ep > 0:
                        rec_stage(str(ep))
                    if ep in r["checkpoints"] and not (is_oneshot and ep == 0):
                        ci = r["checkpoints"].index(ep)
                        S_now = slp.softmax_matrix(st["sender"]["logits"])
                        R_now = slp.softmax_matrix(st["receiver"]["logits"])
                        acc_now = slp.compute_analytical_accuracy(S_now, R_now, cfg["noiseP"])
                        err = abs(acc_now - dd["arms"][arm]["checkpoints"][ci]["analytical"])
                        if err > max_parity_err:
                            max_parity_err = err
                        assert err < 1e-12, f"Parity error {err} at {run_rel} p{r['pairIndex']} {d} {arm} ep={ep}"
                        assert st["trainRng"].get_state() == dd["arms"][arm]["checkpoints"][ci]["rngState"]

                    if ep in noise_probe_set and not (is_oneshot and ep == 0):
                        step_dec = decay_factor if (is_cont and ep < decay_until) else 1.0
                        pair_ns_dirs[arm][str(ep)].append(compute_noise_share(st, step_dec))

                    if arm == "B" and ep == 1000:
                        S1 = slp.softmax_matrix(st["sender"]["logits"])
                        R1 = slp.softmax_matrix(st["receiver"]["logits"])
                        b_J1000 = slp.compute_analytical_accuracy(S1, R1, cfg["noiseP"])
                        b_G1000 = slp.compute_greedy_accuracy(S1, R1, cfg["noiseP"])
                        b40_accum = {
                            k: 0.0 for k in (
                                "dJ_shrink", "dJ_learn", "dJ_rewardOnly", "dJ_entropyOnly", "dJ_interactionResidual", "dJ_total",
                                "dG_shrink", "dG_learn", "dG_rewardOnly", "dG_entropyOnly", "dG_interactionResidual", "dG_total",
                            )
                        }
                        b_idx = 0

                    if ep == 15000:
                        break

                    if arm == "B" and 1000 <= ep < 2000:
                        rng_before = st["trainRng"].get_state()
                        dec_info = analyze_b_single_batch_decomposition(st, cfg, decay_factor=decay_factor, anneal_ep=ep)
                        assert st["trainRng"].get_state() == rng_before
                        assert b40_accum is not None
                        for k in b40_accum:
                            b40_accum[k] += dec_info[k]
                        pair_b40_dir_batches[b_idx].append(dec_info)
                        b_idx += 1

                    slp.train_batch_instrumented(
                        st,
                        cfg,
                        decay_factor=(decay_factor if is_cont else 1.0),
                        decay_until=(decay_until if is_cont else 0),
                    )

                    if arm == "B" and st["episodes"] == 2000:
                        assert b_idx == 40 and b40_accum is not None and b_J1000 is not None and b_G1000 is not None
                        S2 = slp.softmax_matrix(st["sender"]["logits"])
                        R2 = slp.softmax_matrix(st["receiver"]["logits"])
                        J2 = slp.compute_analytical_accuracy(S2, R2, cfg["noiseP"])
                        G2 = slp.compute_greedy_accuracy(S2, R2, cfg["noiseP"])
                        soft_err = abs(b40_accum["dJ_total"] - (J2 - b_J1000))
                        greedy_err = abs(b40_accum["dG_total"] - (G2 - b_G1000))
                        b_max_soft_recon_err = max(b_max_soft_recon_err, soft_err)
                        b_max_greedy_recon_err = max(b_max_greedy_recon_err, greedy_err)
                        assert soft_err < 1e-12, f"Soft 40-batch reconstruction drift: {soft_err}"
                        assert greedy_err < 1e-12, f"Greedy 40-batch reconstruction drift: {greedy_err}"
                        b40_accum["J_1000"] = b_J1000
                        b40_accum["J_2000"] = J2
                        b40_accum["G_1000"] = b_G1000
                        b40_accum["G_2000"] = G2
                        pair_b40_dir_sums.append(b40_accum)

        # Average AB and BA within this independent seed pair
        for arm in arms_avail:
            for sk in stages_by_arm[arm]:
                d_list = pair_stage_dirs[arm][sk]
                keys = list(d_list[0].keys())
                per_pair_metrics[arm][sk].append({k: 0.5 * (d_list[0][k] + d_list[1][k]) for k in keys})
            for ep in noise_probe_eps:
                vals_ns = [v for v in pair_ns_dirs[arm][str(ep)] if v is not None]
                noise_share_per_pair[arm][str(ep)].append((sum(vals_ns) / len(vals_ns)) if vals_ns else None)
        if pair_ns_ps_e:
            vals_ps = [v for v in pair_ns_ps_e if v is not None]
            noise_share_postshrink_e.append((sum(vals_ps) / len(vals_ps)) if vals_ps else None)

        if pair_b40_dir_sums:
            b_keys = list(pair_b40_dir_sums[0].keys())
            b_40_pair_sums.append({k: 0.5 * (pair_b40_dir_sums[0][k] + pair_b40_dir_sums[1][k]) for k in b_keys})
            for bi in range(40):
                bd0, bd1 = pair_b40_dir_batches[bi]
                b_40_batch_profiles[bi].append({k: 0.5 * (bd0[k] + bd1[k]) for k in bd0.keys()})

    # Aggregate all pair-level summaries (n=20 independent seed pairs)
    by_arm_summary: Dict[str, Any] = {}
    for arm in arms_avail:
        by_arm_summary[arm] = {}
        for sk in stages_by_arm[arm]:
            plist = per_pair_metrics[arm][sk]
            fields = [
                k for k in plist[0].keys()
                if not k.endswith("Count")
            ]
            entry = {f: summarize_20([p[f] for p in plist]) for f in fields}
            if arm in argmax_counts_40dir:
                entry["argmaxCounts40Dirs"] = argmax_counts_40dir[arm][sk]
            by_arm_summary[arm][sk] = entry

    # B 40-batch summary & per-batch trajectory
    b_40_summary: Dict[str, Any] = {
        "batchRange": "1000 -> 2000 (40 batches of size 25)",
        "maxSoftEndpointReconstructionError": b_max_soft_recon_err,
        "maxGreedyEndpointReconstructionError": b_max_greedy_recon_err,
        "cumulative40Batches": {
            k: summarize_20([p[k] for p in b_40_pair_sums])
            for k in b_40_pair_sums[0].keys()
        },
        "batch1Only_1000_to_1025": {
            k: summarize_20([p[k] for p in b_40_batch_profiles[0]])
            for k in ("dJ_shrink", "dJ_learn", "dJ_rewardOnly", "dJ_entropyOnly", "dJ_interactionResidual", "dJ_total", "dG_learn", "dG_total")
        },
        "perBatchMeans": [
            {
                "batchIndex": bi,
                "epStart": 1000 + bi * bsz,
                "epEnd": 1000 + (bi + 1) * bsz,
                "J_pre": round(sum(p["J_pre"] for p in b_40_batch_profiles[bi]) / 20.0, 8),
                "J_postStep": round(sum(p["J_postStep"] for p in b_40_batch_profiles[bi]) / 20.0, 8),
                "G_pre": round(sum(p["G_pre"] for p in b_40_batch_profiles[bi]) / 20.0, 8),
                "G_postStep": round(sum(p["G_postStep"] for p in b_40_batch_profiles[bi]) / 20.0, 8),
                "dJ_shrink": round(sum(p["dJ_shrink"] for p in b_40_batch_profiles[bi]) / 20.0, 8),
                "dJ_learn": round(sum(p["dJ_learn"] for p in b_40_batch_profiles[bi]) / 20.0, 8),
                "dJ_rewardOnly": round(sum(p["dJ_rewardOnly"] for p in b_40_batch_profiles[bi]) / 20.0, 8),
                "dJ_entropyOnly": round(sum(p["dJ_entropyOnly"] for p in b_40_batch_profiles[bi]) / 20.0, 8),
                "dJ_interactionResidual": round(sum(p["dJ_interactionResidual"] for p in b_40_batch_profiles[bi]) / 20.0, 8),
                "dJ_total": round(sum(p["dJ_total"] for p in b_40_batch_profiles[bi]) / 20.0, 8),
                "dG_learn": round(sum(p["dG_learn"] for p in b_40_batch_profiles[bi]) / 20.0, 8),
            }
            for bi in range(40)
        ],
    }

    # Exact per-state noise variance share summary
    ns_summary: Dict[str, Any] = {}
    for arm in arms_avail:
        ns_summary[arm] = {}
        for ep in noise_probe_eps:
            valid = [v for v in noise_share_per_pair[arm][str(ep)] if v is not None]
            ns_summary[arm][str(ep)] = summarize_20(valid) if len(valid) == 20 else {"nValid": len(valid), "mean": None}
    ns_ps_e_valid = [v for v in noise_share_postshrink_e if v is not None]

    return {
        "sourceRun": run_rel,
        "sourceResultsContentSha256": rv.canonical_results_content_sha256(raw),
        "nPairs": len(recs),
        "arms": arms_avail,
        "maxReplayParityError": max_parity_err,
        "tieBreakingRule": "Deterministic smallest-index argmax (strict '>' comparison), identical to signallab_py.argmax and src/core/policy.js",
        "fixedInverseTempMultiplier": inv_one_shot_mult,
        "stagesByArm": stages_by_arm,
        "byArm": by_arm_summary,
        "armB_40BatchDecomposition_1k_to_2k": b_40_summary,
        "perStateNoiseVarianceShare": {
            "formula": "condNoiseRms^2 / (condNoiseRms^2 + ||E[g_rew]||^2) computed per individual state first (None if denominator == 0), then averaged within each independent seed pair (n=20)",
            "byArmAndEpisode": ns_summary,
            "E_postShrink_0plus": summarize_20(ns_ps_e_valid) if len(ns_ps_e_valid) == 20 else None,
        },
    }


def verify_finite_diff_and_uniform_invariants() -> Dict[str, Any]:
    """Quick mathematical self-check: uniform noise RMS == 0.0875 & central finite-diff gradient accuracy < 1e-7."""
    # 1. Exact uniform policy at K=8, B=25, b=0.125
    zeros = [[0.0] * 8 for _ in range(8)]
    ex_u = gd.exact_expected_reward_gradient_and_noise_rms(zeros, zeros, 0.125, 25, 0.0)
    # 2. Central finite difference on random policy
    cfg = slp.merge_config({"K": 8, "noiseP": 0.0, "algoVersion": "py-ref-v1"})
    st = slp.create_pair_state(42, "FD", cfg)
    slp.train_pair_to_episodes(st, 500, cfg)
    ex = gd.exact_expected_reward_gradient_and_noise_rms(st["sender"]["logits"], st["receiver"]["logits"], 0.125, 25, 0.0)
    eps = 1e-6
    max_fd_err = 0.0
    for mat_idx, (mat, eg) in enumerate(((st["sender"]["logits"], ex["egS"]), (st["receiver"]["logits"], ex["egR"]))):
        for i in range(len(mat)):
            for j in range(len(mat[i])):
                orig = mat[i][j]
                mat[i][j] = orig + eps
                jp = slp.compute_analytical_accuracy(slp.softmax_matrix(st["sender"]["logits"]), slp.softmax_matrix(st["receiver"]["logits"]), 0.0)
                mat[i][j] = orig - eps
                jm = slp.compute_analytical_accuracy(slp.softmax_matrix(st["sender"]["logits"]), slp.softmax_matrix(st["receiver"]["logits"]), 0.0)
                mat[i][j] = orig
                fd = (jp - jm) / (2.0 * eps)
                max_fd_err = max(max_fd_err, abs(fd - eg[i][j]))
    assert abs(ex_u["condNoiseRms"] - 0.0875) < 1e-12, f"Uniform noise RMS {ex_u['condNoiseRms']} != 0.0875"
    assert max_fd_err < 1e-7, f"Finite diff err {max_fd_err} >= 1e-7"
    return {
        "uniformK8B25CondNoiseRms": ex_u["condNoiseRms"],
        "uniformExactRewardGradNorm": ex_u["exactRewardGradNorm"],
        "centralFiniteDiffMaxAbsErr": max_fd_err,
    }


def main() -> int:
    invariants = verify_finite_diff_and_uniform_invariants()
    res011 = analyze_study("runs/011")
    res013 = analyze_study("runs/013")

    out = {
        "schemaVersion": "signallab.q40.v1",
        "invariants": invariants,
        "runs011": res011,
        "runs013": res013,
    }
    out_path = ROOT / "reports/q40_confidence_and_reversibility.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Print crisp audit summary
    for tag, res in (("runs/011", res011), ("runs/013", res013)):
        e = res["byArm"]["E"]
        print(f"\n=== Q40 {tag} (maxParityErr={res['maxReplayParityError']:.2e}) ===")
        print("  Arm E Return-to-Original [Soft | Fixed-Inverse-Temp Calibrated | Greedy | Argmax/640]:")
        for sk in ("0-", "0+", "25", "50", "200", "1000", "2000", "5000", "15000"):
            st = e[sk]
            ac = st["argmaxCounts40Dirs"]
            cal = st["calOrigMeanSoft"]["mean"] * 100.0 if "calOrigMeanSoft" in st else float("nan")
            print(
                f"    ep={sk:5s}: soft={st['origMeanSoft']['mean']*100:6.2f}% | "
                f"cal(x{res['fixedInverseTempMultiplier']:.2f})={cal:6.2f}% | "
                f"greedy={st['origMeanGreedy']['mean']*100:6.2f}% | "
                f"argmax={ac['totalSame']:3d}/{ac['totalRows']}"
            )
        b40 = res["armB_40BatchDecomposition_1k_to_2k"]
        c40 = b40["cumulative40Batches"]
        print(
            f"  Arm B 1k->2k (40 batches, maxReconErr soft={b40['maxSoftEndpointReconstructionError']:.2e}, greedy={b40['maxGreedyEndpointReconstructionError']:.2e}):\n"
            f"    Soft J: {c40['J_1000']['mean']*100:.2f}% -> {c40['J_2000']['mean']*100:.2f}% "
            f"(total={c40['dJ_total']['mean']*100:+.2f} pp = shrink {c40['dJ_shrink']['mean']*100:+.2f} + learn {c40['dJ_learn']['mean']*100:+.2f} "
            f"[rew {c40['dJ_rewardOnly']['mean']*100:+.2f}, ent {c40['dJ_entropyOnly']['mean']*100:+.2f}, inter {c40['dJ_interactionResidual']['mean']*100:+.2f}])\n"
            f"    Greedy: {c40['G_1000']['mean']*100:.2f}% -> {c40['G_2000']['mean']*100:.2f}% "
            f"(total={c40['dG_total']['mean']*100:+.2f} pp = shrink {c40['dG_shrink']['mean']*100:+.2f} + learn {c40['dG_learn']['mean']*100:+.2f} "
            f"[rew {c40['dG_rewardOnly']['mean']*100:+.2f}, ent {c40['dG_entropyOnly']['mean']*100:+.2f}, inter {c40['dG_interactionResidual']['mean']*100:+.2f}])"
        )
        ns = res["perStateNoiseVarianceShare"]["byArmAndEpisode"]
        print(
            f"  Per-State Noise Var Share @ep=1000: "
            + ", ".join(f"{a}={ns[a]['1000']['mean']*100:.2f}%" for a in res["arms"])
        )
    print(f"\n[Q40] Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
