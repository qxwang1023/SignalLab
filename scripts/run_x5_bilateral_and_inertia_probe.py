#!/usr/bin/env python3
"""
Exploratory Follow-Up X5: Alternative Explanations & Worst-Sample Autopsy
(Strictly exploratory; never alters Q43 runs/017 or Q44 runs/018 confirmatory verdicts).

Tests three high-value mechanistic questions raised directly by Q42-Q44:
  Part A: Out-of-sample replication of genuine bilateral partial shrink (P50, P70)
          on the exact same 20 confirmation pairs (25001/26001, shared RNG) including
          5k/15k new & bilateral original retention, worstSide vs UL_S and E, plus
          2,000-ep real return retraining & secondary switch-back.
  Part B: Causal test of the Q44 second-order saturation inertia hypothesis:
          apply one-shot shrink (x0.96^80) to the returning agent at ep=5,000 before
          the 2,000-ep single-side return retraining for B, E, and UL_S.
  Part C: Mechanistic autopsy of confirmation worst-case pair #6 (25061/26061) showing
          whether pretrain 7/8 collapse on the frozen receiver structurally caps UL_S.

Saves compact run data to runs/023/results.json and analysis to reports/x5_bilateral_and_inertia_probe.json.
"""

from __future__ import annotations

import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import run_validation as rv
import signallab_py as slp

T_CRIT_95 = {
    18: 2.10092204024096,
    19: 2.093024054408263,
}


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def summarize(vals: List[float]) -> Dict[str, Any]:
    n = len(vals)
    mean = sum(vals) / n
    s = sorted(vals)
    med = 0.5 * (s[n // 2 - 1] + s[n // 2]) if n % 2 == 0 else s[n // 2]
    sd = math.sqrt(sum((x - mean) ** 2 for x in vals) / (n - 1)) if n > 1 else 0.0
    half = T_CRIT_95.get(n - 1, 1.959964) * sd / math.sqrt(n)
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


def scale_policy_logits(pol: Dict[str, Any], mult: float) -> None:
    for row in pol["logits"]:
        for j in range(len(row)):
            row[j] *= mult


def eval_pair_metrics(s_pol: Dict[str, Any], r_pol: Dict[str, Any], r_orig: Dict[str, Any], s_orig: Dict[str, Any], noise_p: float) -> Dict[str, float]:
    S = slp.softmax_matrix(s_pol["logits"])
    R = slp.softmax_matrix(r_pol["logits"])
    Ro = slp.softmax_matrix(r_orig["logits"])
    So = slp.softmax_matrix(s_orig["logits"])
    sb = slp.compute_analytical_accuracy(S, Ro, noise_p)
    rb = slp.compute_analytical_accuracy(So, R, noise_p)
    return {
        "newSoft": slp.compute_analytical_accuracy(S, R, noise_p),
        "newGreedy": slp.compute_greedy_accuracy(S, R, noise_p),
        "senderBack": sb,
        "receiverBack": rb,
        "origMean": 0.5 * (sb + rb),
        "worstSide": min(sb, rb),
    }


def run_single_side_return(
    returning_s: Dict[str, Any],
    returning_r: Dict[str, Any],
    frozen_r_orig: Dict[str, Any],
    frozen_s_orig: Dict[str, Any],
    dir_seed: int,
    direction: str,
    cfg: Dict[str, Any],
    ret_ep: int,
    reshrink_mult: float,
) -> Dict[str, Any]:
    # Branch 1: Sender returns to frozen original receiver (only sender updates)
    s_br = slp.create_readapt_state(returning_s, frozen_r_orig, dir_seed, direction, rng_tag=f"x5-{direction}-sender-ret")
    if reshrink_mult < 1.0:
        scale_policy_logits(s_br["sender"], reshrink_mult)
    fp_r_orig_pre = slp.single_policy_fingerprint(s_br["receiver"])
    for _ in range(ret_ep // cfg["batchSize"]):
        slp.train_batch_selective_instrumented(s_br, cfg, update_sender=True, update_receiver=False)
    assert slp.single_policy_fingerprint(s_br["receiver"]) == fp_r_orig_pre

    # Branch 2: Receiver returns to frozen original sender (only receiver updates)
    r_br = slp.create_readapt_state(frozen_s_orig, returning_r, dir_seed, direction, rng_tag=f"x5-{direction}-recv-ret")
    if reshrink_mult < 1.0:
        scale_policy_logits(r_br["receiver"], reshrink_mult)
    fp_s_orig_pre = slp.single_policy_fingerprint(r_br["sender"])
    for _ in range(ret_ep // cfg["batchSize"]):
        slp.train_batch_selective_instrumented(r_br, cfg, update_sender=False, update_receiver=True)
    assert slp.single_policy_fingerprint(r_br["sender"]) == fp_s_orig_pre

    noise_p = cfg["noiseP"]
    S_ret = slp.softmax_matrix(s_br["sender"]["logits"])
    R_orig = slp.softmax_matrix(frozen_r_orig["logits"])
    S_orig = slp.softmax_matrix(frozen_s_orig["logits"])
    R_ret = slp.softmax_matrix(r_br["receiver"]["logits"])

    s_ret_acc = slp.compute_analytical_accuracy(S_ret, R_orig, noise_p)
    r_ret_acc = slp.compute_analytical_accuracy(S_orig, R_ret, noise_p)
    swb_acc = slp.compute_analytical_accuracy(S_ret, R_ret, noise_p)
    return {
        "senderReturn2k": s_ret_acc,
        "receiverReturn2k": r_ret_acc,
        "meanReturn2k": 0.5 * (s_ret_acc + r_ret_acc),
        "switchBackSoft": swb_acc,
    }


def main() -> int:
    t0 = time.perf_counter()
    cfg17 = json.loads((ROOT / "configs" / "retention_confirm.json").read_text(encoding="utf-8"))
    raw17 = json.loads((ROOT / "runs" / "017" / "results.json").read_text(encoding="utf-8"))
    raw18 = json.loads((ROOT / "reports" / "q44_return_retrain_results.json").read_text(encoding="utf-8"))
    recs17 = {int(r["pairIndex"]): r for r in raw17["records"].values()}

    cfg = slp.merge_config({**cfg17["trainer"], "K": cfg17["K"], "algoVersion": "py-ref-v1"})
    B = int(cfg["batchSize"])
    one_shot = float(cfg17["decayFactor"]) ** (int(cfg17["decayUntilEpisodes"]) // B)
    rng_prefix = str(cfg17["rngTagPrefix"])

    # Accumulators across n=20 pairs
    part_a_arms = ("P50", "P70")
    part_a_5k: Dict[str, Dict[str, List[float]]] = {a: {m: [] for m in ("newSoft", "newGreedy", "origMean", "senderBack", "receiverBack", "worstSide")} for a in part_a_arms}
    part_a_15k: Dict[str, Dict[str, List[float]]] = {a: {m: [] for m in ("newSoft", "origMean", "senderBack", "receiverBack", "worstSide")} for a in part_a_arms}
    part_a_ret_no_shrink: Dict[str, Dict[str, List[float]]] = {a: {m: [] for m in ("senderReturn2k", "receiverReturn2k", "meanReturn2k", "switchBackSoft", "switchBackLoss")} for a in part_a_arms}

    part_b_arms = ("B", "E", "UL_S")
    part_b_reshrink: Dict[str, Dict[str, List[float]]] = {a: {m: [] for m in ("senderReturn2k", "receiverReturn2k", "meanReturn2k", "switchBackSoft", "switchBackLoss")} for a in part_b_arms}
    part_b_uls_sender_only_reshrink: Dict[str, List[float]] = {m: [] for m in ("senderReturn2k", "receiverReturn2k", "meanReturn2k", "switchBackSoft", "switchBackLoss")}

    ref17_5k: Dict[str, Dict[str, List[float]]] = {a: {m: [] for m in ("newSoft", "origMean", "senderBack", "receiverBack", "worstSide")} for a in ("E", "UL_S")}
    ci5 = cfg17["checkpoints"].index(5000)
    pair6_autopsy = None
    max_parity_err_17 = 0.0
    compact_records: Dict[str, Any] = {}

    for idx in range(int(cfg17["numSeedPairs"])):
        if (ROOT / "STOP_REQUESTED").exists():
            print("[STOP] STOP_REQUESTED detected; exiting cleanly.")
            return 0
        tp = time.perf_counter()
        sa = int(cfg17["baseSeedA"]) + idx * int(cfg17["seedStep"])
        sb = int(cfg17["baseSeedB"]) + idx * int(cfg17["seedStep"])
        r17 = recs17[idx]

        # Extract E and UL_S 5k references from runs/017 directly
        for ref_arm in ("E", "UL_S"):
            ab5 = r17["directions"]["AB"]["arms"][ref_arm]["checkpoints"][ci5]
            ba5 = r17["directions"]["BA"]["arms"][ref_arm]["checkpoints"][ci5]
            ref17_5k[ref_arm]["newSoft"].append(0.5 * (ab5["analytical"] + ba5["analytical"]))
            ref17_5k[ref_arm]["origMean"].append(0.5 * (ab5["returnToOriginal"]["meanRetention"] + ba5["returnToOriginal"]["meanRetention"]))
            ref17_5k[ref_arm]["senderBack"].append(0.5 * (ab5["returnToOriginal"]["senderBack"] + ba5["returnToOriginal"]["senderBack"]))
            ref17_5k[ref_arm]["receiverBack"].append(0.5 * (ab5["returnToOriginal"]["receiverBack"] + ba5["returnToOriginal"]["receiverBack"]))
            ref17_5k[ref_arm]["worstSide"].append(0.5 * (
                min(ab5["returnToOriginal"]["senderBack"], ab5["returnToOriginal"]["receiverBack"])
                + min(ba5["returnToOriginal"]["senderBack"], ba5["returnToOriginal"]["receiverBack"])
            ))

        ta = slp.create_pair_state(sa, "A", cfg)
        tb = slp.create_pair_state(sb, "B", cfg)
        slp.train_pair_to_episodes(ta, int(cfg17["pretrainEpisodes"]), cfg)
        slp.train_pair_to_episodes(tb, int(cfg17["pretrainEpisodes"]), cfg)

        if idx == 6:
            da = slp.compute_protocol_diagnostics(slp.softmax_matrix(ta["sender"]["logits"]), slp.softmax_matrix(ta["receiver"]["logits"]), 0.0)
            db = slp.compute_protocol_diagnostics(slp.softmax_matrix(tb["sender"]["logits"]), slp.softmax_matrix(tb["receiver"]["logits"]), 0.0)
            pair6_autopsy = {
                "pairIndex": 6,
                "seedA": sa,
                "seedB": sb,
                "teamA_pretrain": {
                    "analytical": round(da["analyticalAccuracy"], 6),
                    "greedy": round(da["greedyAccuracy"], 6),
                    "activeSymbols": int(da["activeSymbols"]),
                    "minSymbolUsage": round(min(da["symbolUsage"]), 6),
                },
                "teamB_pretrain": {
                    "analytical": round(db["analyticalAccuracy"], 6),
                    "greedy": round(db["greedyAccuracy"], 6),
                    "activeSymbols": int(db["activeSymbols"]),
                    "minSymbolUsage": round(min(db["symbolUsage"]), 6),
                },
                "runs017_UL_S_AB_5k_15k": {
                    "new5k": r17["directions"]["AB"]["arms"]["UL_S"]["checkpoints"][ci5]["analytical"],
                    "new15k": r17["directions"]["AB"]["arms"]["UL_S"]["checkpoints"][-1]["analytical"],
                    "receiverBack5k": r17["directions"]["AB"]["arms"]["UL_S"]["checkpoints"][ci5]["returnToOriginal"]["receiverBack"],
                },
                "runs017_UL_S_BA_5k_15k": {
                    "new5k": r17["directions"]["BA"]["arms"]["UL_S"]["checkpoints"][ci5]["analytical"],
                    "new15k": r17["directions"]["BA"]["arms"]["UL_S"]["checkpoints"][-1]["analytical"],
                    "receiverBack5k": r17["directions"]["BA"]["arms"]["UL_S"]["checkpoints"][ci5]["returnToOriginal"]["receiverBack"],
                },
                "runs017_E_AB_BA_15k": {
                    "AB_15k": r17["directions"]["AB"]["arms"]["E"]["checkpoints"][-1]["analytical"],
                    "BA_15k": r17["directions"]["BA"]["arms"]["E"]["checkpoints"][-1]["analytical"],
                },
            }

        dir_a5 = {a: [] for a in part_a_arms}
        dir_a15 = {a: [] for a in part_a_arms}
        dir_aret = {a: [] for a in part_a_arms}
        dir_bres = {a: [] for a in part_b_arms}
        dir_uls_sonly = []

        for direction in ("AB", "BA"):
            if direction == "AB":
                s_init, r_init = ta["sender"], tb["receiver"]
                r_orig, s_orig = ta["receiver"], tb["sender"]
                dir_seed = sa * 31 + sb
            else:
                s_init, r_init = tb["sender"], ta["receiver"]
                r_orig, s_orig = tb["receiver"], ta["sender"]
                dir_seed = sb * 31 + sa

            # Part A: P50 & P70 on exact same confirmation seeds/RNG
            for arm, alpha in (("P50", 0.50), ("P70", 0.70)):
                st = slp.create_readapt_state(s_init, r_init, dir_seed, direction, rng_tag=f"{rng_prefix}-{direction}-train")
                scale_policy_logits(st["sender"], alpha)
                scale_policy_logits(st["receiver"], alpha)
                for _ in range(5000 // B):
                    slp.train_batch_selective_instrumented(st, cfg, update_sender=True, update_receiver=True)
                m5 = eval_pair_metrics(st["sender"], st["receiver"], r_orig, s_orig, 0.0)
                dir_a5[arm].append(m5)
                # Real 2,000-ep return retraining without re-shrink from ep=5,000 clone
                ret_m = run_single_side_return(st["sender"], st["receiver"], r_orig, s_orig, dir_seed, direction, cfg, 2000, reshrink_mult=1.0)
                ret_m["switchBackLoss"] = m5["newSoft"] - ret_m["switchBackSoft"]
                dir_aret[arm].append(ret_m)
                # Continue to 15,000 ep
                for _ in range(10000 // B):
                    slp.train_batch_selective_instrumented(st, cfg, update_sender=True, update_receiver=True)
                m15 = eval_pair_metrics(st["sender"], st["receiver"], r_orig, s_orig, 0.0)
                dir_a15[arm].append(m15)

            # Part B: Re-replay B, E, UL_S to 5,000 ep (verify exact parity with runs/017!), then test reshrink return!
            for arm in part_b_arms:
                st = slp.create_readapt_state(s_init, r_init, dir_seed, direction, rng_tag=f"{rng_prefix}-{direction}-train")
                if arm == "E":
                    scale_policy_logits(st["sender"], one_shot)
                    scale_policy_logits(st["receiver"], one_shot)
                elif arm == "UL_S":
                    scale_policy_logits(st["sender"], one_shot)
                for _ in range(5000 // B):
                    slp.train_batch_selective_instrumented(
                        st, cfg,
                        decay_factor=(0.96 if arm == "B" else 1.0),
                        decay_until=(2000 if arm == "B" else 0),
                        update_sender=True,
                        update_receiver=(arm != "UL_S"),
                    )
                m5 = eval_pair_metrics(st["sender"], st["receiver"], r_orig, s_orig, 0.0)
                stored_5 = r17["directions"][direction]["arms"][arm]["checkpoints"][ci5]["analytical"]
                max_parity_err_17 = max(max_parity_err_17, abs(m5["newSoft"] - stored_5))

                # Bilateral reshrink (both returning branches shrink x0.96^80)
                rm = run_single_side_return(st["sender"], st["receiver"], r_orig, s_orig, dir_seed, direction, cfg, 2000, reshrink_mult=one_shot)
                rm["switchBackLoss"] = m5["newSoft"] - rm["switchBackSoft"]
                dir_bres[arm].append(rm)

                # For UL_S ONLY: shrink ONLY the adapted sender when returning; leave the already-unmodified frozen receiver UNSHRUNK!
                if arm == "UL_S":
                    s_br = slp.create_readapt_state(st["sender"], r_orig, dir_seed, direction, rng_tag=f"x5-{direction}-sender-ret")
                    scale_policy_logits(s_br["sender"], one_shot)
                    for _ in range(2000 // B):
                        slp.train_batch_selective_instrumented(s_br, cfg, update_sender=True, update_receiver=False)
                    S_ret = slp.softmax_matrix(s_br["sender"]["logits"])
                    R_orig_m = slp.softmax_matrix(r_orig["logits"])
                    S_orig_m = slp.softmax_matrix(s_orig["logits"])
                    R_unmodified = slp.softmax_matrix(st["receiver"]["logits"])
                    s_r = slp.compute_analytical_accuracy(S_ret, R_orig_m, 0.0)
                    r_r = slp.compute_analytical_accuracy(S_orig_m, R_unmodified, 0.0)
                    swb = slp.compute_analytical_accuracy(S_ret, R_unmodified, 0.0)
                    dir_uls_sonly.append({
                        "senderReturn2k": s_r,
                        "receiverReturn2k": r_r,
                        "meanReturn2k": 0.5 * (s_r + r_r),
                        "switchBackSoft": swb,
                        "switchBackLoss": m5["newSoft"] - swb,
                    })

        # Pair-level averaging (n=20 independent pairs)
        for arm in part_a_arms:
            for m in part_a_5k[arm]:
                part_a_5k[arm][m].append(0.5 * (dir_a5[arm][0][m] + dir_a5[arm][1][m]))
            for m in part_a_15k[arm]:
                part_a_15k[arm][m].append(0.5 * (dir_a15[arm][0][m] + dir_a15[arm][1][m]))
            for m in part_a_ret_no_shrink[arm]:
                part_a_ret_no_shrink[arm][m].append(0.5 * (dir_aret[arm][0][m] + dir_aret[arm][1][m]))
        for arm in part_b_arms:
            for m in part_b_reshrink[arm]:
                part_b_reshrink[arm][m].append(0.5 * (dir_bres[arm][0][m] + dir_bres[arm][1][m]))
        for m in part_b_uls_sender_only_reshrink:
            part_b_uls_sender_only_reshrink[m].append(0.5 * (dir_uls_sonly[0][m] + dir_uls_sonly[1][m]))

        compact_records[f"x5|pair{idx}|s{sa}_{sb}"] = {
            "pairIndex": idx,
            "seedA": sa,
            "seedB": sb,
            "P50_5k": {m: round(part_a_5k["P50"][m][-1], 6) for m in part_a_5k["P50"]},
            "P70_5k": {m: round(part_a_5k["P70"][m][-1], 6) for m in part_a_5k["P70"]},
            "P50_return2k": {m: round(part_a_ret_no_shrink["P50"][m][-1], 6) for m in part_a_ret_no_shrink["P50"]},
            "P70_return2k": {m: round(part_a_ret_no_shrink["P70"][m][-1], 6) for m in part_a_ret_no_shrink["P70"]},
            "UL_S_senderReshrink_return2k": {m: round(part_b_uls_sender_only_reshrink[m][-1], 6) for m in part_b_uls_sender_only_reshrink},
        }
        print(
            f"[x5] pair={idx:2d} ({sa}/{sb}) | P50 new={part_a_5k['P50']['newSoft'][-1]*100:5.1f}% worst={part_a_5k['P50']['worstSide'][-1]*100:5.1f}% | "
            f"P70 new={part_a_5k['P70']['newSoft'][-1]*100:5.1f}% worst={part_a_5k['P70']['worstSide'][-1]*100:5.1f}% | "
            f"UL_S(reshrink S) ret={part_b_uls_sender_only_reshrink['senderReturn2k'][-1]*100:5.1f}% ({time.perf_counter()-tp:.2f}s)",
            flush=True,
        )

    assert max_parity_err_17 < 1e-12, f"Parity drift vs runs/017: {max_parity_err_17}"

    # Save compact runs/023/results.json
    run_dir = ROOT / "runs" / "023"
    run_dir.mkdir(parents=True, exist_ok=True)
    store23 = {
        "schemaVersion": "signallab.x5.v1",
        "sourceSeedSpec": "configs/retention_confirm.json (25001/26001, n=20 pairs)",
        "exploratoryNote": "Exploratory follow-up X5; does not modify runs/017 or runs/018.",
        "maxParityErrVsRuns017": max_parity_err_17,
        "records": compact_records,
    }
    (run_dir / "results.json").write_text(json.dumps(store23, indent=2) + "\n", encoding="utf-8")

    # Build analytical summary report
    part_a_summary = {}
    for arm in part_a_arms:
        part_a_summary[arm] = {
            "at5000": {m: summarize(part_a_5k[arm][m]) for m in part_a_5k[arm]},
            "at15000": {m: summarize(part_a_15k[arm][m]) for m in part_a_15k[arm]},
            "minus_E_5k": {
                m: summarize([part_a_5k[arm][m][i] - ref17_5k["E"][m][i] for i in range(20)])
                for m in ("newSoft", "origMean", "senderBack", "receiverBack", "worstSide")
            },
            "minus_UL_S_5k": {
                m: summarize([part_a_5k[arm][m][i] - ref17_5k["UL_S"][m][i] for i in range(20)])
                for m in ("newSoft", "origMean", "senderBack", "receiverBack", "worstSide")
            },
            "return2kNoShrink": {m: summarize(part_a_ret_no_shrink[arm][m]) for m in part_a_ret_no_shrink[arm]},
        }

    report = {
        "schemaVersion": "signallab.x5.bilateral_and_inertia.v1",
        "generatedAt": now_iso(),
        "elapsedSeconds": round(time.perf_counter() - t0, 2),
        "sourceRun": "runs/023",
        "sourceResultsContentSha256": rv.canonical_results_content_sha256(store23),
        "maxParityErrVsRuns017": max_parity_err_17,
        "partA_bilateralPartialShrinkOutOfSample": part_a_summary,
        "partB_causalReshrinkReturnTest": {
            "q44NoShrinkReference2k": {
                arm: {
                    "senderReturn2k": raw18["byArm"][arm]["senderReturnCurveSoft"][-1]["mean"],
                    "receiverReturn2k": raw18["byArm"][arm]["receiverReturnCurveSoft"][-1]["mean"],
                    "meanReturn2k": raw18["byArm"][arm]["meanReturnCurveSoft"][-1]["mean"],
                    "switchBackSoft": raw18["byArm"][arm]["switchBackAfterReturn_soft"]["mean"],
                }
                for arm in part_b_arms
            },
            "bothBranchesReshrinkAt5k": {
                arm: {m: summarize(part_b_reshrink[arm][m]) for m in part_b_reshrink[arm]}
                for arm in part_b_arms
            },
            "UL_S_smartSenderOnlyReshrink": {
                m: summarize(part_b_uls_sender_only_reshrink[m]) for m in part_b_uls_sender_only_reshrink
            },
        },
        "partC_worstPair6Autopsy": pair6_autopsy,
    }
    out_p = ROOT / "reports" / "x5_bilateral_and_inertia_probe.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("\n================ X5 EXPLORATORY FOLLOW-UP SUMMARY ================")
    for arm in part_a_arms:
        a5 = part_a_summary[arm]["at5000"]
        ve = part_a_summary[arm]["minus_E_5k"]
        vu = part_a_summary[arm]["minus_UL_S_5k"]
        rt = part_a_summary[arm]["return2kNoShrink"]
        print(
            f"  Part A {arm} @5k: new={a5['newSoft']['mean']*100:.2f}% ({ve['newSoft']['mean']*100:+.2f}pp vs E) | "
            f"orig={a5['origMean']['mean']*100:.2f}% (S={a5['senderBack']['mean']*100:.2f}%, R={a5['receiverBack']['mean']*100:.2f}%, worst={a5['worstSide']['mean']*100:.2f}%, {vu['worstSide']['mean']*100:+.2f}pp vs UL_S!) | "
            f"ret2k={rt['meanReturn2k']['mean']*100:.2f}%, swBack={rt['switchBackSoft']['mean']*100:.2f}%"
        )
    us = report["partB_causalReshrinkReturnTest"]["UL_S_smartSenderOnlyReshrink"]
    q44_u = report["partB_causalReshrinkReturnTest"]["q44NoShrinkReference2k"]["UL_S"]
    print(
        f"  Part B Causal Reshrink on UL_S Returning Sender: "
        f"senderReturn2k jumps {q44_u['senderReturn2k']*100:.2f}% -> {us['senderReturn2k']['mean']*100:.2f}% "
        f"(meanReturn {q44_u['meanReturn2k']*100:.2f}% -> {us['meanReturn2k']['mean']*100:.2f}%, R untouched {us['receiverReturn2k']['mean']*100:.2f}%, swBack={us['switchBackSoft']['mean']*100:.2f}%)"
    )
    print(f"  Part C Pair 6 Autopsy: {json.dumps(pair6_autopsy)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
