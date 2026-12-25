"""
SignalLab v0.7.0 Q52 Block IV Runner:
  - `--part return_probe_and_bilateral` -> runs/027 (Part 1: UL_S & UL_R paired return probe across 2 RNG streams;
                                                     Part 2: budget-matched bilateral return 1k+1k vs 2k/1k & 2k+2k vs 4k/2k)
  - `--part three_cycle` -> runs/028 (Part 3: 3-cycle old<->new repeated switching + equal-total-budget no-return control,
                                      branching from the EXACT same Block IV 43001/44001 5k states)

All runs are single-thread, CPU-only, atomic, validated before --resume skip, and respect root STOP_REQUESTED.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import signallab_py as slp
import run_validation as rv
from run_v070_study import ONE_SHOT_FULL_ALPHA, atomic_write_json, atomic_write_pretty_json, get_v070_arm_spec, lf_sha256

STOP_FILE = ROOT / "STOP_REQUESTED"
SCHEMA_P12 = "signallab-v070-block4-return-v1"
SCHEMA_P3 = "signallab-v070-block4-3cycle-v1"


def clone_policy(pol: Dict[str, Any]) -> Dict[str, Any]:
    return {"role": pol["role"], "id": pol["id"], "K": pol["K"], "logits": slp.clone_matrix(pol["logits"])}


def make_fresh_policy(role: str, K: int, rng: slp.PRNG, init_scale: float, pol_id: str) -> Dict[str, Any]:
    rows, cols = (slp.NUM_OBJECTS, K) if role == "sender" else (K, slp.NUM_OBJECTS)
    return {"role": role, "id": pol_id, "K": K, "logits": slp.create_random_matrix(rows, cols, rng, init_scale)}


def eval_acc(s_pol: Dict[str, Any], r_pol: Dict[str, Any], noise_p: float) -> Tuple[float, float]:
    S = slp.softmax_matrix(s_pol["logits"])
    R = slp.softmax_matrix(r_pol["logits"])
    return slp.compute_analytical_accuracy(S, R, noise_p), slp.compute_greedy_accuracy(S, R, noise_p)


def scale_policy_inplace(pol: Dict[str, Any], alpha: float) -> None:
    if alpha == 1.0:
        return
    for row in pol["logits"]:
        for j in range(len(row)):
            row[j] *= alpha


def train_to_5k_state(
    arm: str,
    s_init: Dict[str, Any],
    r_init: Dict[str, Any],
    dir_seed: int,
    direction: str,
    cfg: Dict[str, Any],
    target_ep: int = 5000,
) -> Dict[str, Any]:
    spec = get_v070_arm_spec(arm)
    pair = slp.create_readapt_state(s_init, r_init, dir_seed, direction, rng_tag=f"v070-{direction}")
    scale_policy_inplace(pair["sender"], float(spec["alphaS"]))
    scale_policy_inplace(pair["receiver"], float(spec["alphaR"]))
    beta = float(spec["anchorBeta"])
    anchor_until = int(spec["anchorUntil"])
    a_s0 = slp.clone_matrix(pair["sender"]["logits"]) if beta > 0.0 else None
    a_r0 = slp.clone_matrix(pair["receiver"]["logits"]) if beta > 0.0 else None

    bsz = int(cfg["batchSize"])
    ep = 0
    while ep < target_ep:
        slp.train_batch_selective_instrumented(
            pair, cfg, decay_factor=1.0, decay_until=0, update_sender=spec["updS"], update_receiver=spec["updR"]
        )
        ep += bsz
        if beta > 0.0 and ep <= anchor_until:
            om = 1.0 - beta
            if spec["updS"] and a_s0 is not None:
                for i, row in enumerate(pair["sender"]["logits"]):
                    ar = a_s0[i]
                    for j in range(len(row)):
                        row[j] = om * row[j] + beta * ar[j]
            if spec["updR"] and a_r0 is not None:
                for i, row in enumerate(pair["receiver"]["logits"]):
                    ar = a_r0[i]
                    for j in range(len(row)):
                        row[j] = om * row[j] + beta * ar[j]
    return pair


def run_single_side_return(
    role: str,  # "sender" or "receiver"
    active_pol: Dict[str, Any],
    frozen_orig_partner: Dict[str, Any],
    frozen_new_partner: Dict[str, Any],
    rng_seed: int,
    rng_tag: str,
    cfg: Dict[str, Any],
    target_ep: int,
    checkpoints: List[int],
    *,
    mode: str = "continue",  # continue | reshrink | fresh | backup
    backup_pol: Optional[Dict[str, Any]] = None,
    fresh_init_seed: int = 0,
    keep_snapshots_at: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Train ONLY `role` against `frozen_orig_partner`, evaluating read-only switch-back vs `frozen_new_partner`."""
    noise_p = float(cfg["noiseP"])
    K = int(cfg["K"])
    bsz = int(cfg["batchSize"])
    upd_s = role == "sender"
    upd_r = role == "receiver"

    if role == "sender":
        s_pre, r_pre = clone_policy(active_pol), clone_policy(frozen_orig_partner)
    else:
        s_pre, r_pre = clone_policy(frozen_orig_partner), clone_policy(active_pol)

    old_pre_s, old_pre_g = eval_acc(s_pre, r_pre, noise_p)
    if role == "sender":
        sb_pre_s, sb_pre_g = eval_acc(s_pre, frozen_new_partner, noise_p)
    else:
        sb_pre_s, sb_pre_g = eval_acc(frozen_new_partner, r_pre, noise_p)
    pre_int = {
        "episodes": 0,
        "phase": "0-",
        "oldSoft": old_pre_s,
        "oldGreedy": old_pre_g,
        "switchBackNewSoft": sb_pre_s,
        "switchBackNewGreedy": sb_pre_g,
    }

    # Build post-intervention active policy
    if mode == "continue":
        act = clone_policy(active_pol)
    elif mode == "reshrink":
        act = clone_policy(active_pol)
        scale_policy_inplace(act, ONE_SHOT_FULL_ALPHA)
    elif mode == "fresh":
        fr_rng = slp.PRNG(fresh_init_seed)
        act = make_fresh_policy(role, K, fr_rng, cfg["initScale"], active_pol["id"])
    elif mode == "backup":
        assert backup_pol is not None
        act = clone_policy(backup_pol)
    else:
        raise ValueError(f"Unknown return mode {mode!r}")

    if role == "sender":
        pair = slp.create_readapt_state(act, frozen_orig_partner, rng_seed, "retS", rng_tag=rng_tag)
    else:
        pair = slp.create_readapt_state(frozen_orig_partner, act, rng_seed, "retR", rng_tag=rng_tag)
    frozen_fp0 = slp.single_policy_fingerprint(pair["receiver" if role == "sender" else "sender"])

    cps = sorted(checkpoints)
    snaps_want = set(keep_snapshots_at or [])
    snaps_out: Dict[int, Dict[str, Any]] = {}
    recorded: List[Dict[str, Any]] = []
    next_i = 0
    ep_now = 0
    upd_cum = 0

    def snap_pt(ep_val: int) -> Dict[str, Any]:
        os_, og_ = eval_acc(pair["sender"], pair["receiver"], noise_p)
        if role == "sender":
            sbs, sbg = eval_acc(pair["sender"], frozen_new_partner, noise_p)
        else:
            sbs, sbg = eval_acc(frozen_new_partner, pair["receiver"], noise_p)
        return {
            "episodes": ep_val,
            "oldSoft": os_,
            "oldGreedy": og_,
            "switchBackNewSoft": sbs,
            "switchBackNewGreedy": sbg,
            "rngState": pair["trainRng"].get_state(),
            "roleUpdatesCum": upd_cum,
        }

    def record_due() -> None:
        nonlocal next_i
        while next_i < len(cps) and ep_now >= cps[next_i]:
            recorded.append(snap_pt(ep_now))
            if ep_now in snaps_want:
                snaps_out[ep_now] = clone_policy(pair["sender" if role == "sender" else "receiver"])
            next_i += 1

    record_due()
    if mode != "backup":
        while ep_now < target_ep:
            res = slp.train_batch_selective_instrumented(
                pair, cfg, decay_factor=1.0, decay_until=0, update_sender=upd_s, update_receiver=upd_r
            )
            ep_now += bsz
            upd_cum += int(res["senderParamsUpdated"] if upd_s else res["receiverParamsUpdated"])
            record_due()
    else:
        # Backup restore requires 0 training; replicate constant read-only metrics across checkpoints
        while next_i < len(cps):
            ep_now = cps[next_i]
            recorded.append(snap_pt(ep_now))
            next_i += 1

    frozen_fp1 = slp.single_policy_fingerprint(pair["receiver" if role == "sender" else "sender"])
    assert frozen_fp1 == frozen_fp0, f"Frozen original partner drifted in {role}/{mode}!"

    # Compute exact normalized trapezoidal AUC over [0+, 50, 200, 500] if present
    by_ep = {p["episodes"]: p["oldSoft"] for p in recorded}
    auc500 = None
    if all(e in by_ep for e in (0, 50, 200, 500)):
        auc500 = (
            0.5 * (by_ep[0] + by_ep[50]) * 50.0
            + 0.5 * (by_ep[50] + by_ep[200]) * 150.0
            + 0.5 * (by_ep[200] + by_ep[500]) * 300.0
        ) / 500.0

    # Time to reach >= 0.80 (first checkpoint >= 0.80, or None)
    t80 = next((p["episodes"] for p in recorded if p["oldSoft"] >= 0.80), None)

    return {
        "mode": mode,
        "role": role,
        "extraStorageFloats": 64 if mode == "backup" else 0,
        "frozenPartnerZeroDrift": True,
        "preIntervention": pre_int,
        "checkpoints": recorded,
        "aucFirst500": auc500,
        "timeTo80": t80,
        "reached80": t80 is not None,
        "_snapshots": snaps_out,
        "_finalPolicy": clone_policy(pair["sender" if role == "sender" else "receiver"]),
    }


def run_continue_new_control(
    arm: str,
    s_5k: Dict[str, Any],
    r_5k: Dict[str, Any],
    r_orig: Dict[str, Any],
    s_orig: Dict[str, Any],
    rng_seed: int,
    rng_tag: str,
    cfg: Dict[str, Any],
    checkpoints: List[int],
    *,
    init_episodes: int = 5000,
    recent_rewards: Optional[List[float]] = None,
) -> List[Dict[str, Any]]:
    spec = get_v070_arm_spec(arm)
    noise_p = float(cfg["noiseP"])
    bsz = int(cfg["batchSize"])
    pair = slp.create_readapt_state(s_5k, r_5k, rng_seed, "contNew", rng_tag=rng_tag)
    pair["episodes"] = init_episodes
    pair["batches"] = init_episodes // bsz
    if recent_rewards is not None:
        pair["recentBatchRewards"] = list(recent_rewards)

    cps = sorted(checkpoints)
    target = cps[-1]
    out = []
    next_i = 0
    done = 0

    def rec_due() -> None:
        nonlocal next_i
        while next_i < len(cps) and done >= cps[next_i]:
            ns, ng = eval_acc(pair["sender"], pair["receiver"], noise_p)
            sb, _ = eval_acc(pair["sender"], r_orig, noise_p)
            rb, _ = eval_acc(s_orig, pair["receiver"], noise_p)
            out.append({
                "extraEpisodes": done,
                "newSoft": ns,
                "newGreedy": ng,
                "senderBack": sb,
                "receiverBack": rb,
                "meanRetention": 0.5 * (sb + rb),
                "worstSide": min(sb, rb),
                "rngState": pair["trainRng"].get_state(),
            })
            next_i += 1

    rec_due()
    while done < target:
        slp.train_batch_selective_instrumented(
            pair, cfg, decay_factor=1.0, decay_until=0, update_sender=spec["updS"], update_receiver=spec["updR"]
        )
        done += bsz
        rec_due()
    return out


def run_three_cycle_arm(
    arm_label: str,
    s_5k: Dict[str, Any],
    r_5k: Dict[str, Any],
    s_init: Dict[str, Any],
    r_init: Dict[str, Any],
    s_orig: Dict[str, Any],
    r_orig: Dict[str, Any],
    dir_seed: int,
    direction: str,
    cfg: Dict[str, Any],
    *,
    cycles: int = 3,
    ret_per_role: int = 1000,
    new_seg: int = 2000,
) -> Dict[str, Any]:
    """
    Execute 3 full Return -> New switching cycles starting from 5k swapped state,
    plus an equal-total-budget (12,000 ep) no-return control.
    """
    noise_p = float(cfg["noiseP"])
    bsz = int(cfg["batchSize"])
    is_reshrink_uls = arm_label == "UL_S_reshrink"
    is_backup_ref = arm_label == "BACKUP_REF"
    base_arm = "UL_S" if is_reshrink_uls else ("P50" if is_backup_ref else arm_label)
    spec = get_v070_arm_spec(base_arm)

    s_act = clone_policy(s_5k)
    r_act = clone_policy(r_5k)
    # Extra-storage backup reference keeps both old (s_orig, r_orig) and new (s_5k, r_5k) snapshots!
    seg_records = []
    worst_seg_n = 1.0
    worst_seg_w = 1.0

    for c in range(1, cycles + 1):
        # --- Return Segment ---
        s_start, _ = eval_acc(s_act, r_orig, noise_p)
        r_start, _ = eval_acc(s_orig, r_act, noise_p)
        m_start, w_start = 0.5 * (s_start + r_start), min(s_start, r_start)

        if is_backup_ref:
            # Zero training needed: switch pointer to stored original-partner snapshot (s_init, r_init)!
            s_ret = clone_policy(s_init)
            r_ret = clone_policy(r_init)
            s_upd_cnt, r_upd_cnt = 0, 0
        else:
            # Sender trains `ret_per_role` with frozen r_orig
            s_work = clone_policy(s_act)
            if is_reshrink_uls:
                scale_policy_inplace(s_work, ONE_SHOT_FULL_ALPHA)
            p_s = slp.create_readapt_state(s_work, r_orig, dir_seed + 600000 + c * 100 + 1, "cycRetS", rng_tag=f"c{c}-retS-{direction}")
            s_upd_cnt = 0
            for _ in range(ret_per_role // bsz):
                res = slp.train_batch_selective_instrumented(p_s, cfg, update_sender=True, update_receiver=False)
                s_upd_cnt += int(res["senderParamsUpdated"])
            s_ret = clone_policy(p_s["sender"])

            # Receiver trains `ret_per_role` with frozen s_orig (unless UL_S where receiver is permanently frozen!)
            if spec["updR"]:
                r_work = clone_policy(r_act)
                p_r = slp.create_readapt_state(s_orig, r_work, dir_seed + 600000 + c * 100 + 2, "cycRetR", rng_tag=f"c{c}-retR-{direction}")
                r_upd_cnt = 0
                for _ in range(ret_per_role // bsz):
                    res = slp.train_batch_selective_instrumented(p_r, cfg, update_sender=False, update_receiver=True)
                    r_upd_cnt += int(res["receiverParamsUpdated"])
                r_ret = clone_policy(p_r["receiver"])
            else:
                r_ret = clone_policy(r_act)  # frozen original receiver
                r_upd_cnt = 0

        s_end, _ = eval_acc(s_ret, r_orig, noise_p)
        r_end, _ = eval_acc(s_orig, r_ret, noise_p)
        m_end, w_end = 0.5 * (s_end + r_end), min(s_end, r_end)

        # Immediate read-only switch-back to new partner
        if is_backup_ref:
            # Snapshot restore swaps pointer back to stored new-partner snapshot (s_5k, r_5k);
            # also record unflipped cross-team eval for transparency.
            sw_both, _ = eval_acc(s_5k, r_5k, noise_p)
            sw_s_only, _ = eval_acc(s_5k, r_act, noise_p)
            sw_r_only, _ = eval_acc(s_act, r_5k, noise_p)
        else:
            sw_both, _ = eval_acc(s_ret, r_ret, noise_p)
            sw_s_only, _ = eval_acc(s_ret, r_act, noise_p)
            sw_r_only, _ = eval_acc(s_act, r_ret, noise_p)

        # --- New-Partner Segment ---
        if is_backup_ref:
            # Switch back to stored 5k new-partner snapshot!
            s_next = clone_policy(s_5k)
            r_next = clone_policy(r_5k)
            n_start, _ = eval_acc(s_next, r_next, noise_p)
            n_end = n_start
        else:
            s_new_in = clone_policy(s_ret)
            r_new_in = clone_policy(r_ret)
            n_start = sw_both
            if is_reshrink_uls:
                scale_policy_inplace(s_new_in, ONE_SHOT_FULL_ALPHA)
            p_n = slp.create_readapt_state(s_new_in, r_new_in, dir_seed + 600000 + c * 100 + 3, "cycNew", rng_tag=f"c{c}-new-{direction}")
            for _ in range(new_seg // bsz):
                slp.train_batch_selective_instrumented(p_n, cfg, update_sender=spec["updS"], update_receiver=spec["updR"])
            s_next = clone_policy(p_n["sender"])
            r_next = clone_policy(p_n["receiver"])
            n_end, _ = eval_acc(s_next, r_next, noise_p)

        s_after_new, _ = eval_acc(s_next, r_orig, noise_p)
        r_after_new, _ = eval_acc(s_orig, r_next, noise_p)
        w_after_new = min(s_after_new, r_after_new)
        m_after_new = 0.5 * (s_after_new + r_after_new)

        worst_seg_n = min(worst_seg_n, n_start, n_end)
        if is_backup_ref:
            # During active old-partner segments, BACKUP_REF uses its restored old snapshot (w_end ~99.6%);
            # afterNewOldRetention still logs the unflipped new snapshot's old accuracy transparently.
            worst_seg_w = min(worst_seg_w, w_end)
        else:
            worst_seg_w = min(worst_seg_w, w_start, w_end, w_after_new)

        seg_records.append({
            "cycle": c,
            "returnStart": {"S": s_start, "R": r_start, "M": m_start, "W": w_start},
            "returnEnd": {"S": s_end, "R": r_end, "M": m_end, "W": w_end, "senderUpdates": s_upd_cnt, "receiverUpdates": r_upd_cnt},
            "switchBackInstant": {"both": sw_both, "senderOnly": sw_s_only, "receiverOnly": sw_r_only},
            "newStartN": n_start,
            "newEndN": n_end,
            "afterNewOldRetention": {"S": s_after_new, "R": r_after_new, "M": m_after_new, "W": w_after_new},
        })
        s_act, r_act = s_next, r_next

    # Equal-total-budget no-return control (12,000 ep continuous with new partner)
    no_ret_ctrl = None
    if not is_backup_ref and not is_reshrink_uls:
        no_ret_ctrl = run_continue_new_control(
            base_arm, s_5k, r_5k, r_orig, s_orig,
            dir_seed + 650000, f"noRetCtrl-{direction}", cfg,
            [0, 2000, 4000, 6000, 8000, 10000, 12000],
            init_episodes=5000,
        )

    return {
        "arm": arm_label,
        "extraStorageFloats": 128 if is_backup_ref else (spec["extraFloats"]),
        "mechanismCategory": (
            "snapshot_restore" if is_backup_ref
            else ("relearn_with_reshrink" if is_reshrink_uls else "online_weight_adaptation")
        ),
        "cycles": seg_records,
        "worstSegmentNewN": worst_seg_n,
        "worstSegmentOldW": worst_seg_w,
        "meanCycleEndNewN": sum(x["newEndN"] for x in seg_records) / len(seg_records),
        "meanCycleEndOldW": sum(x["returnEnd"]["W"] for x in seg_records) / len(seg_records),
        "meanSwitchBackInstantBoth": sum(x["switchBackInstant"]["both"] for x in seg_records) / len(seg_records),
        "meanAfterNewOldW": sum(x["afterNewOldRetention"]["W"] for x in seg_records) / len(seg_records),
        "equalBudgetNoReturnControl": no_ret_ctrl,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="SignalLab v0.7.0 Q52 Block IV Runner")
    ap.add_argument("--config", default=str(ROOT / "configs" / "v070_block4_return_switch.json"))
    ap.add_argument("--part", choices=("return_probe_and_bilateral", "three_cycle"), required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--extra-challenger", default="", help="Optional locked Block III challenger arm name")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--minutes", type=float, default=2.8)
    ap.add_argument("--max-pairs", type=int, default=0)
    args = ap.parse_args()

    cfg_doc = json.loads(Path(args.config).read_text(encoding="utf-8"))
    challenger = args.extra_challenger.strip()
    schema = SCHEMA_P12 if args.part == "return_probe_and_bilateral" else SCHEMA_P3

    bilat_arms = list(cfg_doc["part2_bilateralReturn"]["baseArms"])
    cyc_arms = list(cfg_doc["part3_threeCycleSwitch"]["baseArms"]) + ["BACKUP_REF"]
    if challenger:
        if challenger not in bilat_arms:
            bilat_arms.append(challenger)
        if challenger not in cyc_arms:
            cyc_arms.insert(0, challenger)

    effective = {
        "studyId": cfg_doc["studyId"] + "_" + args.part,
        "part": args.part,
        "algoVersion": cfg_doc["algoVersion"],
        "K": int(cfg_doc["K"]),
        "noiseP": float(cfg_doc["noiseP"]),
        "numSeedPairs": int(cfg_doc["numSeedPairs"]),
        "baseSeedA": int(cfg_doc["baseSeedA"]),
        "baseSeedB": int(cfg_doc["baseSeedB"]),
        "seedStep": int(cfg_doc["seedStep"]),
        "directions": list(cfg_doc["directions"]),
        "pretrainEpisodes": int(cfg_doc["pretrainEpisodes"]),
        "initialNewEpisodes": int(cfg_doc["initialNewEpisodes"]),
        "bilateralArms": bilat_arms,
        "threeCycleArms": cyc_arms,
        "trainer": dict(cfg_doc["trainer"]),
    }
    plan_hash = rv.canonical_hash(effective)
    manifest = {
        "schemaVersion": schema,
        "createdAt": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "studyId": effective["studyId"],
        "sourceSeedBlock": "Block_IV_43001_44001",
        "algoVersion": effective["algoVersion"],
        "planHash": plan_hash,
        "coreLfSha256": lf_sha256(ROOT / "scripts" / "signallab_py.py"),
        "runnerLfSha256": lf_sha256(Path(__file__).resolve()),
        "effectiveSpec": effective,
    }

    run_dir = Path(args.run_dir)
    mp = run_dir / "run_manifest.json"
    rp = run_dir / "results.json"

    if run_dir.exists() and any(run_dir.iterdir()):
        if not args.resume:
            print(f"[ERROR] {run_dir} is non-empty; pass --resume.", file=sys.stderr)
            return 2
        old_m = json.loads(mp.read_text(encoding="utf-8"))
        if old_m.get("planHash") != plan_hash or old_m.get("coreLfSha256") != manifest["coreLfSha256"] or old_m.get("runnerLfSha256") != manifest["runnerLfSha256"]:
            print("[ERROR] Manifest/core/runner hash mismatch on --resume!", file=sys.stderr)
            return 2
        store = json.loads(rp.read_text(encoding="utf-8"))
        if store.get("planHash") != plan_hash:
            print("[ERROR] results.json planHash mismatch!", file=sys.stderr)
            return 2
    else:
        run_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_pretty_json(run_dir / "config_used.json", cfg_doc)
        atomic_write_pretty_json(mp, manifest)
        store = {
            "schemaVersion": schema,
            "studyId": effective["studyId"],
            "sourceSeedBlock": "Block_IV_43001_44001",
            "planHash": plan_hash,
            "createdAt": manifest["createdAt"],
            "updatedAt": manifest["createdAt"],
            "effectiveSpec": effective,
            "records": {},
        }
        atomic_write_json(rp, store)

    K = effective["K"]
    noise_p = effective["noiseP"]
    cfg = slp.merge_config({**effective["trainer"], "K": K, "noiseP": noise_p, "algoVersion": effective["algoVersion"]})
    deadline = time.monotonic() + max(0.2, args.minutes) * 60.0
    newly_run, skipped = 0, 0

    for idx in range(effective["numSeedPairs"]):
        sA = effective["baseSeedA"] + idx * effective["seedStep"]
        sB = effective["baseSeedB"] + idx * effective["seedStep"]
        key = f"{effective['studyId']}|{plan_hash[:12]}|pair{idx:02d}|s{sA}_{sB}"
        if args.resume and key in store["records"]:
            skipped += 1
            continue
        if STOP_FILE.exists():
            print(f"[STOP] STOP_REQUESTED present. newly_run={newly_run}, skipped={skipped}, total={len(store['records'])}")
            return 0
        if args.max_pairs > 0 and newly_run >= args.max_pairs:
            print(f"[BATCH] Reached --max-pairs={args.max_pairs}. newly_run={newly_run}, skipped={skipped}, total={len(store['records'])}")
            return 0
        if time.monotonic() >= deadline:
            print(f"[STOP] Time budget reached. newly_run={newly_run}, skipped={skipped}, total={len(store['records'])}")
            return 0

        t0 = time.perf_counter()
        team_a = slp.create_pair_state(sA, "A", cfg)
        team_b = slp.create_pair_state(sB, "B", cfg)
        slp.train_pair_to_episodes(team_a, effective["pretrainEpisodes"], cfg)
        slp.train_pair_to_episodes(team_b, effective["pretrainEpisodes"], cfg)
        pre_cross = slp.compute_cross_team_matrix(team_a, team_b, noise_p)

        dir_out: Dict[str, Any] = {}
        for d in effective["directions"]:
            if d == "AB":
                s_init, r_init = team_a["sender"], team_b["receiver"]
                r_orig, s_orig = team_a["receiver"], team_b["sender"]
                dir_seed = sA * 31 + sB
            else:
                s_init, r_init = team_b["sender"], team_a["receiver"]
                r_orig, s_orig = team_b["receiver"], team_a["sender"]
                dir_seed = sB * 31 + sA

            if args.part == "return_probe_and_bilateral":
                # Part 1: Paired UL_S & UL_R return probe across 2 independent RNG streams
                p1_cfg = cfg_doc["part1_returnProbe"]
                p1_cps = p1_cfg["checkpoints"]
                p1_res = {}
                for base_u, role in (("UL_S", "sender"), ("UL_R", "receiver")):
                    st5 = train_to_5k_state(base_u, s_init, r_init, dir_seed, d, cfg, effective["initialNewEpisodes"])
                    n5, _ = eval_acc(st5["sender"], st5["receiver"], noise_p)
                    sb5, _ = eval_acc(st5["sender"], r_orig, noise_p)
                    rb5, _ = eval_acc(s_orig, st5["receiver"], noise_p)
                    streams_out = {}
                    for st_name, offset in (("streamA", 0), ("streamB", int(p1_cfg["streamBSeedOffset"]))):
                        arm_map = {}
                        for m_name in p1_cfg["returnArms"]:
                            r_out = run_single_side_return(
                                role,
                                st5["sender" if role == "sender" else "receiver"],
                                r_orig if role == "sender" else s_orig,
                                st5["receiver" if role == "sender" else "sender"],
                                dir_seed + 410000 + offset,
                                f"p1-{base_u}-{st_name}-{d}",
                                cfg,
                                int(p1_cfg["returnEpisodes"]),
                                p1_cps,
                                mode=m_name,
                                backup_pol=s_init if role == "sender" else r_init,
                                fresh_init_seed=(dir_seed ^ 0x51A7F3) + offset + (0 if role == "sender" else 99991),
                            )
                            r_out.pop("_snapshots", None)
                            r_out.pop("_finalPolicy", None)
                            arm_map[m_name] = r_out
                        streams_out[st_name] = arm_map
                    p1_res[base_u] = {
                        "at5k": {"N": n5, "S": sb5, "R": rb5, "M": 0.5 * (sb5 + rb5), "W": min(sb5, rb5)},
                        "streams": streams_out,
                    }

                # Part 2: Budget-matched bilateral return (1k+1k vs 2k/1k, 2k+2k vs 4k/2k)
                p2_cps = cfg_doc["part2_bilateralReturn"]["checkpoints"]
                p2_res = {}
                for arm in bilat_arms:
                    st5 = train_to_5k_state(arm, s_init, r_init, dir_seed, d, cfg, effective["initialNewEpisodes"])
                    n5, _ = eval_acc(st5["sender"], st5["receiver"], noise_p)
                    sb5, _ = eval_acc(st5["sender"], r_orig, noise_p)
                    rb5, _ = eval_acc(s_orig, st5["receiver"], noise_p)
                    s_ret = run_single_side_return(
                        "sender", st5["sender"], r_orig, st5["receiver"],
                        dir_seed + 510000, f"p2-S-{d}", cfg, 2000, p2_cps, mode="continue", keep_snapshots_at=[1000, 2000]
                    )
                    r_ret = run_single_side_return(
                        "receiver", st5["receiver"], s_orig, st5["sender"],
                        dir_seed + 520000, f"p2-R-{d}", cfg, 2000, p2_cps, mode="continue", keep_snapshots_at=[1000, 2000]
                    )
                    cont_ctrl = run_continue_new_control(
                        arm, st5["sender"], st5["receiver"], r_orig, s_orig,
                        dir_seed + 530000, f"p2-cont-{d}", cfg, [0, 1000, 2000, 4000], init_episodes=5000,
                        recent_rewards=st5["recentBatchRewards"],
                    )
                    # Evaluate 3 read-only switch-back combos at BOTH 1k+1k and 2k+2k!
                    sw_combos = {}
                    for tag_k, ep_k in (("1k_each", 1000), ("2k_each", 2000)):
                        sp_k = s_ret["_snapshots"][ep_k]
                        rp_k = r_ret["_snapshots"][ep_k]
                        b_s, b_g = eval_acc(sp_k, rp_k, noise_p)
                        so_s, so_g = eval_acc(sp_k, st5["receiver"], noise_p)
                        ro_s, ro_g = eval_acc(st5["sender"], rp_k, noise_p)
                        s_old_k, _ = eval_acc(sp_k, r_orig, noise_p)
                        r_old_k, _ = eval_acc(s_orig, rp_k, noise_p)
                        sw_combos[tag_k] = {
                            "senderReturnSoft": s_old_k,
                            "receiverReturnSoft": r_old_k,
                            "meanReturnSoft": 0.5 * (s_old_k + r_old_k),
                            "worstSideReturnSoft": min(s_old_k, r_old_k),
                            "switchBackBothSoft": b_s,
                            "switchBackBothGreedy": b_g,
                            "switchBackSenderOnlySoft": so_s,
                            "switchBackReceiverOnlySoft": ro_s,
                        }
                    s_ret.pop("_snapshots", None); s_ret.pop("_finalPolicy", None)
                    r_ret.pop("_snapshots", None); r_ret.pop("_finalPolicy", None)
                    p2_res[arm] = {
                        "at5k": {"N": n5, "S": sb5, "R": rb5, "M": 0.5 * (sb5 + rb5), "W": min(sb5, rb5)},
                        "senderReturnCurve": s_ret["checkpoints"],
                        "receiverReturnCurve": r_ret["checkpoints"],
                        "budgetMatchedSummary": sw_combos,
                        "continueNewControl": cont_ctrl,
                    }

                dir_out[d] = {"dirSeed": dir_seed, "part1_returnProbe": p1_res, "part2_bilateralReturn": p2_res}
            else:
                # Part 3: 3-cycle repeated switching (runs/028)
                p3_cfg = cfg_doc["part3_threeCycleSwitch"]
                p3_arms_out = {}
                for arm_lbl in cyc_arms:
                    base_a = "UL_S" if arm_lbl == "UL_S_reshrink" else ("P50" if arm_lbl == "BACKUP_REF" else arm_lbl)
                    st5 = train_to_5k_state(base_a, s_init, r_init, dir_seed, d, cfg, effective["initialNewEpisodes"])
                    p3_arms_out[arm_lbl] = run_three_cycle_arm(
                        arm_lbl, st5["sender"], st5["receiver"], s_init, r_init, s_orig, r_orig,
                        dir_seed, d, cfg,
                        cycles=int(p3_cfg["cycles"]),
                        ret_per_role=int(p3_cfg["returnPerRoleEpisodes"]),
                        new_seg=int(p3_cfg["newSegmentEpisodes"]),
                    )
                dir_out[d] = {"dirSeed": dir_seed, "threeCycle": p3_arms_out}

        elapsed = time.perf_counter() - t0
        store["records"][key] = {
            "studyId": effective["studyId"],
            "pairIndex": idx,
            "seedA": sA,
            "seedB": sB,
            "pretrainCross": pre_cross,
            "directions": dir_out,
            "elapsedSeconds": round(elapsed, 4),
        }
        store["updatedAt"] = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
        atomic_write_json(rp, store)
        newly_run += 1
        print(f"[{effective['studyId']}] pair={idx:02d} ({sA}/{sB}) done ({elapsed:.2f}s)")
        if STOP_FILE.exists():
            print(f"[STOP] STOP_REQUESTED after pair {idx}. newly_run={newly_run}, skipped={skipped}, total={len(store['records'])}")
            return 0

    print(f"[DONE] {effective['studyId']} run_dir={run_dir} | newly_run={newly_run}, skipped={skipped}, total={len(store['records'])}/{effective['numSeedPairs']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
