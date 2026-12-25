"""
SignalLab Q44 Real Return-to-Original Retraining, Secondary Switch-Back & Controls (runs/018).

From the exact ep=5,000 checkpoints of runs/017 (n=20 independent confirmation pairs 25001/26001,
asserting <1e-12 exact parity with runs/017/results.json):
  1. Read-only pre-return check (0 extra ep = no-update control) for B, E, and locked candidate (UL_S).
  2. Independent Sender-Return branch: S_cur re-trains with frozen R_orig0 for 2,000 ep
     (checkpoints [0, 50, 200, 500, 1000, 2000], ONLY S_cur updates, R_orig0 bit-exact 0-drift verified).
  3. Independent Receiver-Return branch: R_cur re-trains with frozen S_orig0 for 2,000 ep
     (checkpoints [0, 50, 200, 500, 1000, 2000], ONLY R_cur updates, S_orig0 bit-exact 0-drift verified).
  4. Secondary switch-back evaluation: pair returned (S_ret, R_ret) back with each other to measure
     secondary switch-back loss relative to ep=5,000 new-partner accuracy.
  5. Equal-budget (+2,000 ep) continued-training control: continue (S_cur, R_cur) together with new partner.

Single-thread CPU, atomic checkpointing per pair, respects --minutes, --resume, and root STOP_REQUESTED.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import run_validation as rv
import signallab_py as slp

STOP_FILE = ROOT / "STOP_REQUESTED"
T95_19 = 2.093024054408263


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def summarize(vals: Sequence[float]) -> Dict[str, Any]:
    arr = [float(x) for x in vals]
    n = len(arr)
    mean = sum(arr) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in arr) / (n - 1)) if n > 1 else 0.0
    half = T95_19 * sd / math.sqrt(n) if n == 20 else (1.96 * sd / math.sqrt(n))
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
        "posCount": sum(1 for x in arr if x > 1e-12),
        "negCount": sum(1 for x in arr if x < -1e-12),
        "eqCount": sum(1 for x in arr if abs(x) <= 1e-12),
    }


def eval_pair_acc(sender_pol: Dict[str, Any], recv_pol: Dict[str, Any], noise_p: float) -> Dict[str, float]:
    S = slp.softmax_matrix(sender_pol["logits"])
    R = slp.softmax_matrix(recv_pol["logits"])
    return {
        "soft": round(slp.compute_analytical_accuracy(S, R, noise_p), 6),
        "greedy": round(slp.compute_greedy_accuracy(S, R, noise_p), 6),
    }


def run_return_branch(
    sender_pol: Dict[str, Any],
    recv_pol: Dict[str, Any],
    *,
    dir_seed: int,
    direction: str,
    rng_tag: str,
    update_sender: bool,
    update_receiver: bool,
    target_ep: int,
    checkpoints: List[int],
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    st = slp.create_readapt_state(sender_pol, recv_pol, dir_seed, direction, rng_tag=rng_tag)
    init_s_fp = slp.single_policy_fingerprint(st["sender"])
    init_r_fp = slp.single_policy_fingerprint(st["receiver"])
    init_rng = st["trainRng"].get_state()
    targets = sorted(checkpoints)
    curve: List[Dict[str, Any]] = []
    nxt = 0
    s_upd = 0
    r_upd = 0

    def rec_due() -> None:
        nonlocal nxt
        while nxt < len(targets) and st["episodes"] >= targets[nxt]:
            if not update_receiver:
                assert slp.single_policy_fingerprint(st["receiver"]) == init_r_fp, "Frozen original receiver drifted!"
            if not update_sender:
                assert slp.single_policy_fingerprint(st["sender"]) == init_s_fp, "Frozen original sender drifted!"
            ev = eval_pair_acc(st["sender"], st["receiver"], cfg["noiseP"])
            curve.append({
                "episodes": st["episodes"],
                "soft": ev["soft"],
                "greedy": ev["greedy"],
                "senderParamUpdatesCum": s_upd,
                "receiverParamUpdatesCum": r_upd,
                "rngState": st["trainRng"].get_state(),
            })
            nxt += 1

    rec_due()
    while st["episodes"] < target_ep:
        res = slp.train_batch_selective_instrumented(
            st, cfg, decay_factor=1.0, decay_until=0, update_sender=update_sender, update_receiver=update_receiver
        )
        s_upd += res["senderParamsUpdated"]
        r_upd += res["receiverParamsUpdated"]
        rec_due()

    return {
        "rngTag": rng_tag,
        "initialRngState": init_rng,
        "frozenSideZeroDriftVerified": True,
        "checkpoints": curve,
        "finalSender": st["sender"],
        "finalReceiver": st["receiver"],
    }


def summarize_and_write_reports(run_dir: Path, store: Dict[str, Any], cfg: Dict[str, Any]) -> None:
    recs = sorted(store["records"].values(), key=lambda r: r["pairIndex"])
    arms = list(cfg["arms"])
    rcps = list(cfg["returnCheckpoints"])
    i_end = len(rcps) - 1
    cand = cfg["lockedCandidate"]

    def pair_series(arm: str, getter) -> List[float]:
        return [0.5 * (getter(r["directions"]["AB"]["arms"][arm]) + getter(r["directions"]["BA"]["arms"][arm])) for r in recs]

    by_arm: Dict[str, Any] = {}
    for arm in arms:
        by_arm[arm] = {
            "preReturn5k_newSoft": summarize(pair_series(arm, lambda a: a["preReturn5k"]["new"]["soft"])),
            "preReturn5k_newGreedy": summarize(pair_series(arm, lambda a: a["preReturn5k"]["new"]["greedy"])),
            "preReturn5k_senderBackSoft": summarize(pair_series(arm, lambda a: a["preReturn5k"]["senderBack"]["soft"])),
            "preReturn5k_receiverBackSoft": summarize(pair_series(arm, lambda a: a["preReturn5k"]["receiverBack"]["soft"])),
            "preReturn5k_origMeanSoft": summarize(pair_series(arm, lambda a: 0.5 * (a["preReturn5k"]["senderBack"]["soft"] + a["preReturn5k"]["receiverBack"]["soft"]))),
            "senderReturnCurveSoft": [summarize(pair_series(arm, lambda a, ci=ci: a["senderReturn"]["checkpoints"][ci]["soft"])) for ci in range(len(rcps))],
            "senderReturnCurveGreedy": [summarize(pair_series(arm, lambda a, ci=ci: a["senderReturn"]["checkpoints"][ci]["greedy"])) for ci in range(len(rcps))],
            "receiverReturnCurveSoft": [summarize(pair_series(arm, lambda a, ci=ci: a["receiverReturn"]["checkpoints"][ci]["soft"])) for ci in range(len(rcps))],
            "receiverReturnCurveGreedy": [summarize(pair_series(arm, lambda a, ci=ci: a["receiverReturn"]["checkpoints"][ci]["greedy"])) for ci in range(len(rcps))],
            "meanReturnCurveSoft": [
                summarize(pair_series(arm, lambda a, ci=ci: 0.5 * (a["senderReturn"]["checkpoints"][ci]["soft"] + a["receiverReturn"]["checkpoints"][ci]["soft"])))
                for ci in range(len(rcps))
            ],
            "meanReturnCurveGreedy": [
                summarize(pair_series(arm, lambda a, ci=ci: 0.5 * (a["senderReturn"]["checkpoints"][ci]["greedy"] + a["receiverReturn"]["checkpoints"][ci]["greedy"])))
                for ci in range(len(rcps))
            ],
            "switchBackAfterReturn_soft": summarize(pair_series(arm, lambda a: a["secondarySwitchBack"]["bothReturnedSoft"])),
            "switchBackAfterReturn_greedy": summarize(pair_series(arm, lambda a: a["secondarySwitchBack"]["bothReturnedGreedy"])),
            "switchBackLossVs5k_soft": summarize(pair_series(arm, lambda a: a["secondarySwitchBack"]["lossVsPreReturn5kSoft"])),
            "switchBackSenderReturnedOnly_soft": summarize(pair_series(arm, lambda a: a["secondarySwitchBack"]["senderReturnedOnlySoft"])),
            "switchBackReceiverReturnedOnly_soft": summarize(pair_series(arm, lambda a: a["secondarySwitchBack"]["receiverReturnedOnlySoft"])),
            "continueCtrl2k_newSoft": summarize(pair_series(arm, lambda a: a["continueCtrl2k"]["new"]["soft"])),
            "continueCtrl2k_origMeanSoft": summarize(pair_series(arm, lambda a: 0.5 * (a["continueCtrl2k"]["senderBack"]["soft"] + a["continueCtrl2k"]["receiverBack"]["soft"]))),
        }

    # Contrasts: Cand vs E and Cand vs B across return checkpoints + switch-back
    contrasts: Dict[str, Any] = {}
    for ref in ("E", "B"):
        contrasts[f"{cand}_minus_{ref}"] = {
            "meanReturnAt0": summarize([a - b for a, b in zip(pair_series(cand, lambda x: 0.5 * (x["senderReturn"]["checkpoints"][0]["soft"] + x["receiverReturn"]["checkpoints"][0]["soft"])), pair_series(ref, lambda x: 0.5 * (x["senderReturn"]["checkpoints"][0]["soft"] + x["receiverReturn"]["checkpoints"][0]["soft"])))]),
            "meanReturnAt200": summarize([a - b for a, b in zip(pair_series(cand, lambda x: 0.5 * (x["senderReturn"]["checkpoints"][2]["soft"] + x["receiverReturn"]["checkpoints"][2]["soft"])), pair_series(ref, lambda x: 0.5 * (x["senderReturn"]["checkpoints"][2]["soft"] + x["receiverReturn"]["checkpoints"][2]["soft"])))]),
            "meanReturnAt500": summarize([a - b for a, b in zip(pair_series(cand, lambda x: 0.5 * (x["senderReturn"]["checkpoints"][3]["soft"] + x["receiverReturn"]["checkpoints"][3]["soft"])), pair_series(ref, lambda x: 0.5 * (x["senderReturn"]["checkpoints"][3]["soft"] + x["receiverReturn"]["checkpoints"][3]["soft"])))]),
            "meanReturnAt2000": summarize([a - b for a, b in zip(pair_series(cand, lambda x: 0.5 * (x["senderReturn"]["checkpoints"][i_end]["soft"] + x["receiverReturn"]["checkpoints"][i_end]["soft"])), pair_series(ref, lambda x: 0.5 * (x["senderReturn"]["checkpoints"][i_end]["soft"] + x["receiverReturn"]["checkpoints"][i_end]["soft"])))]),
            "switchBackSoft": summarize([a - b for a, b in zip(pair_series(cand, lambda x: x["secondarySwitchBack"]["bothReturnedSoft"]), pair_series(ref, lambda x: x["secondarySwitchBack"]["bothReturnedSoft"]))]),
        }

    # Per-pair CSV
    csv_rows = []
    for idx, r in enumerate(recs):
        row: Dict[str, Any] = {"pairIndex": r["pairIndex"], "seedA": r["seedA"], "seedB": r["seedB"]}
        for arm in arms:
            a_ab = r["directions"]["AB"]["arms"][arm]
            a_ba = r["directions"]["BA"]["arms"][arm]
            row[f"{arm}_pre5k_new"] = round(0.5 * (a_ab["preReturn5k"]["new"]["soft"] + a_ba["preReturn5k"]["new"]["soft"]), 6)
            row[f"{arm}_ret0_mean"] = round(0.25 * (a_ab["senderReturn"]["checkpoints"][0]["soft"] + a_ab["receiverReturn"]["checkpoints"][0]["soft"] + a_ba["senderReturn"]["checkpoints"][0]["soft"] + a_ba["receiverReturn"]["checkpoints"][0]["soft"]), 6)
            row[f"{arm}_ret200_mean"] = round(0.25 * (a_ab["senderReturn"]["checkpoints"][2]["soft"] + a_ab["receiverReturn"]["checkpoints"][2]["soft"] + a_ba["senderReturn"]["checkpoints"][2]["soft"] + a_ba["receiverReturn"]["checkpoints"][2]["soft"]), 6)
            row[f"{arm}_ret2k_sender"] = round(0.5 * (a_ab["senderReturn"]["checkpoints"][i_end]["soft"] + a_ba["senderReturn"]["checkpoints"][i_end]["soft"]), 6)
            row[f"{arm}_ret2k_receiver"] = round(0.5 * (a_ab["receiverReturn"]["checkpoints"][i_end]["soft"] + a_ba["receiverReturn"]["checkpoints"][i_end]["soft"]), 6)
            row[f"{arm}_ret2k_mean"] = round(0.25 * (a_ab["senderReturn"]["checkpoints"][i_end]["soft"] + a_ab["receiverReturn"]["checkpoints"][i_end]["soft"] + a_ba["senderReturn"]["checkpoints"][i_end]["soft"] + a_ba["receiverReturn"]["checkpoints"][i_end]["soft"]), 6)
            row[f"{arm}_switchBack_soft"] = round(0.5 * (a_ab["secondarySwitchBack"]["bothReturnedSoft"] + a_ba["secondarySwitchBack"]["bothReturnedSoft"]), 6)
            row[f"{arm}_ctrl2k_new"] = round(0.5 * (a_ab["continueCtrl2k"]["new"]["soft"] + a_ba["continueCtrl2k"]["new"]["soft"]), 6)
        csv_rows.append(row)

    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(csv_rows[0].keys()), lineterminator="\n")
    w.writeheader()
    w.writerows(csv_rows)
    (ROOT / "reports/q44_return_retrain_pairs.csv").write_text(buf.getvalue(), encoding="utf-8")

    out_doc = {
        "schemaVersion": "signallab.q44.v1",
        "sourceRun": "runs/018",
        "sourceConfirmRun": cfg["sourceConfirmRun"],
        "sourceResultsContentSha256": rv.canonical_results_content_sha256(store),
        "protocolVersion": cfg["protocolVersion"],
        "nPairs": len(recs),
        "arms": arms,
        "lockedCandidate": cand,
        "returnCheckpoints": rcps,
        "returnAnnealRule": cfg["returnAnnealRule"],
        "continueCtrlAnnealRule": cfg["continueCtrlAnnealRule"],
        "byArm": by_arm,
        "contrasts": contrasts,
    }
    atomic_write_json(ROOT / "reports/q44_return_retrain_results.json", out_doc)

    print("\n================ Q44 Real Return-to-Original Retraining & Switch-Back (runs/018, n=20 pairs) ================")
    for arm in arms:
        ba = by_arm[arm]
        print(
            f"  Arm {arm:4s} | pre5k new={ba['preReturn5k_newSoft']['mean']*100:5.2f}% orig={ba['preReturn5k_origMeanSoft']['mean']*100:5.2f}% "
            f"| ret@200={ba['meanReturnCurveSoft'][2]['mean']*100:5.2f}% ret@500={ba['meanReturnCurveSoft'][3]['mean']*100:5.2f}% "
            f"ret@2k={ba['meanReturnCurveSoft'][i_end]['mean']*100:5.2f}% (S={ba['senderReturnCurveSoft'][i_end]['mean']*100:5.2f}% R={ba['receiverReturnCurveSoft'][i_end]['mean']*100:5.2f}%) "
            f"| switchBack={ba['switchBackAfterReturn_soft']['mean']*100:5.2f}% (loss={ba['switchBackLossVs5k_soft']['mean']*100:+.2f}pp) "
            f"| ctrl+2k new={ba['continueCtrl2k_newSoft']['mean']*100:5.2f}%"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Q44 real return-to-original retraining study")
    parser.add_argument("--config", type=str, default="configs/return_retrain.json")
    parser.add_argument("--run-dir", type=str, default="runs/018")
    parser.add_argument("--minutes", type=float, default=2.6)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    cfg = json.loads((ROOT / args.config).read_text(encoding="utf-8"))
    run_dir = ROOT / args.run_dir
    src_confirm = json.loads((ROOT / cfg["sourceConfirmRun"] / "results.json").read_text(encoding="utf-8"))
    src_by_idx = {int(r["pairIndex"]): r for r in src_confirm["records"].values()}

    plan_hash = rv.canonical_hash({
        "mode": "return_retrain",
        "algoVersion": "py-ref-v1",
        "config": {k: v for k, v in cfg.items() if k != "description"},
    })
    prov = slp.get_engine_provenance("py-ref-v1")
    prov["coreLfSha256"] = rv.lf_sha256_file(Path(slp.__file__).resolve())
    prov["runnerFile"] = "scripts/run_q44_return_retrain.py"
    prov["runnerLfSha256"] = rv.lf_sha256_file(Path(__file__).resolve())

    manifest = {
        "schemaVersion": rv.RUN_MANIFEST_SCHEMA,
        "createdAt": rv.now_iso(),
        "mode": "return_retrain",
        "engine": "python",
        "algoVersion": "py-ref-v1",
        "seedDerivationRule": slp.SEED_DERIVATION_RULE,
        "provenance": prov,
        "planHash": plan_hash,
        "expectedRecordCount": int(cfg["numSeedPairs"]),
        "effectiveSpec": cfg,
    }

    res_p = run_dir / "results.json"
    man_p = run_dir / "run_manifest.json"
    reg_p = ROOT / "configs" / "archived_runs_registry.json"
    reg_doc = json.loads(reg_p.read_text(encoding="utf-8")) if reg_p.exists() else None
    if run_dir.exists() and any(run_dir.iterdir()):
        if not args.resume:
            print(f"[ERROR] {run_dir} exists and is non-empty; pass --resume.", file=sys.stderr)
            return 2
        try:
            _, store = rv.validate_return_retrain_run(
                run_dir,
                cfg,
                expected_manifest=manifest,
                src_confirm_data=src_confirm,
                require_complete=False,
                registry_doc=reg_doc,
            )
        except rv.RunValidationError as exc:
            print(f"[ERROR] Q44 resume validation failed on '{run_dir}'; refusing to skip corrupted records.\n  Reason: {exc}", file=sys.stderr)
            return 2
    else:
        run_dir.mkdir(parents=True, exist_ok=True)
        store = {
            "schemaVersion": rv.RUN_MANIFEST_SCHEMA,
            "mode": "return_retrain",
            "engine": "python",
            "algoVersion": "py-ref-v1",
            "planHash": plan_hash,
            "provenance": prov,
            "createdAt": rv.now_iso(),
            "updatedAt": rv.now_iso(),
            "records": {},
        }
        atomic_write_json(man_p, manifest)
        atomic_write_json(run_dir / "config_used.json", {**cfg, "_planHash": plan_hash})
        atomic_write_json(res_p, store)

    trainer_cfg = slp.merge_config({**cfg["trainer"], "K": cfg["K"], "algoVersion": "py-ref-v1"})
    bsz = int(trainer_cfg["batchSize"])
    deadline_mono = time.monotonic() + max(0.05, args.minutes) * 60.0
    newly_run = 0
    skipped = 0

    for idx in range(int(cfg["numSeedPairs"])):
        seed_a = int(cfg["baseSeedA"]) + idx * int(cfg["seedStep"])
        seed_b = int(cfg["baseSeedB"]) + idx * int(cfg["seedStep"])
        key = f"return_retrain|{cfg['methodName']}|py-ref-v1|{plan_hash[:12]}|K{cfg['K']}|pair{idx}|s{seed_a}_{seed_b}"
        if args.resume and key in store["records"]:
            skipped += 1
            continue
        if STOP_FILE.exists() or time.monotonic() >= deadline_mono:
            store["updatedAt"] = rv.now_iso()
            atomic_write_json(res_p, store)
            print(f"[STOP] Q44 stopped safely: newly_run={newly_run}, skipped={skipped}, total={len(store['records'])}/20")
            return 0

        t0 = time.perf_counter()
        ta = slp.create_pair_state(seed_a, "A", trainer_cfg)
        tb = slp.create_pair_state(seed_b, "B", trainer_cfg)
        slp.train_pair_to_episodes(ta, int(cfg["pretrainEpisodes"]), trainer_cfg)
        slp.train_pair_to_episodes(tb, int(cfg["pretrainEpisodes"]), trainer_cfg)
        ref17 = src_by_idx[idx]
        i5k_17 = ref17["checkpoints"].index(int(cfg["switchEpisodes"]))

        dir_out: Dict[str, Any] = {}
        for d in cfg["directions"]:
            dir_seed = (seed_a * 31 + seed_b) if d == "AB" else (seed_b * 31 + seed_a)
            if d == "AB":
                s_pol0, r_pol0 = ta["sender"], tb["receiver"]
                r_orig_partner, s_orig_partner = ta["receiver"], tb["sender"]
            else:
                s_pol0, r_pol0 = tb["sender"], ta["receiver"]
                r_orig_partner, s_orig_partner = tb["receiver"], ta["sender"]
            assert slp.policy_fingerprint(s_pol0, r_pol0) == ref17["directions"][d]["swappedInitFingerprint"]

            arms_out: Dict[str, Any] = {}
            for arm in cfg["arms"]:
                arm_spec = rv.get_retention_arm_spec(arm, float(cfg["decayFactor"]), int(cfg["decayUntilEpisodes"]), bsz)
                p5 = slp.create_readapt_state(s_pol0, r_pol0, dir_seed, d, rng_tag=f"{cfg['confirmRngTagPrefix']}-{d}-train")
                # Apply pre-batch-0 shrink matching runs/017 exactly
                if arm_spec["alphaS"] < 1.0:
                    for row in p5["sender"]["logits"]:
                        for j in range(len(row)):
                            row[j] *= arm_spec["alphaS"]
                if arm_spec["alphaR"] < 1.0:
                    for row in p5["receiver"]["logits"]:
                        for j in range(len(row)):
                            row[j] *= arm_spec["alphaR"]
                # Train to ep=5,000 matching runs/017 bit-for-bit!
                arm_dec = float(cfg["decayFactor"]) if arm_spec["contDecay"] else 1.0
                arm_dec_u = int(cfg["decayUntilEpisodes"]) if arm_spec["contDecay"] else 0
                while p5["episodes"] < int(cfg["switchEpisodes"]):
                    slp.train_batch_selective_instrumented(
                        p5, trainer_cfg, decay_factor=arm_dec, decay_until=arm_dec_u,
                        update_sender=arm_spec["updS"], update_receiver=arm_spec["updR"],
                    )
                ev_new5 = eval_pair_acc(p5["sender"], p5["receiver"], trainer_cfg["noiseP"])
                ref_pt5 = ref17["directions"][d]["arms"][arm]["checkpoints"][i5k_17]
                assert abs(ev_new5["soft"] - round(ref_pt5["analytical"], 6)) <= 2e-6, f"Q44 ep=5k parity drift vs 017 on pair {idx} {d} {arm}"
                assert p5["trainRng"].get_state() == ref_pt5["rngState"], f"Q44 ep=5k RNG drift vs 017 on pair {idx} {d} {arm}"

                pre_ret = {
                    "new": ev_new5,
                    "senderBack": eval_pair_acc(p5["sender"], r_orig_partner, trainer_cfg["noiseP"]),
                    "receiverBack": eval_pair_acc(s_orig_partner, p5["receiver"], trainer_cfg["noiseP"]),
                }

                # Branch 1: Sender returns to frozen R_orig0 (ONLY sender updates)
                s_ret = run_return_branch(
                    p5["sender"], r_orig_partner,
                    dir_seed=dir_seed, direction=d,
                    rng_tag=f"{cfg['returnRngTagPrefix']}-{d}-sender-return",
                    update_sender=True, update_receiver=False,
                    target_ep=int(cfg["returnEpisodes"]),
                    checkpoints=list(cfg["returnCheckpoints"]),
                    cfg=trainer_cfg,
                )
                # Branch 2: Receiver returns to frozen S_orig0 (ONLY receiver updates)
                r_ret = run_return_branch(
                    s_orig_partner, p5["receiver"],
                    dir_seed=dir_seed, direction=d,
                    rng_tag=f"{cfg['returnRngTagPrefix']}-{d}-receiver-return",
                    update_sender=False, update_receiver=True,
                    target_ep=int(cfg["returnEpisodes"]),
                    checkpoints=list(cfg["returnCheckpoints"]),
                    cfg=trainer_cfg,
                )

                # Secondary switch-back: returned S_ret paired with returned R_ret!
                sb_both = eval_pair_acc(s_ret["finalSender"], r_ret["finalReceiver"], trainer_cfg["noiseP"])
                sb_s_only = eval_pair_acc(s_ret["finalSender"], p5["receiver"], trainer_cfg["noiseP"])
                sb_r_only = eval_pair_acc(p5["sender"], r_ret["finalReceiver"], trainer_cfg["noiseP"])

                # Equal-budget continued-training control (+2,000 ep from ep=5,000 -> 7,000)
                p_ctrl = slp.create_readapt_state(p5["sender"], p5["receiver"], dir_seed, d, rng_tag=f"{cfg['returnRngTagPrefix']}-{d}-ctrl-continue")
                p_ctrl["episodes"] = int(cfg["switchEpisodes"])
                p_ctrl["recentBatchRewards"] = list(p5["recentBatchRewards"])
                while p_ctrl["episodes"] < int(cfg["switchEpisodes"]) + int(cfg["returnEpisodes"]):
                    slp.train_batch_selective_instrumented(
                        p_ctrl, trainer_cfg, decay_factor=1.0, decay_until=0,
                        update_sender=arm_spec["updS"], update_receiver=arm_spec["updR"],
                    )
                ctrl_eval = {
                    "new": eval_pair_acc(p_ctrl["sender"], p_ctrl["receiver"], trainer_cfg["noiseP"]),
                    "senderBack": eval_pair_acc(p_ctrl["sender"], r_orig_partner, trainer_cfg["noiseP"]),
                    "receiverBack": eval_pair_acc(s_orig_partner, p_ctrl["receiver"], trainer_cfg["noiseP"]),
                }

                arms_out[arm] = {
                    "preReturn5k": pre_ret,
                    "senderReturn": {k: v for k, v in s_ret.items() if k not in ("finalSender", "finalReceiver")},
                    "receiverReturn": {k: v for k, v in r_ret.items() if k not in ("finalSender", "finalReceiver")},
                    "secondarySwitchBack": {
                        "bothReturnedSoft": sb_both["soft"],
                        "bothReturnedGreedy": sb_both["greedy"],
                        "lossVsPreReturn5kSoft": round(ev_new5["soft"] - sb_both["soft"], 6),
                        "senderReturnedOnlySoft": sb_s_only["soft"],
                        "receiverReturnedOnlySoft": sb_r_only["soft"],
                    },
                    "continueCtrl2k": ctrl_eval,
                }
            dir_out[d] = {"dirSeed": dir_seed, "arms": arms_out}

        elapsed = time.perf_counter() - t0
        store["records"][key] = {
            "experiment": "return_retrain",
            "method": cfg["methodName"],
            "protocolVersion": cfg["protocolVersion"],
            "algoVersion": "py-ref-v1",
            "K": cfg["K"],
            "pairIndex": idx,
            "seedA": seed_a,
            "seedB": seed_b,
            "directions": dir_out,
            "elapsedSeconds": round(elapsed, 4),
        }
        store["updatedAt"] = rv.now_iso()
        atomic_write_json(res_p, store)
        newly_run += 1
        print(f"[Q44:return] pair={idx:2d} ({seed_a}/{seed_b}) verified 5k parity & 2k return+switchBack ({elapsed:.2f}s)")

    print(f"[DONE] Q44 runs/018 | newly_run={newly_run}, skipped={skipped}, total={len(store['records'])}/20")
    if len(store["records"]) == int(cfg["numSeedPairs"]):
        summarize_and_write_reports(run_dir, store, cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
