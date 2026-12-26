"""
SignalLab v0.7.0 Y4 (Exploratory): Switch-Length, Anneal-Clock & Baseline Sensitivity + Read-Only Zero-Perturbation Audit
(`runs/032`, fresh disjoint seeds `53001/54001`, n=20, K=8, p=0).

Crosses 2x2 return conditions on UL_S (`continue`, `reshrink`, `fresh`) & P50 sender return at an alternate
pre-registered return length (`1,500` ep, checkpoints `[0, 50, 200, 500, 1000, 1500]`):
  - `clk_reset__base_reset`: anneal clock reset to 0, baseline reset to 0.125 (Block IV default)
  - `clk_cont__base_reset`: anneal clock continued from 5,000, baseline reset to 0.125
  - `clk_reset__base_cont`: anneal clock reset to 0, baseline continued from 5k reward window
  - `clk_cont__base_cont`: anneal clock continued from 5,000, baseline continued from 5k reward window
Also runs a strict zero-perturbation audit proving intermediate read-only evaluations change next-step weights/RNG by exact 0.0!
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import signallab_py as slp
import run_validation as rv
from study_archive import read_resume
from run_v070_block4_return_switch import clone_policy, eval_acc, make_fresh_policy, scale_policy_inplace, train_to_5k_state
from run_v070_study import ONE_SHOT_FULL_ALPHA, atomic_write_json, atomic_write_pretty_json, lf_sha256
from verify_q50_block1_independent import diff_lists, mean_ci_t19

STOP_FILE = ROOT / "STOP_REQUESTED"
SCHEMA_Y4 = "signallab-v070-y4-sensitivity-v1"
CROSS_CONDITIONS = [
    ("clk_reset__base_reset", 0, False),
    ("clk_cont__base_reset", 5000, False),
    ("clk_reset__base_cont", 0, True),
    ("clk_cont__base_cont", 5000, True),
]
CPS_Y4 = [0, 50, 200, 500, 1000, 1500]


def run_return_variant(
    active_s: dict,
    r_orig: dict,
    r_new: dict,
    recent_rewards_5k: list[float],
    mode: str,
    init_clk_ep: int,
    keep_base: bool,
    rng_seed: int,
    fresh_seed: int,
    cfg: dict,
) -> dict:
    bsz = int(cfg["batchSize"])
    if mode == "continue":
        s_pol = clone_policy(active_s)
    elif mode == "reshrink":
        s_pol = clone_policy(active_s)
        scale_policy_inplace(s_pol, ONE_SHOT_FULL_ALPHA)
    elif mode == "fresh":
        s_pol = make_fresh_policy("sender", 8, slp.PRNG(fresh_seed), cfg["initScale"], active_s["id"])
    else:
        raise ValueError(mode)

    pair = slp.create_readapt_state(s_pol, r_orig, rng_seed, "y4Ret", rng_tag="y4-ret")
    pair["episodes"] = init_clk_ep
    pair["batches"] = init_clk_ep // bsz
    if keep_base:
        pair["recentBatchRewards"] = list(recent_rewards_5k)

    rec = {}
    done = 0
    for ep_t in CPS_Y4:
        while done < ep_t:
            slp.train_batch_selective_instrumented(pair, cfg, update_sender=True, update_receiver=False)
            done += bsz
        old_s, _ = eval_acc(pair["sender"], r_orig, 0.0)
        sb_s, _ = eval_acc(pair["sender"], r_new, 0.0)
        rec[str(ep_t)] = {"oldSoft": old_s, "switchBackNewSoft": sb_s}

    auc500 = (
        0.5 * (rec["0"]["oldSoft"] + rec["50"]["oldSoft"]) * 50.0
        + 0.5 * (rec["50"]["oldSoft"] + rec["200"]["oldSoft"]) * 150.0
        + 0.5 * (rec["200"]["oldSoft"] + rec["500"]["oldSoft"]) * 300.0
    ) / 500.0
    return {"checkpoints": rec, "aucFirst500": auc500, "end1500": rec["1500"]["oldSoft"], "switchBack1500": rec["1500"]["switchBackNewSoft"]}


def check_readonly_zero_perturbation(s_pol: dict, r_orig: dict, r_new: dict, cfg: dict) -> dict:
    """Prove read-only evaluation after every batch changes next training trajectory by exact 0.0!"""
    p_a = slp.create_readapt_state(s_pol, r_orig, 991234, "zp", rng_tag="y4-zp")
    p_b = slp.create_readapt_state(s_pol, r_orig, 991234, "zp", rng_tag="y4-zp")
    for _ in range(20):
        slp.train_batch_selective_instrumented(p_a, cfg, update_sender=True, update_receiver=False)
        _ = eval_acc(p_a["sender"], r_orig, 0.0)
        _ = eval_acc(p_a["sender"], r_new, 0.0)
        slp.train_batch_selective_instrumented(p_b, cfg, update_sender=True, update_receiver=False)
    same_s = p_a["sender"]["logits"] == p_b["sender"]["logits"]
    same_r = p_a["receiver"]["logits"] == p_b["receiver"]["logits"]
    same_rng = p_a["trainRng"].get_state() == p_b["trainRng"].get_state()
    assert same_s and same_r and same_rng, "Read-only eval perturbed subsequent training!"
    return {"passed": True, "exactLogitsAndRngIdentical": True}


def summarize_y4(store: dict) -> dict:
    rows = sorted(store["records"].values(), key=lambda r: r["pairIndex"])
    assert len(rows) == 20
    by_cond = {}
    for cname, _, _ in CROSS_CONDITIONS:
        res_c = {}
        raw_auc = {}
        raw_end = {}
        for key_m in ("UL_S__continue", "UL_S__reshrink", "UL_S__fresh", "P50__continue"):
            aucs, ends, sbs = [], [], []
            for r in rows:
                ab = r["directions"]["AB"][cname][key_m]
                ba = r["directions"]["BA"][cname][key_m]
                aucs.append(0.5 * (ab["aucFirst500"] + ba["aucFirst500"]))
                ends.append(0.5 * (ab["end1500"] + ba["end1500"]))
                sbs.append(0.5 * (ab["switchBack1500"] + ba["switchBack1500"]))
            raw_auc[key_m] = aucs
            raw_end[key_m] = ends
            res_c[key_m] = {"aucFirst500": mean_ci_t19(aucs), "end1500": mean_ci_t19(ends), "switchBack1500": mean_ci_t19(sbs)}
        res_c["UL_S_reshrink_minus_fresh"] = {
            "aucFirst500": mean_ci_t19(diff_lists(raw_auc["UL_S__reshrink"], raw_auc["UL_S__fresh"])),
            "end1500": mean_ci_t19(diff_lists(raw_end["UL_S__reshrink"], raw_end["UL_S__fresh"])),
        }
        by_cond[cname] = res_c
    return {
        "schemaVersion": "y4-switch-sensitivity-summary-v1",
        "exploratory": True,
        "sourceRun": "runs/032",
        "returnLengthEpisodes": 1500,
        "readOnlyZeroPerturbationAudit": store["readOnlyZeroPerturbationAudit"],
        "byCrossCondition": by_cond,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Y4 Switch-Length, Anneal-Clock & Baseline Sensitivity")
    ap.add_argument("--run-dir", default=str(ROOT / "runs" / "032"))
    ap.add_argument("--out", default=str(ROOT / "reports" / "y4_switch_sensitivity.json"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--minutes", type=float, default=2.8)
    ap.add_argument("--max-pairs", type=int, default=0)
    args = ap.parse_args()

    effective = {
        "studyId": "y4_switch_sensitivity",
        "algoVersion": "py-ref-v1",
        "K": 8, "noiseP": 0.0, "numSeedPairs": 20,
        "baseSeedA": 53001, "baseSeedB": 54001, "seedStep": 10,
        "pretrainEpisodes": 15000, "initialNewEpisodes": 5000, "returnEpisodes": 1500,
    }
    plan_hash = rv.canonical_hash(effective)
    manifest = {
        "schemaVersion": SCHEMA_Y4,
        "createdAt": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "studyId": effective["studyId"],
        "planHash": plan_hash,
        "coreLfSha256": lf_sha256(ROOT / "scripts" / "signallab_py.py"),
        "runnerLfSha256": lf_sha256(Path(__file__).resolve()),
        "effectiveSpec": effective,
    }
    run_dir = Path(args.run_dir)
    mp, rp = run_dir / "run_manifest.json", run_dir / "results.json"
    if run_dir.exists() and any(run_dir.iterdir()):
        if not args.resume:
            print(f"[ERROR] {run_dir} non-empty; pass --resume", file=sys.stderr)
            return 2
        try:
            store = read_resume(run_dir, plan_hash, __file__)
        except (KeyError, TypeError, ValueError) as exc:
            print(f"[ERROR] Cannot resume {run_dir}: {exc}", file=sys.stderr)
            return 2
    else:
        run_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_pretty_json(mp, manifest)
        store = {"schemaVersion": SCHEMA_Y4, "planHash": plan_hash, "effectiveSpec": effective, "records": {}}
        atomic_write_json(rp, store)

    cfg = slp.merge_config({"K": 8, "noiseP": 0.0, "algoVersion": "py-ref-v1"})
    deadline = time.monotonic() + max(0.2, args.minutes) * 60.0
    newly_run, skipped = 0, 0

    for idx in range(20):
        sA, sB = 53001 + idx * 10, 54001 + idx * 10
        key = f"y4|{plan_hash[:12]}|pair{idx:02d}|s{sA}_{sB}"
        if args.resume and key in store["records"]:
            skipped += 1
            continue
        if STOP_FILE.exists() or (args.max_pairs > 0 and newly_run >= args.max_pairs) or time.monotonic() >= deadline:
            print(f"[STOP/BATCH] newly_run={newly_run}, skipped={skipped}, total={len(store['records'])}/20")
            return 0
        t0 = time.perf_counter()
        tA = slp.create_pair_state(sA, "A", cfg)
        tB = slp.create_pair_state(sB, "B", cfg)
        slp.train_pair_to_episodes(tA, 15000, cfg)
        slp.train_pair_to_episodes(tB, 15000, cfg)
        dirs_out = {}
        for d in ("AB", "BA"):
            if d == "AB":
                si, ri, ro, ds = tA["sender"], tB["receiver"], tA["receiver"], sA * 31 + sB
            else:
                si, ri, ro, ds = tB["sender"], tA["receiver"], tB["receiver"], sB * 31 + sA
            st_uls = train_to_5k_state("UL_S", si, ri, ds, d, cfg, 5000)
            st_p50 = train_to_5k_state("P50", si, ri, ds, d, cfg, 5000)
            if idx == 0 and d == "AB":
                store["readOnlyZeroPerturbationAudit"] = check_readonly_zero_perturbation(st_uls["sender"], ro, st_uls["receiver"], cfg)
            c_map = {}
            for cname, clk_ep, keep_b in CROSS_CONDITIONS:
                c_map[cname] = {
                    "UL_S__continue": run_return_variant(st_uls["sender"], ro, st_uls["receiver"], st_uls["recentBatchRewards"], "continue", clk_ep, keep_b, ds + 910000, ds ^ 0x771133, cfg),
                    "UL_S__reshrink": run_return_variant(st_uls["sender"], ro, st_uls["receiver"], st_uls["recentBatchRewards"], "reshrink", clk_ep, keep_b, ds + 910000, ds ^ 0x771133, cfg),
                    "UL_S__fresh": run_return_variant(st_uls["sender"], ro, st_uls["receiver"], st_uls["recentBatchRewards"], "fresh", clk_ep, keep_b, ds + 910000, ds ^ 0x771133, cfg),
                    "P50__continue": run_return_variant(st_p50["sender"], ro, st_p50["receiver"], st_p50["recentBatchRewards"], "continue", clk_ep, keep_b, ds + 910000, ds ^ 0x771133, cfg),
                }
            dirs_out[d] = c_map
        store["records"][key] = {"pairIndex": idx, "seedA": sA, "seedB": sB, "directions": dirs_out, "elapsedSeconds": round(time.perf_counter() - t0, 4)}
        atomic_write_json(rp, store)
        newly_run += 1
        print(f"[y4_sensitivity] pair={idx:02d} ({sA}/{sB}) done ({store['records'][key]['elapsedSeconds']:.2f}s)")

    if len(store["records"]) == 20:
        summary = summarize_y4(store)
        op = Path(args.out)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print("=== Y4 Switch-Length, Clock & Baseline Sensitivity ===")
        for cname, obj in summary["byCrossCondition"].items():
            rf = obj["UL_S_reshrink_minus_fresh"]
            print(
                f"  {cname:22s}: UL_S cont={obj['UL_S__continue']['end1500']['mean']*100:5.2f}% "
                f"resh={obj['UL_S__reshrink']['end1500']['mean']*100:5.2f}% fr={obj['UL_S__fresh']['end1500']['mean']*100:5.2f}% "
                f"(resh-fr AUC={rf['aucFirst500']['mean']*100:+.2f}pp, 1.5k={rf['end1500']['mean']*100:+.2f}pp) "
                f"| P50 cont={obj['P50__continue']['end1500']['mean']*100:5.2f}%"
            )
        print(f"[WRITE] {op}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
