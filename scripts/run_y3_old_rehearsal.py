"""
SignalLab v0.7.0 Y3 (Exploratory): 5% & 10% Frozen Old-Partner Rehearsal Exploration (`runs/031`, `51001/52001`, n=20).

Pre-registered falsifiable hypothesis (Y3):
  Replacing 5% (250/5,000 ep = 5 S-old + 5 R-old batches) or 10% (500/5,000 ep = 10 S-old + 10 R-old batches)
  of a fixed 5,000-episode P50 budget with frozen old-partner rehearsal improves worst-side retention (W) over
  zero-old-access controls (equal-total 5,000 ep & equal-new 4,750/4,500 ep), and interleaved rehearsal preserves
  higher new-partner accuracy (N) than end-concentrated rehearsal.

MANDATORY DISCLOSURE:
  Requires retained access to frozen original partners (128 floats/dir + partner identity routing).
  Strictly exploratory; NEVER competes directly against zero-old-access main study methods.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import signallab_py as slp
import run_validation as rv
from run_v070_study import atomic_write_json, atomic_write_pretty_json, lf_sha256
from verify_q50_block1_independent import diff_lists, mean_ci_t19

STOP_FILE = ROOT / "STOP_REQUESTED"
SCHEMA_Y3 = "signallab-v070-y3-rehearsal-v1"
ARMS_Y3 = [
    "P50_ctrl_5000",
    "P50_ctrl_4750",
    "P50_ctrl_4500",
    "P50_reh5_interleaved",
    "P50_reh5_end",
    "P50_reh10_interleaved",
    "P50_reh10_end",
]


def eval_nw(s_pol: dict, r_pol: dict, r_orig: dict, s_orig: dict) -> dict:
    S = slp.softmax_matrix(s_pol["logits"])
    R = slp.softmax_matrix(r_pol["logits"])
    Ro = slp.softmax_matrix(r_orig["logits"])
    So = slp.softmax_matrix(s_orig["logits"])
    n = slp.compute_analytical_accuracy(S, R, 0.0)
    sb = slp.compute_analytical_accuracy(S, Ro, 0.0)
    rb = slp.compute_analytical_accuracy(So, R, 0.0)
    return {
        "N": n,
        "S": sb,
        "R": rb,
        "M": 0.5 * (sb + rb),
        "W": min(sb, rb),
        "N_greedy": slp.compute_greedy_accuracy(S, R, 0.0),
        "W_greedy": min(slp.compute_greedy_accuracy(S, Ro, 0.0), slp.compute_greedy_accuracy(So, R, 0.0)),
    }


def make_schedule(arm: str) -> List[str]:
    """Return exact sequence of batch types ('N'=new, 'S'=sender-old, 'R'=receiver-old)."""
    if arm == "P50_ctrl_5000":
        return ["N"] * 200
    if arm == "P50_ctrl_4750":
        return ["N"] * 190
    if arm == "P50_ctrl_4500":
        return ["N"] * 180
    if arm == "P50_reh5_interleaved":
        seq = []
        for k in range(10):
            seq.extend(["N"] * 19)
            seq.append("S" if k % 2 == 0 else "R")
        return seq  # 190 N + 5 S + 5 R = 200 batches (5,000 ep)
    if arm == "P50_reh5_end":
        return ["N"] * 190 + ["S"] * 5 + ["R"] * 5
    if arm == "P50_reh10_interleaved":
        seq = []
        for k in range(20):
            seq.extend(["N"] * 9)
            seq.append("S" if k % 2 == 0 else "R")
        return seq  # 180 N + 10 S + 10 R = 200 batches (5,000 ep)
    if arm == "P50_reh10_end":
        return ["N"] * 180 + ["S"] * 10 + ["R"] * 10
    raise ValueError(arm)


def run_rehearsal_arm(
    arm: str,
    s_init: dict,
    r_init: dict,
    r_orig: dict,
    s_orig: dict,
    dir_seed: int,
    direction: str,
    cfg: dict,
) -> dict:
    seq = make_schedule(arm)
    pair_new = slp.create_readapt_state(s_init, r_init, dir_seed, direction, rng_tag=f"y3-{direction}")
    # Apply P50 one-shot shrink before step 1
    for row in pair_new["sender"]["logits"]:
        for j in range(len(row)):
            row[j] *= 0.50
    for row in pair_new["receiver"]["logits"]:
        for j in range(len(row)):
            row[j] *= 0.50

    # Dedicated rehearsal pair harnesses sharing the live sender/receiver logit objects (old partners strictly frozen!)
    r_orig_fp = slp.single_policy_fingerprint(r_orig)
    s_orig_fp = slp.single_policy_fingerprint(s_orig)
    pair_s_old = slp.create_readapt_state(pair_new["sender"], r_orig, dir_seed + 810000, "rehS", rng_tag=f"y3-S-{direction}")
    pair_r_old = slp.create_readapt_state(s_orig, pair_new["receiver"], dir_seed + 820000, "rehR", rng_tag=f"y3-R-{direction}")
    # Bind live policies directly so updates accumulate on the SAME agent weights!
    pair_s_old["sender"] = pair_new["sender"]
    pair_r_old["receiver"] = pair_new["receiver"]

    n_cnt = s_cnt = r_cnt = 0
    for kind in seq:
        if kind == "N":
            slp.train_batch_selective_instrumented(pair_new, cfg, update_sender=True, update_receiver=True)
            n_cnt += 1
        elif kind == "S":
            slp.train_batch_selective_instrumented(pair_s_old, cfg, update_sender=True, update_receiver=False)
            s_cnt += 1
        elif kind == "R":
            slp.train_batch_selective_instrumented(pair_r_old, cfg, update_sender=False, update_receiver=True)
            r_cnt += 1

    assert slp.single_policy_fingerprint(pair_s_old["receiver"]) == r_orig_fp
    assert slp.single_policy_fingerprint(pair_r_old["sender"]) == s_orig_fp
    metrics = eval_nw(pair_new["sender"], pair_new["receiver"], r_orig, s_orig)
    return {
        "arm": arm,
        "newBatches": n_cnt,
        "senderOldBatches": s_cnt,
        "receiverOldBatches": r_cnt,
        "totalEpisodes": (n_cnt + s_cnt + r_cnt) * int(cfg["batchSize"]),
        "usesFrozenOldPartners": (s_cnt + r_cnt) > 0,
        "extraAccessStorageFloats": 128 if (s_cnt + r_cnt) > 0 else 0,
        "metrics": metrics,
    }


def summarize_y3(store: dict) -> dict:
    rows = sorted(store["records"].values(), key=lambda r: r["pairIndex"])
    assert len(rows) == 20
    raw = {}
    by_arm = {}
    for arm in ARMS_Y3:
        s = {k: [] for k in ("N", "M", "S", "R", "W")}
        any_le, pair_le, dirs_le = 0, 0, 0
        for r in rows:
            ab = r["directions"]["AB"][arm]["metrics"]
            ba = r["directions"]["BA"][arm]["metrics"]
            any_le += int(min(ab["W"], ba["W"]) <= 0.125)
            pair_le += int(0.5 * (ab["W"] + ba["W"]) <= 0.125)
            dirs_le += int(ab["W"] <= 0.125) + int(ba["W"] <= 0.125)
            for k in ("N", "M", "S", "R", "W"):
                s[k].append(0.5 * (ab[k] + ba[k]))
        raw[arm] = s
        sample_meta = rows[0]["directions"]["AB"][arm]
        by_arm[arm] = {
            "totalEpisodes": sample_meta["totalEpisodes"],
            "newBatches": sample_meta["newBatches"],
            "oldBatches": sample_meta["senderOldBatches"] + sample_meta["receiverOldBatches"],
            "usesFrozenOldPartners": sample_meta["usesFrozenOldPartners"],
            "extraAccessStorageFloats": sample_meta["extraAccessStorageFloats"],
            **{k: mean_ci_t19(s[k]) for k in ("N", "M", "S", "R", "W")},
            "pairMeanWLeChanceOf20": pair_le,
            "anyDirWLeChanceOf20": any_le,
            "totalDirsWLeChanceOf40": dirs_le,
        }

    contrasts = {
        "reh5_interleaved_minus_ctrl5000": {k: mean_ci_t19(diff_lists(raw["P50_reh5_interleaved"][k], raw["P50_ctrl_5000"][k])) for k in ("N", "M", "W")},
        "reh5_interleaved_minus_ctrl4750": {k: mean_ci_t19(diff_lists(raw["P50_reh5_interleaved"][k], raw["P50_ctrl_4750"][k])) for k in ("N", "M", "W")},
        "reh5_interleaved_minus_end": {k: mean_ci_t19(diff_lists(raw["P50_reh5_interleaved"][k], raw["P50_reh5_end"][k])) for k in ("N", "M", "W")},
        "reh10_interleaved_minus_ctrl5000": {k: mean_ci_t19(diff_lists(raw["P50_reh10_interleaved"][k], raw["P50_ctrl_5000"][k])) for k in ("N", "M", "W")},
        "reh10_interleaved_minus_ctrl4500": {k: mean_ci_t19(diff_lists(raw["P50_reh10_interleaved"][k], raw["P50_ctrl_4500"][k])) for k in ("N", "M", "W")},
        "reh10_interleaved_minus_end": {k: mean_ci_t19(diff_lists(raw["P50_reh10_interleaved"][k], raw["P50_reh10_end"][k])) for k in ("N", "M", "W")},
    }
    return {
        "schemaVersion": "y3-old-rehearsal-summary-v1",
        "exploratory": True,
        "extraAccessDisclosure": "Rehearsal arms access frozen original partners (128 floats/dir + partner identity routing); NOT directly comparable to zero-old-access main study methods.",
        "sourceRun": "runs/031",
        "byArm": by_arm,
        "contrasts": contrasts,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Y3 5% & 10% Frozen Old-Partner Rehearsal Exploration")
    ap.add_argument("--run-dir", default=str(ROOT / "runs" / "031"))
    ap.add_argument("--out", default=str(ROOT / "reports" / "y3_old_rehearsal.json"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--minutes", type=float, default=2.8)
    ap.add_argument("--max-pairs", type=int, default=0)
    args = ap.parse_args()

    effective = {
        "studyId": "y3_old_rehearsal",
        "algoVersion": "py-ref-v1",
        "K": 8, "noiseP": 0.0, "numSeedPairs": 20,
        "baseSeedA": 51001, "baseSeedB": 52001, "seedStep": 10,
        "pretrainEpisodes": 15000, "arms": ARMS_Y3,
    }
    plan_hash = rv.canonical_hash(effective)
    manifest = {
        "schemaVersion": SCHEMA_Y3,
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
        old_m = json.loads(mp.read_text(encoding="utf-8"))
        if old_m["planHash"] != plan_hash or old_m["coreLfSha256"] != manifest["coreLfSha256"]:
            print("[ERROR] Y3 manifest mismatch", file=sys.stderr)
            return 2
        store = json.loads(rp.read_text(encoding="utf-8"))
    else:
        run_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_pretty_json(mp, manifest)
        store = {"schemaVersion": SCHEMA_Y3, "planHash": plan_hash, "effectiveSpec": effective, "records": {}}
        atomic_write_json(rp, store)

    cfg = slp.merge_config({"K": 8, "noiseP": 0.0, "algoVersion": "py-ref-v1"})
    deadline = time.monotonic() + max(0.2, args.minutes) * 60.0
    newly_run, skipped = 0, 0

    for idx in range(20):
        sA = 51001 + idx * 10
        sB = 52001 + idx * 10
        key = f"y3|{plan_hash[:12]}|pair{idx:02d}|s{sA}_{sB}"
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
                si, ri, ro, so, ds = tA["sender"], tB["receiver"], tA["receiver"], tB["sender"], sA * 31 + sB
            else:
                si, ri, ro, so, ds = tB["sender"], tA["receiver"], tB["receiver"], tA["sender"], sB * 31 + sA
            dirs_out[d] = {arm: run_rehearsal_arm(arm, si, ri, ro, so, ds, d, cfg) for arm in ARMS_Y3}
        store["records"][key] = {
            "pairIndex": idx, "seedA": sA, "seedB": sB, "directions": dirs_out,
            "elapsedSeconds": round(time.perf_counter() - t0, 4),
        }
        atomic_write_json(rp, store)
        newly_run += 1
        print(f"[y3_rehearsal] pair={idx:02d} ({sA}/{sB}) done ({store['records'][key]['elapsedSeconds']:.2f}s)")

    if len(store["records"]) == 20:
        summary = summarize_y3(store)
        op = Path(args.out)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print("=== Y3 Old-Partner Rehearsal Summary ===")
        for a, st_a in summary["byArm"].items():
            print(f"  {a:22s}: N={st_a['N']['mean']*100:5.2f}% M={st_a['M']['mean']*100:5.2f}% W={st_a['W']['mean']*100:5.2f}% dirs<=12.5={st_a['totalDirsWLeChanceOf40']}/40")
        print(f"[WRITE] {op}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
