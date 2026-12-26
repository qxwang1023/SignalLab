"""
SignalLab v0.7.0 Exploratory Y13c: Multi-Regime Stress Test of Confirmed Challenger P50_NORM_1000_LR10 (runs/044).

Tests whether P50_NORM_1000_LR10's dominance over P50 (confirmed at n=40 in Y13b runs/043) generalizes across:
1. Three-cycle repeated switching (old <-> new x 3, K=8, p=0.0)
2. Noisy channel (K=8, p=0.2, ceiling=80%)
3. Capacity bottleneck (K=4, p=0.0, ceiling=50%)
Fresh non-overlapping seed block: baseSeedA=80001, baseSeedB=81001, step=10, n=20 pairs (40 dirs).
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

ARMS = ["UL_S", "P50", "P50_NORM_1000_LR10"]


def atomic_write_json(path: Path, data: Any, pretty: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        if pretty:
            json.dump(data, f, ensure_ascii=False, indent=2)
        else:
            json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    for attempt in range(15):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 14:
                raise
            time.sleep(0.05 * (attempt + 1))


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


def set_centered_frob_norm(pol: Dict[str, Any], target_norm: float) -> None:
    cur = centered_frob_norm(pol["logits"])
    if cur <= 1e-12:
        return
    s = target_norm / cur
    for i, row in enumerate(pol["logits"]):
        m = sum(row) / len(row)
        pol["logits"][i] = [(x - m) * s for x in row]


def eval_sr(s_pol: Dict[str, Any], r_pol: Dict[str, Any], noise_p: float) -> Tuple[float, float]:
    sm = slp.softmax_matrix(s_pol["logits"])
    rm = slp.softmax_matrix(r_pol["logits"])
    return slp.compute_analytical_accuracy(sm, rm, noise_p), slp.compute_greedy_accuracy(sm, rm, noise_p)


def mean_ci_t19(vals: List[float]) -> Dict[str, Any]:
    n = len(vals)
    m = st.mean(vals)
    sd = st.stdev(vals) if n > 1 else 0.0
    half = T_CRIT_19 * sd / math.sqrt(n) if n == 20 else 1.96 * sd / math.sqrt(max(1, n))
    return {"n": n, "mean": m, "sd": sd, "halfCi95": half, "ci95Low": m - half, "ci95High": m + half, "posCount": sum(v > 0 for v in vals)}


def run_single_hop(arm: str, s_init, r_init, r_orig, s_orig, dseed: int, tag: str, base_cfg: Dict[str, Any]) -> Dict[str, Any]:
    sp, rp = clone_pol(s_init), clone_pol(r_init)
    lr = 10.0 if arm == "P50_NORM_1000_LR10" else 8.0
    if arm == "UL_S":
        scale_pol(sp, ONE_SHOT_FULL_ALPHA)
        upd_s, upd_r = True, False
    else:
        scale_pol(sp, 0.50); scale_pol(rp, 0.50)
        upd_s, upd_r = True, True
    s_n0, r_n0 = centered_frob_norm(sp["logits"]), centered_frob_norm(rp["logits"])
    cfg_a = slp.merge_config({**base_cfg, "lr": lr})
    noise_p = float(cfg_a["noiseP"])
    pair = slp.create_readapt_state(sp, rp, dseed, tag, rng_tag=tag)
    while int(pair["episodes"]) < 5000:
        slp.train_batch_selective_instrumented(pair, cfg_a, update_sender=upd_s, update_receiver=upd_r)
        if arm == "P50_NORM_1000_LR10" and int(pair["episodes"]) <= 1000:
            set_centered_frob_norm(pair["sender"], s_n0)
            set_centered_frob_norm(pair["receiver"], r_n0)
    ns, ng = eval_sr(pair["sender"], pair["receiver"], noise_p)
    sa, _ = eval_sr(pair["sender"], r_orig, noise_p)
    ra, _ = eval_sr(s_orig, pair["receiver"], noise_p)
    return {"pair": pair, "N": float(ns), "N_greedy": float(ng), "S": float(sa), "R": float(ra), "W": min(float(sa), float(ra))}


def run_3cycle(arm: str, s_5k, r_5k, s_orig, r_orig, dseed: int, d: str, base_cfg: Dict[str, Any]) -> Dict[str, Any]:
    lr = 10.0 if arm == "P50_NORM_1000_LR10" else 8.0
    upd_r = arm != "UL_S"
    cfg_a = slp.merge_config({**base_cfg, "lr": lr})
    bsz = int(cfg_a["batchSize"])
    s_act, r_act = clone_pol(s_5k), clone_pol(r_5k)
    worst_n, worst_w = 1.0, 1.0
    end_ns, end_ws, sws = [], [], []
    for c in range(1, 4):
        s_st, _ = eval_sr(s_act, r_orig, 0.0)
        r_st, _ = eval_sr(s_orig, r_act, 0.0)
        w_st = min(s_st, r_st)

        ps = slp.create_readapt_state(clone_pol(s_act), r_orig, dseed + 600000 + c * 100 + 1, "y13cRetS", rng_tag=f"y13c-c{c}-S-{d}")
        for _ in range(1000 // bsz):
            slp.train_batch_selective_instrumented(ps, cfg_a, update_sender=True, update_receiver=False)
        s_ret = clone_pol(ps["sender"])

        if upd_r:
            pr = slp.create_readapt_state(s_orig, clone_pol(r_act), dseed + 600000 + c * 100 + 2, "y13cRetR", rng_tag=f"y13c-c{c}-R-{d}")
            for _ in range(1000 // bsz):
                slp.train_batch_selective_instrumented(pr, cfg_a, update_sender=False, update_receiver=True)
            r_ret = clone_pol(pr["receiver"])
        else:
            r_ret = clone_pol(r_act)

        s_ed, _ = eval_sr(s_ret, r_orig, 0.0)
        r_ed, _ = eval_sr(s_orig, r_ret, 0.0)
        w_ed = min(s_ed, r_ed)
        sw, _ = eval_sr(s_ret, r_ret, 0.0)

        pn = slp.create_readapt_state(clone_pol(s_ret), clone_pol(r_ret), dseed + 600000 + c * 100 + 3, "y13cNew", rng_tag=f"y13c-c{c}-N-{d}")
        for _ in range(2000 // bsz):
            slp.train_batch_selective_instrumented(pn, cfg_a, update_sender=True, update_receiver=upd_r)
        s_next, r_next = clone_pol(pn["sender"]), clone_pol(pn["receiver"])
        n_ed, _ = eval_sr(s_next, r_next, 0.0)
        sa_n, _ = eval_sr(s_next, r_orig, 0.0)
        ra_n, _ = eval_sr(s_orig, r_next, 0.0)
        w_af = min(sa_n, ra_n)

        worst_n = min(worst_n, sw, n_ed)
        worst_w = min(worst_w, w_st, w_ed, w_af)
        end_ns.append(n_ed); end_ws.append(w_ed); sws.append(sw)
        s_act, r_act = s_next, r_next
    return {"meanEndN": st.mean(end_ns), "meanEndOldW": st.mean(end_ws), "meanSwInstant": st.mean(sws), "worstN": worst_n, "worstOldW": worst_w}


def main() -> int:
    ap = argparse.ArgumentParser(description="SignalLab Y13c Multi-Regime Stress Test of P50_NORM_1000_LR10")
    ap.add_argument("--run-dir", default="runs/044")
    ap.add_argument("--out", default="reports/y13c_stress_test.json")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--minutes", type=float, default=2.3)
    args = ap.parse_args()

    study_id = "v070_y13c_stress_test"
    effective = {"studyId": study_id, "algoVersion": "py-ref-v1", "numSeedPairs": 20, "baseSeedA": 80001, "baseSeedB": 81001, "seedStep": 10, "arms": ARMS}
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
        manifest = {"schemaVersion": "signallab-y13c-v1", "createdAt": now, "studyId": study_id, "planHash": plan_hash, "effectiveSpec": effective}
        from study_archive import file_digest
        manifest["coreLfSha256"] = file_digest(ROOT / "scripts/signallab_py.py")
        manifest["runnerLfSha256"] = file_digest(Path(__file__))
        atomic_write_json(mp, manifest, pretty=True)
        store = {"schemaVersion": "signallab-y13c-v1", "studyId": study_id, "planHash": plan_hash, "createdAt": now, "updatedAt": now, "effectiveSpec": effective, "records": {}}
        atomic_write_json(rp, store)

    cfg_k8p0 = slp.merge_config({"K": 8, "noiseP": 0.0, "algoVersion": "py-ref-v1"})
    cfg_k8p2 = slp.merge_config({"K": 8, "noiseP": 0.2, "algoVersion": "py-ref-v1"})
    cfg_k4p0 = slp.merge_config({"K": 4, "noiseP": 0.0, "algoVersion": "py-ref-v1"})

    deadline = time.monotonic() + max(0.2, args.minutes) * 60.0
    for idx in range(20):
        sA, sB = 80001 + idx * 10, 81001 + idx * 10
        key = f"{study_id}|{plan_hash[:12]}|pair{idx:02d}|s{sA}_{sB}"
        if args.resume and key in store["records"]:
            continue
        if STOP_FILE.exists() or time.monotonic() >= deadline:
            print(f"[STOP] total={len(store['records'])}/20")
            return 0
        t0 = time.perf_counter()

        # 1) K=8, p=0 -> 5k + 3-cycle switching
        ta0, tb0 = slp.create_pair_state(sA, "A", cfg_k8p0), slp.create_pair_state(sB, "B", cfg_k8p0)
        slp.train_pair_to_episodes(ta0, 15000, cfg_k8p0); slp.train_pair_to_episodes(tb0, 15000, cfg_k8p0)
        # 2) K=8, p=0.2 -> 5k
        ta2, tb2 = slp.create_pair_state(sA, "A", cfg_k8p2), slp.create_pair_state(sB, "B", cfg_k8p2)
        slp.train_pair_to_episodes(ta2, 15000, cfg_k8p2); slp.train_pair_to_episodes(tb2, 15000, cfg_k8p2)
        # 3) K=4, p=0 -> 5k
        ta4, tb4 = slp.create_pair_state(sA, "A", cfg_k4p0), slp.create_pair_state(sB, "B", cfg_k4p0)
        slp.train_pair_to_episodes(ta4, 15000, cfg_k4p0); slp.train_pair_to_episodes(tb4, 15000, cfg_k4p0)

        rec = {"threeCycle_k8p0": {}, "noise02_k8": {}, "cap_k4p0": {}}
        for d in ("AB", "BA"):
            dseed = (sA * 31 + sB) if d == "AB" else (sB * 31 + sA)
            rec["threeCycle_k8p0"][d] = {}
            rec["noise02_k8"][d] = {}
            rec["cap_k4p0"][d] = {}
            for a in ARMS:
                # 3-cycle
                s_i, r_i, r_o, s_o = (ta0["sender"], tb0["receiver"], ta0["receiver"], tb0["sender"]) if d == "AB" else (tb0["sender"], ta0["receiver"], tb0["receiver"], ta0["sender"])
                h0 = run_single_hop(a, s_i, r_i, r_o, s_o, dseed, f"y13c-0-{a}-{d}", cfg_k8p0)
                c3 = run_3cycle(a, h0["pair"]["sender"], h0["pair"]["receiver"], s_o, r_o, dseed, d, cfg_k8p0)
                rec["threeCycle_k8p0"][d][a] = {"at5k_N": h0["N"], "at5k_W": h0["W"], **c3}
                # p=0.2
                s_i, r_i, r_o, s_o = (ta2["sender"], tb2["receiver"], ta2["receiver"], tb2["sender"]) if d == "AB" else (tb2["sender"], ta2["receiver"], tb2["receiver"], ta2["sender"])
                h2 = run_single_hop(a, s_i, r_i, r_o, s_o, dseed, f"y13c-2-{a}-{d}", cfg_k8p2)
                rec["noise02_k8"][d][a] = {k: h2[k] for k in ("N", "N_greedy", "S", "R", "W")}
                # K=4
                s_i, r_i, r_o, s_o = (ta4["sender"], tb4["receiver"], ta4["receiver"], tb4["sender"]) if d == "AB" else (tb4["sender"], ta4["receiver"], tb4["receiver"], ta4["sender"])
                h4 = run_single_hop(a, s_i, r_i, r_o, s_o, dseed, f"y13c-4-{a}-{d}", cfg_k4p0)
                rec["cap_k4p0"][d][a] = {k: h4[k] for k in ("N", "N_greedy", "S", "R", "W")}

        elapsed = time.perf_counter() - t0
        store["records"][key] = {"pairIndex": idx, "seedA": sA, "seedB": sB, "stress": rec, "elapsedSeconds": round(elapsed, 4)}
        store["updatedAt"] = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
        atomic_write_json(rp, store)
        print(f"[{study_id}] pair={idx:02d}/20 ({sA}/{sB}) done ({elapsed:.2f}s)")

    if len(store["records"]) == 20:
        rows = sorted(store["records"].values(), key=lambda r: r["pairIndex"])
        summary = {"schemaVersion": "y13c-stress-v1", "sourceRun": "runs/044", "seedRange": "80001/81001 (n=20)"}

        # 3-cycle summary
        c3_out = {}
        for a in ARMS:
            c3_out[a] = {
                fld: mean_ci_t19([0.5 * (r["stress"]["threeCycle_k8p0"]["AB"][a][fld] + r["stress"]["threeCycle_k8p0"]["BA"][a][fld]) for r in rows])
                for fld in ("at5k_N", "at5k_W", "meanEndN", "meanEndOldW", "meanSwInstant", "worstN", "worstOldW")
            }
        c3_diff = {
            fld: mean_ci_t19([
                0.5 * (r["stress"]["threeCycle_k8p0"]["AB"]["P50_NORM_1000_LR10"][fld] + r["stress"]["threeCycle_k8p0"]["BA"]["P50_NORM_1000_LR10"][fld])
                - 0.5 * (r["stress"]["threeCycle_k8p0"]["AB"]["P50"][fld] + r["stress"]["threeCycle_k8p0"]["BA"]["P50"][fld])
                for r in rows
            ])
            for fld in ("meanEndN", "meanEndOldW", "meanSwInstant", "worstN", "worstOldW")
        }
        summary["threeCycle_k8p0"] = {"byArm": c3_out, "cand_minus_P50": c3_diff}

        for rkey, ceil_v in (("noise02_k8", 0.80), ("cap_k4p0", 0.50)):
            ro = {}
            for a in ARMS:
                dirs_le = sum(
                    int(r["stress"][rkey]["AB"][a]["W"] <= 0.125 + 1e-12) + int(r["stress"][rkey]["BA"][a]["W"] <= 0.125 + 1e-12)
                    for r in rows
                )
                ro[a] = {
                    "N": mean_ci_t19([0.5 * (r["stress"][rkey]["AB"][a]["N"] + r["stress"][rkey]["BA"][a]["N"]) for r in rows]),
                    "W": mean_ci_t19([0.5 * (r["stress"][rkey]["AB"][a]["W"] + r["stress"][rkey]["BA"][a]["W"]) for r in rows]),
                    "dirsLe125Of40": dirs_le,
                }
            rd = {
                fld: mean_ci_t19([
                    0.5 * (r["stress"][rkey]["AB"]["P50_NORM_1000_LR10"][fld] + r["stress"][rkey]["BA"]["P50_NORM_1000_LR10"][fld])
                    - 0.5 * (r["stress"][rkey]["AB"]["P50"][fld] + r["stress"][rkey]["BA"]["P50"][fld])
                    for r in rows
                ])
                for fld in ("N", "W")
            }
            summary[rkey] = {"ceiling": ceil_v, "byArm": ro, "cand_minus_P50": rd}

        atomic_write_json(Path(args.out), summary, pretty=True)
        print("=== Y13c Multi-Regime Stress Test of P50_NORM_1000_LR10 (80001/81001, n=20) ===")
        print("-- 1) 3-Cycle Repeated Switching (K=8, p=0) --")
        for a in ARMS:
            x = c3_out[a]
            print(f"  {a:20s}: endN={x['meanEndN']['mean']*100:5.2f}% endOldW={x['meanEndOldW']['mean']*100:5.2f}% swInst={x['meanSwInstant']['mean']*100:5.2f}% worstN={x['worstN']['mean']*100:5.2f}% worstOldW={x['worstOldW']['mean']*100:5.2f}%")
        print(f"  Cand - P50: endN={c3_diff['meanEndN']['mean']*100:+.2f}pp | endOldW={c3_diff['meanEndOldW']['mean']*100:+.2f}pp[{c3_diff['meanEndOldW']['ci95Low']*100:+.2f},{c3_diff['meanEndOldW']['ci95High']*100:+.2f}] | worstOldW={c3_diff['worstOldW']['mean']*100:+.2f}pp[{c3_diff['worstOldW']['ci95Low']*100:+.2f},{c3_diff['worstOldW']['ci95High']*100:+.2f}]")
        for rkey, lbl in (("noise02_k8", "2) Noise K=8, p=0.2 (ceil=80%)"), ("cap_k4p0", "3) Bottleneck K=4, p=0 (ceil=50%)")):
            print(f"-- {lbl} --")
            for a in ARMS:
                x = summary[rkey]["byArm"][a]
                print(f"  {a:20s}: N={x['N']['mean']*100:5.2f}% W={x['W']['mean']*100:5.2f}% dirs<=12.5={x['dirsLe125Of40']:2d}/40")
            d = summary[rkey]["cand_minus_P50"]
            print(f"  Cand - P50: N={d['N']['mean']*100:+.2f}pp[{d['N']['ci95Low']*100:+.2f},{d['N']['ci95High']*100:+.2f}] | W={d['W']['mean']*100:+.2f}pp[{d['W']['ci95Low']*100:+.2f},{d['W']['ci95High']*100:+.2f}]")
        print(f"[WRITE] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
