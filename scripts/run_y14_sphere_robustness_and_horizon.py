"""
SignalLab v0.7.0 Exploratory Y14: Sphere-Norm Robustness Plateau, 15k Long-Horizon, Bilateral Return & 3-Team Chain (runs/045).

Addresses all four peer-review stress questions on our Y13b confirmed discovery (P50_NORM_1000_LR10):
1. Part A (Clamp-Window Plateau + 15k Long-Horizon, 82001/83001, n=20 pairs):
   Tests T_clamp in {400, 800, 1000, 1200, 1600} at lr=10 vs UL_S, P50, P50_LR10 at BOTH ep=5,000 and ep=15,000.
   Checks whether T_clamp=1000 sits on a broad flat robustness plateau and holds its W lift to 15k without late drift!
2. Part B (Budget-Matched Bilateral Return 1k+1k & 2k+2k, 82001/83001, n=20 pairs):
   Compares P50 vs P50_NORM_1000_LR10 returning to frozen original partners (sender + receiver return & switch-back).
3. Part C (3-Team Continual Chain A -> B -> C, 82001/83001/84001, n=20 triples):
   Compares P50_HOP2_RAW vs P50_HOP2_NORM_MATCH vs P50_HOP2_NORM_MATCH_SPHERE1000_LR10!

Fresh non-overlapping seed triple block: baseSeedA=82001, baseSeedB=83001, baseSeedC=84001, step=10, n=20.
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

PART_A_ARMS = [
    "UL_S",
    "P50",
    "P50_LR10",
    "NORM_400_LR10",
    "NORM_800_LR10",
    "NORM_1000_LR10",
    "NORM_1200_LR10",
    "NORM_1600_LR10",
]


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


def eval_sr(s_pol: Dict[str, Any], r_pol: Dict[str, Any]) -> Tuple[float, float]:
    sm = slp.softmax_matrix(s_pol["logits"])
    rm = slp.softmax_matrix(r_pol["logits"])
    return slp.compute_analytical_accuracy(sm, rm, 0.0), slp.compute_greedy_accuracy(sm, rm, 0.0)


def mean_ci_t19(vals: List[float]) -> Dict[str, Any]:
    n = len(vals)
    m = st.mean(vals)
    sd = st.stdev(vals) if n > 1 else 0.0
    half = T_CRIT_19 * sd / math.sqrt(n) if n == 20 else 1.96 * sd / math.sqrt(max(1, n))
    return {"n": n, "mean": m, "sd": sd, "halfCi95": half, "ci95Low": m - half, "ci95High": m + half, "posCount": sum(v > 0 for v in vals)}


def run_part_a_arm(arm: str, s_init, r_init, r_orig, s_orig, dseed: int, d: str, base_cfg: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any] | None]:
    sp, rp = clone_pol(s_init), clone_pol(r_init)
    lr = 10.0 if "LR10" in arm else 8.0
    clamp_until = 0
    if arm.startswith("NORM_"):
        clamp_until = int(arm.split("_")[1])
    if arm == "UL_S":
        scale_pol(sp, ONE_SHOT_FULL_ALPHA)
        upd_s, upd_r = True, False
    else:
        scale_pol(sp, 0.50); scale_pol(rp, 0.50)
        upd_s, upd_r = True, True
    s_n0, r_n0 = centered_frob_norm(sp["logits"]), centered_frob_norm(rp["logits"])
    cfg_a = slp.merge_config({**base_cfg, "lr": lr})
    pair = slp.create_readapt_state(sp, rp, dseed, f"y14a-{arm}", rng_tag=f"y14a-{d}")

    st5_snap = None
    out_cps = {}
    while int(pair["episodes"]) < 15000:
        slp.train_batch_selective_instrumented(pair, cfg_a, update_sender=upd_s, update_receiver=upd_r)
        ep = int(pair["episodes"])
        if clamp_until > 0 and ep <= clamp_until:
            set_centered_frob_norm(pair["sender"], s_n0)
            set_centered_frob_norm(pair["receiver"], r_n0)
        if ep in (5000, 15000):
            ns, ng = eval_sr(pair["sender"], pair["receiver"])
            sa, _ = eval_sr(pair["sender"], r_orig)
            ra, _ = eval_sr(s_orig, pair["receiver"])
            out_cps[str(ep)] = {"N": float(ns), "N_greedy": float(ng), "S": float(sa), "R": float(ra), "W": min(float(sa), float(ra))}
            if ep == 5000 and arm in ("P50", "NORM_1000_LR10"):
                st5_snap = {"sender": clone_pol(pair["sender"]), "receiver": clone_pol(pair["receiver"])}
    return out_cps, st5_snap


def run_bilateral_return(arm: str, snap5k: Dict[str, Any], r_orig, s_orig, dseed: int, d: str, base_cfg: Dict[str, Any]) -> Dict[str, Any]:
    lr = 10.0 if arm == "NORM_1000_LR10" else 8.0
    cfg_a = slp.merge_config({**base_cfg, "lr": lr})
    bsz = int(cfg_a["batchSize"])

    ps = slp.create_readapt_state(clone_pol(snap5k["sender"]), r_orig, dseed + 510000, "y14b-S", rng_tag=f"y14b-S-{d}")
    pr = slp.create_readapt_state(s_orig, clone_pol(snap5k["receiver"]), dseed + 520000, "y14b-R", rng_tag=f"y14b-R-{d}")
    snaps_s, snaps_r = {}, {}
    for ep_t in (1000, 2000):
        while int(ps["episodes"]) < ep_t:
            slp.train_batch_selective_instrumented(ps, cfg_a, update_sender=True, update_receiver=False)
        while int(pr["episodes"]) < ep_t:
            slp.train_batch_selective_instrumented(pr, cfg_a, update_sender=False, update_receiver=True)
        snaps_s[ep_t] = clone_pol(ps["sender"])
        snaps_r[ep_t] = clone_pol(pr["receiver"])
    res = {}
    for tag, ep_t in (("1k_each", 1000), ("2k_each", 2000)):
        sa, _ = eval_sr(snaps_s[ep_t], r_orig)
        ra, _ = eval_sr(s_orig, snaps_r[ep_t])
        sw_b, _ = eval_sr(snaps_s[ep_t], snaps_r[ep_t])
        res[tag] = {"S": float(sa), "R": float(ra), "W": min(float(sa), float(ra)), "switchBackBoth": float(sw_b)}
    return res


def run_part_c_3team(ta, tb, tc, base_seed: int, base_cfg: Dict[str, Any]) -> Dict[str, Any]:
    def run_hop(si, ri, aS, aR, sd, tag, lr=8.0, clamp_until=0):
        sp, rp = clone_pol(si), clone_pol(ri)
        scale_pol(sp, aS); scale_pol(rp, aR)
        sn0, rn0 = centered_frob_norm(sp["logits"]), centered_frob_norm(rp["logits"])
        cfg_h = slp.merge_config({**base_cfg, "lr": lr})
        p = slp.create_readapt_state(sp, rp, sd, tag, rng_tag=tag)
        while int(p["episodes"]) < 5000:
            slp.train_batch_selective_instrumented(p, cfg_h, update_sender=True, update_receiver=True)
            if clamp_until > 0 and int(p["episodes"]) <= clamp_until:
                set_centered_frob_norm(p["sender"], sn0)
                set_centered_frob_norm(p["receiver"], rn0)
        return p

    # Compare 3 multi-hop chains (each starting from its own Hop 1 -> Hop 2):
    out = {}
    for mode in ("P50_RAW", "P50_NORM_MATCH", "SPHERE1000_LR10_NORM_MATCH"):
        lr = 10.0 if mode == "SPHERE1000_LR10_NORM_MATCH" else 8.0
        cu = 1000 if mode == "SPHERE1000_LR10_NORM_MATCH" else 0
        p1_s = run_hop(ta["sender"], tb["receiver"], 0.50, 0.50, base_seed + 11, f"y14c-{mode}-s1", lr=lr, clamp_until=cu)
        p1_r = run_hop(tb["sender"], ta["receiver"], 0.50, 0.50, base_seed + 12, f"y14c-{mode}-r1", lr=lr, clamp_until=cu)

        if mode == "P50_RAW":
            a_vs, a_fcr = 0.50, 0.50
            a_fcs, a_vr = 0.50, 0.50
        else:
            vs_n, fcr_n = centered_frob_norm(p1_s["sender"]["logits"]), centered_frob_norm(tc["receiver"]["logits"])
            vr_n, fcs_n = centered_frob_norm(p1_r["receiver"]["logits"]), centered_frob_norm(tc["sender"]["logits"])
            a_vs, a_fcr = 0.50, 0.50 * (vs_n / max(1e-12, fcr_n))
            a_fcs, a_vr = 0.50 * (vr_n / max(1e-12, fcs_n)), 0.50

        p2_s = run_hop(p1_s["sender"], tc["receiver"], a_vs, a_fcr, base_seed + 21, f"y14c-{mode}-s2", lr=lr, clamp_until=cu)
        p2_r = run_hop(tc["sender"], p1_r["receiver"], a_fcs, a_vr, base_seed + 22, f"y14c-{mode}-r2", lr=lr, clamp_until=cu)

        n2_s, _ = eval_sr(p2_s["sender"], p2_s["receiver"])
        n2_r, _ = eval_sr(p2_r["sender"], p2_r["receiver"])
        s2_b0, _ = eval_sr(p2_s["sender"], ta["receiver"])
        s2_b1, _ = eval_sr(p2_s["sender"], p1_s["receiver"])
        r2_c, _ = eval_sr(tc["sender"], p2_s["receiver"])
        r2_b0, _ = eval_sr(ta["sender"], p2_r["receiver"])
        r2_b1, _ = eval_sr(p1_r["sender"], p2_r["receiver"])
        s2_c, _ = eval_sr(p2_r["sender"], tc["receiver"])

        out[mode] = {
            "N2": 0.5 * (n2_s + n2_r),
            "vetBack0": 0.5 * (s2_b0 + r2_b0),
            "vetBack1": 0.5 * (s2_b1 + r2_b1),
            "freshC": 0.5 * (r2_c + s2_c),
            "W_B1_vs_C": 0.5 * (min(s2_b1, r2_c) + min(r2_b1, s2_c)),
            "W_B0_vs_C": 0.5 * (min(s2_b0, r2_c) + min(r2_b0, s2_c)),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="SignalLab Y14 Sphere-Norm Robustness Plateau, 15k Horizon, Return & 3-Team Chain (runs/045)")
    ap.add_argument("--run-dir", default="runs/045")
    ap.add_argument("--out", default="reports/y14_sphere_robustness.json")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--minutes", type=float, default=2.3)
    args = ap.parse_args()

    study_id = "v070_y14_sphere_robustness"
    effective = {"studyId": study_id, "algoVersion": "py-ref-v1", "K": 8, "noiseP": 0.0, "numTriples": 20, "baseSeedA": 82001, "baseSeedB": 83001, "baseSeedC": 84001, "seedStep": 10, "partAArms": PART_A_ARMS}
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
        manifest = {"schemaVersion": "signallab-y14-v1", "createdAt": now, "studyId": study_id, "planHash": plan_hash, "effectiveSpec": effective}
        from study_archive import file_digest
        manifest["coreLfSha256"] = file_digest(ROOT / "scripts/signallab_py.py")
        manifest["runnerLfSha256"] = file_digest(Path(__file__))
        atomic_write_json(mp, manifest, pretty=True)
        store = {"schemaVersion": "signallab-y14-v1", "studyId": study_id, "planHash": plan_hash, "createdAt": now, "updatedAt": now, "effectiveSpec": effective, "records": {}}
        atomic_write_json(rp, store)

    base_cfg = slp.merge_config({"K": 8, "noiseP": 0.0, "algoVersion": "py-ref-v1"})
    deadline = time.monotonic() + max(0.2, args.minutes) * 60.0
    for idx in range(20):
        sA, sB, sC = 82001 + idx * 10, 83001 + idx * 10, 84001 + idx * 10
        key = f"{study_id}|{plan_hash[:12]}|triple{idx:02d}|s{sA}_{sB}_{sC}"
        if args.resume and key in store["records"]:
            continue
        if STOP_FILE.exists() or time.monotonic() >= deadline:
            print(f"[STOP] total={len(store['records'])}/20")
            return 0
        t0 = time.perf_counter()
        ta, tb, tc = slp.create_pair_state(sA, "A", base_cfg), slp.create_pair_state(sB, "B", base_cfg), slp.create_pair_state(sC, "C", base_cfg)
        slp.train_pair_to_episodes(ta, 15000, base_cfg)
        slp.train_pair_to_episodes(tb, 15000, base_cfg)
        slp.train_pair_to_episodes(tc, 15000, base_cfg)

        part_a, part_b = {}, {}
        for d in ("AB", "BA"):
            if d == "AB":
                s_i, r_i, r_o, s_o, dseed = ta["sender"], tb["receiver"], ta["receiver"], tb["sender"], sA * 31 + sB
            else:
                s_i, r_i, r_o, s_o, dseed = tb["sender"], ta["receiver"], tb["receiver"], ta["sender"], sB * 31 + sA
            part_a[d], part_b[d] = {}, {}
            for arm in PART_A_ARMS:
                cps, snap5 = run_part_a_arm(arm, s_i, r_i, r_o, s_o, dseed, d, base_cfg)
                part_a[d][arm] = cps
                if snap5 is not None:
                    part_b[d][arm] = run_bilateral_return(arm, snap5, r_o, s_o, dseed, d, base_cfg)

        part_c = run_part_c_3team(ta, tb, tc, sA * 31 + sB * 7 + sC, base_cfg)
        elapsed = time.perf_counter() - t0
        store["records"][key] = {"pairIndex": idx, "seedA": sA, "seedB": sB, "seedC": sC, "partA": part_a, "partB": part_b, "partC": part_c, "elapsedSeconds": round(elapsed, 4)}
        store["updatedAt"] = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
        atomic_write_json(rp, store)
        print(f"[{study_id}] triple={idx:02d}/20 ({sA}/{sB}/{sC}) done ({elapsed:.2f}s)")

    if len(store["records"]) == 20:
        rows = sorted(store["records"].values(), key=lambda r: r["pairIndex"])
        pa_out = {}
        for ep_s in ("5000", "15000"):
            ep_map = {}
            for a in PART_A_ARMS:
                ns = [0.5 * (r["partA"]["AB"][a][ep_s]["N"] + r["partA"]["BA"][a][ep_s]["N"]) for r in rows]
                ws = [0.5 * (r["partA"]["AB"][a][ep_s]["W"] + r["partA"]["BA"][a][ep_s]["W"]) for r in rows]
                dirs_le = sum(int(r["partA"]["AB"][a][ep_s]["W"] <= 0.125 + 1e-12) + int(r["partA"]["BA"][a][ep_s]["W"] <= 0.125 + 1e-12) for r in rows)
                coll = sum(int(r["partA"]["AB"][a][ep_s]["N_greedy"] < 0.999) + int(r["partA"]["BA"][a][ep_s]["N_greedy"] < 0.999) for r in rows)
                ep_map[a] = {"N": mean_ci_t19(ns), "W": mean_ci_t19(ws), "dirsLe125Of40": dirs_le, "collOf40": coll}
            pa_out[ep_s] = ep_map

        pb_out = {}
        for a in ("P50", "NORM_1000_LR10"):
            pb_out[a] = {}
            for sk in ("1k_each", "2k_each"):
                pb_out[a][sk] = {
                    fld: mean_ci_t19([0.5 * (r["partB"]["AB"][a][sk][fld] + r["partB"]["BA"][a][sk][fld]) for r in rows])
                    for fld in ("S", "R", "W", "switchBackBoth")
                }

        pc_out = {}
        for m in ("P50_RAW", "P50_NORM_MATCH", "SPHERE1000_LR10_NORM_MATCH"):
            pc_out[m] = {fld: mean_ci_t19([r["partC"][m][fld] for r in rows]) for fld in ("N2", "vetBack0", "vetBack1", "freshC", "W_B1_vs_C", "W_B0_vs_C")}

        out_doc = {
            "schemaVersion": "y14-sphere-robustness-v1",
            "sourceRun": "runs/045",
            "seedRange": "82001/83001/84001 (n=20 triples)",
            "partA_clampPlateauAnd15k": pa_out,
            "partB_bilateralReturn": pb_out,
            "partC_3teamContinual": pc_out,
        }
        atomic_write_json(Path(args.out), out_doc, pretty=True)
        for ep_s in ("5000", "15000"):
            print(f"=== Y14 Part A Clamp-Window Plateau @ep={ep_s} (82001/83001, n=20) ===")
            for a in PART_A_ARMS:
                x = pa_out[ep_s][a]
                print(f"  {a:16s}: N={x['N']['mean']*100:5.2f}% W={x['W']['mean']*100:5.2f}% dirs<=12.5={x['dirsLe125Of40']:2d}/40 coll={x['collOf40']:2d}/40")
        print("=== Y14 Part B Bilateral Return (P50 vs NORM_1000_LR10) ===")
        for sk in ("1k_each", "2k_each"):
            p = pb_out["P50"][sk]; n = pb_out["NORM_1000_LR10"][sk]
            print(f"  {sk}: P50 W={p['W']['mean']*100:5.2f}% swBack={p['switchBackBoth']['mean']*100:5.2f}% | NORM1000_LR10 W={n['W']['mean']*100:5.2f}% swBack={n['switchBackBoth']['mean']*100:5.2f}%")
        print("=== Y14 Part C 3-Team Continual Chain (A -> B -> C) ===")
        for m in ("P50_RAW", "P50_NORM_MATCH", "SPHERE1000_LR10_NORM_MATCH"):
            x = pc_out[m]
            print(f"  {m:28s}: N2={x['N2']['mean']*100:5.2f}% W(B1,C)={x['W_B1_vs_C']['mean']*100:5.2f}% vetBack0={x['vetBack0']['mean']*100:5.2f}% freshC={x['freshC']['mean']*100:5.2f}%")
        print(f"[WRITE] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
