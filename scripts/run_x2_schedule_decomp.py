#!/usr/bin/env python3
"""
Exploratory Extension X2: Training Schedule Decomposition (runs/020).

Cleanly separates three factors in delayed scratch learning on fresh unseen
K=8, p=0 seed pairs (29001/30001, n=20 pairs, AB & BA directions):
  1. Pure 2,000-episode budget loss: C_std(3k) - C_std(5k) and C_std(13k) - C_std(15k)
  2. Pure RNG-stream offset (+6,000 uint32 draws): C_offsetRng_effAnneal(eff) - C_std(eff)
  3. Pure entropy-annealing clock shift (+2,000 ep): G2_dispAnneal - G_effAnneal
     and C_earlyRng_dispAnneal - C_std
  4. Exact identity sanity checks:
       G_effAnneal(display=t)  == C_offsetRng_effAnneal(effective=t-2000)  (bit-exact 0.00)
       G2_dispAnneal(display=t) == C_offsetRng_dispAnneal(effective=t-2000) (bit-exact 0.00)

Strictly read-only on historical runs; resumable with STOP_REQUESTED check.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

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


def summarize_paired(vals: List[float]) -> Dict[str, Any]:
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


def snapshot_pt(
    pair_state: Dict[str, Any],
    cfg: Dict[str, Any],
    display_ep: int,
    effective_ep: int,
    anneal_ep: int,
) -> Dict[str, Any]:
    S = slp.softmax_matrix(pair_state["sender"]["logits"])
    R = slp.softmax_matrix(pair_state["receiver"]["logits"])
    diag = slp.compute_protocol_diagnostics(S, R, cfg["noiseP"])
    ent = slp.compute_policy_entropy_stats(S, R)
    return {
        "episodes": display_ep,
        "effectiveEpisodes": effective_ep,
        "annealEpisodes": anneal_ep,
        "baselineLen": len(pair_state["recentBatchRewards"]),
        "rngState": pair_state["trainRng"].get_state(),
        "analytical": diag["analyticalAccuracy"],
        "greedy": diag["greedyAccuracy"],
        "senderEntropyNats": round(ent["senderEntropyNats"], 6),
        "receiverEntropyNats": round(ent["receiverEntropyNats"], 6),
        "activeSymbols": int(diag["activeSymbols"]),
        "effectiveSymbols": round(diag["effectiveSymbols"], 6),
    }


def run_schedule_arm(
    arm: str,
    scratch_base: Dict[str, Any],
    dir_seed: int,
    direction: str,
    cfg: Dict[str, Any],
    target_ep: int,
    delay_ep: int,
    checkpoints: List[int],
) -> List[Dict[str, Any]]:
    shared_rng_tag = f"x2-{direction}-train"
    pair_state = slp.create_readapt_state(
        scratch_base["sender"],
        scratch_base["receiver"],
        dir_seed,
        direction,
        rng_tag=shared_rng_tag,
    )
    batch_size = int(cfg["batchSize"])
    noise_p = float(cfg["noiseP"])
    assert noise_p == 0.0, "X2 schedule decomposition requires noiseP=0 for exact 3*B RNG consumption alignment."

    # Pre-advance RNG for offset-RNG arms so ep=0 uses the EXACT same RNG segment as delayed arms at display=delay_ep
    if arm in ("C_offsetRng_effAnneal", "C_offsetRng_dispAnneal"):
        n_skip_batches = delay_ep // batch_size
        for _ in range(n_skip_batches * 3 * batch_size):
            pair_state["trainRng"].next_uint32()

    anneal_offset = delay_ep if arm in ("C_offsetRng_dispAnneal", "C_earlyRng_dispAnneal") else 0
    is_delayed = arm in ("G_effAnneal", "G2_dispAnneal")
    use_display_anneal = arm == "G2_dispAnneal"

    targets = sorted(checkpoints)
    recorded: List[Dict[str, Any]] = []
    next_idx = 0
    display_ep = 0
    effective_ep = 0

    def cur_anneal_ep() -> int:
        if is_delayed:
            return display_ep if use_display_anneal else effective_ep
        return effective_ep + anneal_offset

    def record_due() -> None:
        nonlocal next_idx
        while next_idx < len(targets) and display_ep >= targets[next_idx]:
            recorded.append(snapshot_pt(pair_state, cfg, display_ep, effective_ep, cur_anneal_ep()))
            next_idx += 1

    record_due()

    while display_ep < target_ep:
        if is_delayed and display_ep < delay_ep:
            for _ in range(3 * batch_size):
                pair_state["trainRng"].next_uint32()
            display_ep += batch_size
        else:
            pair_state["episodes"] = cur_anneal_ep()
            slp.train_batch_instrumented(
                pair_state,
                cfg,
                decay_factor=1.0,
                decay_until=0,
            )
            display_ep += batch_size
            effective_ep += batch_size
        record_due()

    return recorded


def analyze_x2(store: Dict[str, Any], run_dir: Path, out_path: Path) -> Dict[str, Any]:
    records = sorted(store["records"].values(), key=lambda r: int(r["pairIndex"]))
    cps = store["manifest"]["effectiveSpec"]["checkpoints"]
    cp_idx = {c: i for i, c in enumerate(cps)}

    max_g_equiv_err = 0.0
    max_g2_equiv_err = 0.0

    def pair_metric(rec: Dict[str, Any], arm: str, ep: int, field: str = "analytical") -> float:
        i = cp_idx[ep]
        return 0.5 * (rec["directions"]["AB"][arm][i][field] + rec["directions"]["BA"][arm][i][field])

    for rec in records:
        for d in ("AB", "BA"):
            for disp_ep, eff_ep in ((2000, 0), (3000, 1000), (5000, 3000), (15000, 13000)):
                g_pt = rec["directions"][d]["G_effAnneal"][cp_idx[disp_ep]]
                c_pt = rec["directions"][d]["C_offsetRng_effAnneal"][cp_idx[eff_ep]]
                max_g_equiv_err = max(max_g_equiv_err, abs(g_pt["analytical"] - c_pt["analytical"]))
                if g_pt["rngState"] != c_pt["rngState"]:
                    raise RuntimeError(f"RNG mismatch G({disp_ep}) vs C_offset_eff({eff_ep}) pair {rec['pairIndex']} {d}")

                g2_pt = rec["directions"][d]["G2_dispAnneal"][cp_idx[disp_ep]]
                c2_pt = rec["directions"][d]["C_offsetRng_dispAnneal"][cp_idx[eff_ep]]
                max_g2_equiv_err = max(max_g2_equiv_err, abs(g2_pt["analytical"] - c2_pt["analytical"]))
                if g2_pt["rngState"] != c2_pt["rngState"]:
                    raise RuntimeError(f"RNG mismatch G2({disp_ep}) vs C_offset_disp({eff_ep}) pair {rec['pairIndex']} {d}")

    if max_g_equiv_err > 0.0 or max_g2_equiv_err > 0.0:
        raise RuntimeError(f"Equivalence check failed: maxG={max_g_equiv_err}, maxG2={max_g2_equiv_err}")

    def decompose_at(disp_ep: int, eff_ep: int) -> Dict[str, Any]:
        total_g2_vs_c = []
        total_g_vs_c = []
        budget_part = []
        rng_offset_part = []
        anneal_offset_rng_part = []
        anneal_early_rng_part = []
        anneal_full_budget_part = []
        rng_full_budget_part = []
        pair_rows = []
        for rec in records:
            c_full = pair_metric(rec, "C_std", disp_ep)
            c_eff = pair_metric(rec, "C_std", eff_ep)
            c_off_eff = pair_metric(rec, "C_offsetRng_effAnneal", eff_ep)
            c_off_disp = pair_metric(rec, "C_offsetRng_dispAnneal", eff_ep)
            c_early_disp_eff = pair_metric(rec, "C_earlyRng_dispAnneal", eff_ep)
            c_early_disp_full = pair_metric(rec, "C_earlyRng_dispAnneal", disp_ep)
            c_off_full = pair_metric(rec, "C_offsetRng_effAnneal", disp_ep)
            g_disp = pair_metric(rec, "G_effAnneal", disp_ep)
            g2_disp = pair_metric(rec, "G2_dispAnneal", disp_ep)

            b_part = c_eff - c_full
            r_part = c_off_eff - c_eff
            a_part = g2_disp - g_disp
            tot_g = g_disp - c_full
            tot_g2 = g2_disp - c_full
            recon_err = abs(tot_g2 - (b_part + r_part + a_part))
            assert recon_err < 1e-12, f"Decomposition residual {recon_err}"

            total_g2_vs_c.append(tot_g2)
            total_g_vs_c.append(tot_g)
            budget_part.append(b_part)
            rng_offset_part.append(r_part)
            anneal_offset_rng_part.append(a_part)
            anneal_early_rng_part.append(c_early_disp_eff - c_eff)
            anneal_full_budget_part.append(c_early_disp_full - c_full)
            rng_full_budget_part.append(c_off_full - c_full)

            pair_rows.append({
                "pairIndex": rec["pairIndex"],
                "seedA": rec["seedA"],
                "seedB": rec["seedB"],
                "C_std_full": round(c_full, 6),
                "C_std_eff": round(c_eff, 6),
                "G_effAnneal": round(g_disp, 6),
                "G2_dispAnneal": round(g2_disp, 6),
                "budgetLoss": round(b_part, 6),
                "rngOffsetEffect": round(r_part, 6),
                "annealShiftOnOffsetRng": round(a_part, 6),
                "annealShiftOnEarlyRng": round(c_early_disp_eff - c_eff, 6),
                "totalG2MinusC": round(tot_g2, 6),
            })

        return {
            "displayEpisode": disp_ep,
            "effectiveEpisode": eff_ep,
            "total_G_minus_Cstd": summarize_paired(total_g_vs_c),
            "total_G2_minus_Cstd": summarize_paired(total_g2_vs_c),
            "factor1_pureBudgetLoss_CstdEffMinusCstdFull": summarize_paired(budget_part),
            "factor2_pureRngOffset_atEffBudget": summarize_paired(rng_offset_part),
            "factor3_pureAnnealShift_G2MinusG": summarize_paired(anneal_offset_rng_part),
            "crossCheck_pureAnnealShift_onEarlyRng_atEffBudget": summarize_paired(anneal_early_rng_part),
            "crossCheck_pureAnnealShift_onEarlyRng_atFullBudget": summarize_paired(anneal_full_budget_part),
            "crossCheck_pureRngOffset_atFullBudget": summarize_paired(rng_full_budget_part),
            "pairDetails": pair_rows,
        }

    arm_summary = {}
    for arm in store["manifest"]["effectiveSpec"]["arms"]:
        arm_summary[arm] = {
            f"ep{ep}": {
                "analytical": summarize_paired([pair_metric(r, arm, ep, "analytical") for r in records]),
                "greedy": summarize_paired([pair_metric(r, arm, ep, "greedy") for r in records]),
            }
            for ep in (3000, 5000, 13000, 15000)
        }

    report = {
        "schemaVersion": "signallab.x2.schedule_decomposition.v1",
        "generatedAt": now_iso(),
        "sourceRun": str(run_dir.relative_to(ROOT)).replace("\\", "/"),
        "sourceResultsContentSha256": rv.canonical_results_content_sha256(store),
        "nPairs": len(records),
        "bitExactEquivalenceChecks": {
            "maxAbsDiff_G_vs_C_offsetRng_effAnneal": max_g_equiv_err,
            "maxAbsDiff_G2_vs_C_offsetRng_dispAnneal": max_g2_equiv_err,
            "allRngStatesBitIdentical": True,
        },
        "armMeans": arm_summary,
        "decompositionAt5000": decompose_at(5000, 3000),
        "decompositionAt15000": decompose_at(15000, 13000),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Execute & analyze Exploratory Extension X2 (runs/020).")
    ap.add_argument("--config", type=str, default=str(ROOT / "configs" / "ext_x2_schedule.json"))
    ap.add_argument("--run-dir", type=str, default=str(ROOT / "runs" / "020"))
    ap.add_argument("--out", type=str, default=str(ROOT / "reports" / "x2_schedule_decomposition.json"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--minutes", type=float, default=2.6)
    args = ap.parse_args()

    cfg_path = Path(args.config).resolve()
    run_dir = Path(args.run_dir).resolve()
    out_path = Path(args.out).resolve()
    spec = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg = slp.merge_config({**spec["trainer"], "K": spec["K"], "algoVersion": spec["algoVersion"]})

    manifest = {
        "schemaVersion": "signallab.x2.manifest.v1",
        "mode": "x2_schedule_decomposition",
        "algoVersion": spec["algoVersion"],
        "configLfSha256": rv.lf_sha256_file(cfg_path),
        "coreLfSha256": rv.lf_sha256_file(ROOT / "scripts" / "signallab_py.py"),
        "runnerLfSha256": rv.lf_sha256_file(Path(__file__).resolve()),
        "expectedRecordCount": spec["numSeedPairs"],
        "effectiveSpec": spec,
    }

    run_dir.mkdir(parents=True, exist_ok=True)
    results_path = run_dir / "results.json"
    if results_path.exists() and args.resume:
        store = json.loads(results_path.read_text(encoding="utf-8"))
        if store.get("manifest", {}).get("configLfSha256") != manifest["configLfSha256"]:
            raise RuntimeError("Config hash mismatch on resume!")
        if store.get("manifest", {}).get("coreLfSha256") != manifest["coreLfSha256"]:
            raise RuntimeError("Core hash mismatch on resume!")
        if store.get("manifest", {}).get("runnerLfSha256") != manifest["runnerLfSha256"]:
            raise RuntimeError("Runner hash mismatch on resume!")
    else:
        if results_path.exists():
            raise RuntimeError(f"{results_path} exists; pass --resume to continue.")
        store = {"manifest": manifest, "records": {}}

    deadline = time.monotonic() + args.minutes * 60.0
    newly_run = 0
    skipped = 0
    for idx in range(spec["numSeedPairs"]):
        seed_a = spec["baseSeedA"] + idx * spec["seedStep"]
        seed_b = spec["baseSeedB"] + idx * spec["seedStep"]
        key = f"x2|K{spec['K']}|pair{idx}|s{seed_a}_{seed_b}"
        if args.resume and key in store["records"]:
            skipped += 1
            continue
        if (ROOT / "STOP_REQUESTED").exists():
            results_path.write_text(json.dumps(store, indent=2) + "\n", encoding="utf-8")
            print(f"[STOP] STOP_REQUESTED detected. newly_run={newly_run}, skipped={skipped}")
            return 0
        if time.monotonic() >= deadline:
            results_path.write_text(json.dumps(store, indent=2) + "\n", encoding="utf-8")
            print(f"[STOP] Time budget reached. newly_run={newly_run}, skipped={skipped}")
            return 0

        t0 = time.perf_counter()
        dir_results: Dict[str, Any] = {}
        for direction in spec["directions"]:
            dir_seed = (seed_a * 31 + seed_b) if direction == "AB" else (seed_b * 31 + seed_a)
            scratch_init_seed = slp.derive_seed(dir_seed, f"x2-{direction}-scratch-init")
            scratch_base = slp.create_pair_state(scratch_init_seed, f"Scratch_{direction}", cfg)
            arm_map: Dict[str, Any] = {
                "dirSeed": dir_seed,
                "scratchInitSeed": scratch_init_seed,
                "scratchInitFingerprint": slp.policy_fingerprint(scratch_base["sender"], scratch_base["receiver"]),
            }
            for arm in spec["arms"]:
                arm_map[arm] = run_schedule_arm(
                    arm=arm,
                    scratch_base=scratch_base,
                    dir_seed=dir_seed,
                    direction=direction,
                    cfg=cfg,
                    target_ep=spec["readaptEpisodes"],
                    delay_ep=spec["delayEpisodes"],
                    checkpoints=spec["checkpoints"],
                )
            dir_results[direction] = arm_map
        elapsed = time.perf_counter() - t0
        store["records"][key] = {
            "experiment": "x2_schedule_decomposition",
            "pairIndex": idx,
            "seedA": seed_a,
            "seedB": seed_b,
            "K": spec["K"],
            "directions": dir_results,
            "elapsedSeconds": round(elapsed, 4),
        }
        results_path.write_text(json.dumps(store, indent=2) + "\n", encoding="utf-8")
        newly_run += 1

        i5 = spec["checkpoints"].index(5000)
        i3 = spec["checkpoints"].index(3000)
        c5 = 0.5 * (dir_results["AB"]["C_std"][i5]["analytical"] + dir_results["BA"]["C_std"][i5]["analytical"])
        g5 = 0.5 * (dir_results["AB"]["G_effAnneal"][i5]["analytical"] + dir_results["BA"]["G_effAnneal"][i5]["analytical"])
        g25 = 0.5 * (dir_results["AB"]["G2_dispAnneal"][i5]["analytical"] + dir_results["BA"]["G2_dispAnneal"][i5]["analytical"])
        c3 = 0.5 * (dir_results["AB"]["C_std"][i3]["analytical"] + dir_results["BA"]["C_std"][i3]["analytical"])
        print(
            f"[x2] pair={idx:2d} ({seed_a}/{seed_b}) | @5k C={c5*100:5.1f}% C@3k={c3*100:5.1f}% "
            f"G={g5*100:5.1f}% G2={g25*100:5.1f}% (G2-G={(g25-g5)*100:+5.2f}pp) ({elapsed:.2f}s)"
        )

    print(f"[DONE] runs/020 | newly_run={newly_run}, skipped={skipped}, total={len(store['records'])}")
    if len(store["records"]) == spec["numSeedPairs"]:
        rep = analyze_x2(store, run_dir, out_path)
        for label, key in (("@5,000 (eff 3k vs 5k)", "decompositionAt5000"), ("@15,000 (eff 13k vs 15k)", "decompositionAt15000")):
            d = rep[key]
            print(f"\n=== X2 Decomposition {label} (n={rep['nPairs']}, G==C_off err={rep['bitExactEquivalenceChecks']['maxAbsDiff_G_vs_C_offsetRng_effAnneal']:.1e}) ===")
            for fname in (
                "total_G2_minus_Cstd",
                "factor1_pureBudgetLoss_CstdEffMinusCstdFull",
                "factor2_pureRngOffset_atEffBudget",
                "factor3_pureAnnealShift_G2MinusG",
                "crossCheck_pureAnnealShift_onEarlyRng_atEffBudget",
                "crossCheck_pureAnnealShift_onEarlyRng_atFullBudget",
            ):
                s = d[fname]
                print(f"  {fname:52s}: {s['mean']*100:+6.2f} +/- {s['halfCi95']*100:5.2f} pp (pos={s['posCount']}/20, neg={s['negCount']}/20)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
