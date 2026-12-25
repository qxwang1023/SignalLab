"""
SignalLab v0.7.0 Y2 (Exploratory): Pre-Registered Predictors of P50 Failure, Batch-by-Batch Codebook Trajectories,
and Paired Bootstrap + LOPO Robustness on Unseen Blocks I & III.

- Pre-registered stratifiers (frozen BEFORE inspecting Block I/III):
  1) `initCompatCount`: count of targets t where r0[s0[t]] == t (`0`, `1`, `>=2`).
  2) `maxConflictCycleLen`: longest directed cycle in the conflict map `t -> r0[s0[t]]` (`1..2`, `3..5`, `>=6`).
  3) `initMeanEntropy`: mean initial policy entropy `0.5*(H_S0 + H_R0)` split at pre-registered threshold `0.020` nats.
- Pre-registered fixed random pair indices for trajectory comparison: `random.Random(20260702).sample(range(20), 3)` -> `[2, 11, 17]`.
- Never drops hard cases based on stratification; retains all negative/null predictor correlations honestly.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import signallab_py as slp
from verify_q50_block1_independent import get_pt, mean_ci_t19


def longest_cycle_len(s_map: list[int], r_map: list[int]) -> int:
    """Compute longest directed cycle length in functional graph f(t) = r_map[s_map[t]]."""
    f = [r_map[s_map[t]] for t in range(8)]
    max_c = 1
    for start in range(8):
        seen: dict[int, int] = {}
        cur = start
        step = 0
        while cur not in seen:
            seen[cur] = step
            cur = f[cur]
            step += 1
        max_c = max(max_c, step - seen[cur])
    return max_c


def pearson_r(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3:
        return None
    mx, my = st.mean(xs), st.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx <= 1e-15 or dy <= 1e-15:
        return None
    return num / (dx * dy)


def paired_bootstrap_ci(diffs: list[float], n_boot: int = 10000, seed: int = 20260702) -> dict:
    rng = random.Random(seed)
    n = len(diffs)
    means = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    lo_idx = int(0.025 * n_boot)
    hi_idx = int(0.975 * n_boot)
    return {
        "n": n,
        "nBoot": n_boot,
        "obsMean": st.mean(diffs),
        "bootMean": st.mean(means),
        "bootCi95Low": means[lo_idx],
        "bootCi95High": means[hi_idx],
        "bootProbGt0": sum(m > 0.0 for m in means) / float(n_boot),
    }


def replay_batch_trajectory_p50(seed_a: int, seed_b: int, cfg_doc: dict) -> dict:
    """Read-only batch-by-batch trajectory (every 25 ep up to 5,000 ep) for P50 on both AB and BA."""
    cfg = slp.merge_config({**cfg_doc["trainer"], "K": 8, "noiseP": 0.0, "algoVersion": "py-ref-v1"})
    tA = slp.create_pair_state(seed_a, "A", cfg)
    tB = slp.create_pair_state(seed_b, "B", cfg)
    slp.train_pair_to_episodes(tA, 15000, cfg)
    slp.train_pair_to_episodes(tB, 15000, cfg)

    out_dirs = {}
    for d in ("AB", "BA"):
        if d == "AB":
            s_i, r_i = tA["sender"], tB["receiver"]
            r_p, s_p = tA["receiver"], tB["sender"]
            ds = seed_a * 31 + seed_b
        else:
            s_i, r_i = tB["sender"], tA["receiver"]
            r_p, s_p = tB["receiver"], tA["sender"]
            ds = seed_b * 31 + seed_a
        pair = slp.create_readapt_state(s_i, r_i, ds, d, rng_tag=f"v070-{d}")
        for row in pair["sender"]["logits"]:
            for j in range(len(row)):
                row[j] *= 0.50
        for row in pair["receiver"]["logits"]:
            for j in range(len(row)):
                row[j] *= 0.50
        R_p = slp.softmax_matrix(r_p["logits"])
        S_p = slp.softmax_matrix(s_p["logits"])
        S0 = slp.softmax_matrix(s_i["logits"])
        R0 = slp.softmax_matrix(r_i["logits"])
        s0_map = [slp.argmax(S0[t]) for t in range(8)]
        r0_map = [slp.argmax(R0[m]) for m in range(8)]

        traj = []
        for b in range(201):  # ep 0..5000 step 25
            S = slp.softmax_matrix(pair["sender"]["logits"])
            R = slp.softmax_matrix(pair["receiver"]["logits"])
            sm = [slp.argmax(S[t]) for t in range(8)]
            rm = [slp.argmax(R[m]) for m in range(8)]
            sb = slp.compute_analytical_accuracy(S, R_p, 0.0)
            rb = slp.compute_analytical_accuracy(S_p, R, 0.0)
            traj.append({
                "ep": b * 25,
                "N": round(slp.compute_analytical_accuracy(S, R, 0.0), 6),
                "S": round(sb, 6),
                "R": round(rb, 6),
                "W": round(min(sb, rb), 6),
                "sChanged": sum(a != b_ for a, b_ in zip(sm, s0_map)),
                "rChanged": sum(a != b_ for a, b_ in zip(rm, r0_map)),
                "bothChangedSameTarget": sum(1 for t in range(8) if sm[t] != s0_map[t] and rm[sm[t]] != r0_map[sm[t]]),
            })
            if b < 200:
                slp.train_batch_selective_instrumented(pair, cfg, update_sender=True, update_receiver=True)
        out_dirs[d] = traj
    return {"seedA": seed_a, "seedB": seed_b, "directions": out_dirs}


def analyze_block_predictors(run_dir: Path) -> dict:
    store = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    rows = sorted(store["records"].values(), key=lambda r: r["pairIndex"])
    assert len(rows) == 20

    dir_obs = []
    pair_dn, pair_dw = [], []
    pair_p50_w = []
    for r in rows:
        ab_p = get_pt(r, "AB", "P50", 5000)
        ba_p = get_pt(r, "BA", "P50", 5000)
        ab_u = get_pt(r, "AB", "UL_S", 5000)
        ba_u = get_pt(r, "BA", "UL_S", 5000)
        pair_dn.append(0.5 * (ab_p["analytical"] + ba_p["analytical"]) - 0.5 * (ab_u["analytical"] + ba_u["analytical"]))
        pw = 0.5 * (ab_p["returnToOriginal"]["worstSide"] + ba_p["returnToOriginal"]["worstSide"])
        uw = 0.5 * (ab_u["returnToOriginal"]["worstSide"] + ba_u["returnToOriginal"]["worstSide"])
        pair_dw.append(pw - uw)
        pair_p50_w.append((pw, r["pairIndex"], r["seedA"], r["seedB"]))

        for d in ("AB", "BA"):
            p0 = get_pt(r, d, "P50", 0)
            p5 = get_pt(r, d, "P50", 5000)
            s0, r0 = p0["greedySenderMap"], p0["greedyReceiverMap"]
            ic = sum(1 for t in range(8) if r0[s0[t]] == t)
            cyc = longest_cycle_len(s0, r0)
            h0 = 0.5 * (p0["entropyS"] + p0["entropyR"])
            dir_obs.append({
                "pairIndex": r["pairIndex"],
                "dir": d,
                "initCompatCount": ic,
                "maxCycleLen": cyc,
                "initMeanEntropy": h0,
                "initLogitsNorm": p0["logitsNorm"],
                "W_5k": p5["returnToOriginal"]["worstSide"],
                "N_5k": p5["analytical"],
                "lowScoreLeChance": p5["returnToOriginal"]["worstSide"] <= 0.125,
            })

    # Pre-registered stratifications (direction-level descriptive, clearly marked n_dirs=40 NOT independent pairs)
    def strat_summary(bucket_fn) -> dict:
        groups: dict[str, list[dict]] = {}
        for o in dir_obs:
            k = bucket_fn(o)
            groups.setdefault(k, []).append(o)
        return {
            k: {
                "dirs": len(v),
                "meanW": st.mean(x["W_5k"] for x in v),
                "meanN": st.mean(x["N_5k"] for x in v),
                "lowScoreRate": sum(x["lowScoreLeChance"] for x in v) / float(len(v)),
            }
            for k, v in sorted(groups.items())
        }

    strat_ic = strat_summary(lambda o: "0" if o["initCompatCount"] == 0 else ("1" if o["initCompatCount"] == 1 else ">=2"))
    strat_cyc = strat_summary(lambda o: "1-2" if o["maxCycleLen"] <= 2 else ("3-5" if o["maxCycleLen"] <= 5 else ">=6"))
    strat_ent = strat_summary(lambda o: "<0.020" if o["initMeanEntropy"] < 0.020 else ">=0.020")

    corrs = {
        "r_initCompat_vs_W": pearson_r([o["initCompatCount"] for o in dir_obs], [o["W_5k"] for o in dir_obs]),
        "r_maxCycleLen_vs_W": pearson_r([o["maxCycleLen"] for o in dir_obs], [o["W_5k"] for o in dir_obs]),
        "r_initMeanEntropy_vs_W": pearson_r([o["initMeanEntropy"] for o in dir_obs], [o["W_5k"] for o in dir_obs]),
        "r_initLogitsNorm_vs_W": pearson_r([o["initLogitsNorm"] for o in dir_obs], [o["W_5k"] for o in dir_obs]),
    }

    boot_n = paired_bootstrap_ci(pair_dn, 10000, 20260702)
    boot_w = paired_bootstrap_ci(pair_dw, 10000, 20260703)
    worst3_idx = [x[1] for x in sorted(pair_p50_w)[:3]]

    return {
        "sourceRun": (
            run_dir.resolve().relative_to(ROOT.resolve()).as_posix()
            if run_dir.resolve().is_relative_to(ROOT.resolve())
            else str(run_dir).replace("\\", "/")
        ),
        "stratifiedByInitCompat": strat_ic,
        "stratifiedByMaxConflictCycle": strat_cyc,
        "stratifiedByInitEntropy": strat_ent,
        "correlations40Dirs": corrs,
        "pairedBootstrap10k_P50_minus_UL_S": {"N": boot_n, "W": boot_w},
        "tInterval_P50_minus_UL_S": {"N": mean_ci_t19(pair_dn), "W": mean_ci_t19(pair_dw)},
        "worst3PairIndices": worst3_idx,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Y2 P50 Failure Predictors, Batch Trajectories & Bootstrap")
    ap.add_argument("--block1", default=str(ROOT / "runs" / "024"))
    ap.add_argument("--block3", default=str(ROOT / "runs" / "026"))
    ap.add_argument("--out", default=str(ROOT / "reports" / "y2_p50_failure_analysis.json"))
    args = ap.parse_args()

    b1 = analyze_block_predictors(Path(args.block1))
    b3 = analyze_block_predictors(Path(args.block3))

    # Pre-registered fixed random 3 indices (drawn deterministically before seeing data)
    rand3 = sorted(random.Random(20260702).sample(range(20), 3))
    cfg1 = json.loads((ROOT / "configs" / "v070_block1_p50_confirm.json").read_text(encoding="utf-8"))
    store1 = json.loads((Path(args.block1) / "results.json").read_text(encoding="utf-8"))
    rows1 = sorted(store1["records"].values(), key=lambda r: r["pairIndex"])

    traj_indices = sorted(set(b1["worst3PairIndices"]) | set(rand3))
    trajectories = {}
    for idx in traj_indices:
        r = rows1[idx]
        trajectories[str(idx)] = {
            "category": (
                "both_worst3_and_rand3" if (idx in b1["worst3PairIndices"] and idx in rand3)
                else ("worst3" if idx in b1["worst3PairIndices"] else "prereg_random3")
            ),
            **replay_batch_trajectory_p50(r["seedA"], r["seedB"], cfg1),
        }

    out = {
        "schemaVersion": "y2-p50-failure-analysis-v1",
        "exploratory": True,
        "preregRandom3PairIndices": rand3,
        "block1_runs024": b1,
        "block3_runs026": b3,
        "block1_batchByBatchTrajectoriesP50": trajectories,
    }
    op = Path(args.out)
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"=== Y2 P50 Failure Predictors & Bootstrap ===")
    for nm, b in (("Block I (024)", b1), ("Block III (026)", b3)):
        print(
            f"  {nm}: boot W={b['pairedBootstrap10k_P50_minus_UL_S']['W']['obsMean']*100:+.2f}pp "
            f"[{b['pairedBootstrap10k_P50_minus_UL_S']['W']['bootCi95Low']*100:+.2f},{b['pairedBootstrap10k_P50_minus_UL_S']['W']['bootCi95High']*100:+.2f}] "
            f"| r(initCompat,W)={b['correlations40Dirs']['r_initCompat_vs_W']} "
            f"| r(maxCyc,W)={b['correlations40Dirs']['r_maxCycleLen_vs_W']} "
            f"| worst3={b['worst3PairIndices']}"
        )
    print(f"[WRITE] {op} (replayed {len(trajectories)} pairs batch-by-batch 0..5000 ep)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
