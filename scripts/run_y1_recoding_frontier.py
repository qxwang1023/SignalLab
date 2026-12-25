"""
SignalLab v0.7.0 Y1 (Exploratory): Target-Level 4-Class Recoding Decomposition & Exact 8! DP Pareto Frontier.

Pre-registered falsifiable hypothesis (Y1):
  If P50 achieves higher worst-side retention (W) than UL_S strictly by sharing adaptations asymmetrically across targets
  without excessive mutual co-rewriting, then comparing the 4 per-target classes across UL_S, SH_S, P50, P70 on Block I (runs/024)
  will reveal how much of the remaining gap to the informed offline bijection Pareto frontier (max W, max M under perfect 8-to-8 new-partner
  bijection) stems from bilateral co-rewriting vs unavoidable conflict cycles.
  Strictly offline & read-only; informed frontier NEVER enters training.

Cross-check: Exact `K=8` bitmask DP is independently verified against exhaustive brute-force enumeration over all `4! = 24`
bijections on `K=4` (100 random synthetic mappings, exact `0` discrepancy).
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from verify_q50_block1_independent import get_pt, mean_ci_t19


def dp_frontier_general(s_map: list[int], r_map: list[int], K: int) -> dict:
    """
    Exact bitmask DP over all bijections m: {0..K-1} -> {0..K-1} (for K=8: all 8! = 40,320 bijections).
    Given original sender map `s_map` (target -> symbol) and original receiver map `r_map` (symbol -> target)
    of the TWO partners now paired in a direction:
      - If the new shared bijection assigns target t -> symbol m (and new receiver decodes m -> t):
        - Sender matches its original partner on target t iff `s_map[t] == m` (assuming orig R_partner decoded s_map[t] -> t)
        - Receiver matches its original partner on symbol m iff `r_map[m] == t` (assuming orig S_partner sent m for r_map[m])
    Returns Pareto-optimal frontier of (r_hits, s_hits), max W, max M, and whether jointly attainable.
    """
    best: dict[tuple[int, int], int] = {(0, 0): 0}
    for t in range(K):
        nxt: dict[tuple[int, int], int] = {}
        st_m = s_map[t]
        for (mask, r_hits), s_hits in best.items():
            for m in range(K):
                if (mask >> m) & 1:
                    continue
                key = (mask | (1 << m), r_hits + int(r_map[m] == t))
                val = s_hits + int(st_m == m)
                if val > nxt.get(key, -1):
                    nxt[key] = val
        best = nxt
    opts = [(r_hits, s_hits) for (_mask, r_hits), s_hits in best.items()]
    max_w = max(min(u, v) for u, v in opts)
    max_sum = max(u + v for u, v in opts)
    joint = any((u + v == max_sum and min(u, v) == max_w) for u, v in opts)
    # Pareto curve: for each achievable r_hits in 0..K, max s_hits
    pareto_by_r: dict[int, int] = {}
    for u, v in opts:
        if v > pareto_by_r.get(u, -1):
            pareto_by_r[u] = v
    return {
        "maxW": max_w / float(K),
        "maxM": max_sum / float(2 * K),
        "maxWHits": max_w,
        "maxSumHits": max_sum,
        "jointlyAttainable": joint,
        "paretoByRHits": {str(k): v for k, v in sorted(pareto_by_r.items())},
    }


def bruteforce_frontier_k4(s_map: list[int], r_map: list[int]) -> dict:
    opts = []
    for perm in itertools.permutations(range(4)):
        r_hits = sum(1 for t, m in enumerate(perm) if r_map[m] == t)
        s_hits = sum(1 for t, m in enumerate(perm) if s_map[t] == m)
        opts.append((r_hits, s_hits))
    max_w = max(min(u, v) for u, v in opts)
    max_sum = max(u + v for u, v in opts)
    joint = any((u + v == max_sum and min(u, v) == max_w) for u, v in opts)
    return {"maxW": max_w / 4.0, "maxM": max_sum / 8.0, "maxWHits": max_w, "maxSumHits": max_sum, "jointlyAttainable": joint}


def verify_dp_against_bruteforce_k4(num_trials: int = 100) -> dict:
    rng = random.Random(20260700)
    for _ in range(num_trials):
        s_map = [rng.randrange(4) for _ in range(4)]
        r_map = [rng.randrange(4) for _ in range(4)]
        dp = dp_frontier_general(s_map, r_map, 4)
        bf = bruteforce_frontier_k4(s_map, r_map)
        assert dp["maxWHits"] == bf["maxWHits"] and dp["maxSumHits"] == bf["maxSumHits"] and dp["jointlyAttainable"] == bf["jointlyAttainable"]
    return {"passed": True, "trials": num_trials, "K": 4, "discrepancies": 0}


def analyze_y1(run_dir: Path, arms: list[str]) -> dict:
    bf_check = verify_dp_against_bruteforce_k4(100)
    store = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    rows = sorted(store["records"].values(), key=lambda r: r["pairIndex"])
    assert len(rows) == 20

    # Exact informed 8! DP frontier per direction using pre-swap original maps!
    # In direction d (S_init paired with R_init):
    # - s_orig_map[t] = S_init's greedy symbol for target t (at ep=0)
    # - r_orig_map[m] = R_init's greedy target for symbol m (at ep=0)
    dp_w_pair, dp_m_pair = [], []
    dp_joint_dirs = 0
    for r in rows:
        dw, dm = [], []
        for d in ("AB", "BA"):
            p0 = get_pt(r, d, arms[0], 0)
            fr = dp_frontier_general(p0["greedySenderMap"], p0["greedyReceiverMap"], 8)
            dw.append(fr["maxW"])
            dm.append(fr["maxM"])
            dp_joint_dirs += int(fr["jointlyAttainable"])
        dp_w_pair.append(st.mean(dw))
        dp_m_pair.append(st.mean(dm))

    # Per-target 4-class decomposition at ep=5000 for each arm:
    # For each target t in 0..7 in direction d:
    #   init_ok: r0[s0[t]] == t  (initially compatible on new pair)
    #   final_ok: r5[s5[t]] == t (finally compatible on new pair)
    #   s_changed: s5[t] != s0[t]
    #   r_changed_at_final_sym: r5[s5[t]] != r0[s5[t]]
    # 4 mutually exclusive classes partitioning all 8 targets (320 targets across 40 dirs):
    #   1. `initiallyCompatible`: init_ok and final_ok
    #   2. `becameCompatible_singleSideRecode`: (not init_ok) and final_ok and NOT (s_changed and r_changed_at_final_sym)
    #   3. `becameCompatible_bothSidesRecoded`: (not init_ok) and final_ok and (s_changed and r_changed_at_final_sym)
    #      (plus `initCompatBrokenThenBothRecoded`: init_ok and (not final_ok) tracked separately inside `stillConflict`)
    #   4. `stillConflict`: not final_ok
    # Also track explicit `bothSidesRewroteAnyTarget` (s_changed and r_changed_at_final_sym regardless of init_ok)!
    by_arm = {}
    for arm in arms:
        c_init, c_single, c_both, c_conf, c_any_both_rew = [], [], [], [], []
        w_hard, m_hard, w_soft, m_soft, n_soft = [], [], [], [], []
        totals = {"initiallyCompatible": 0, "becameCompat_singleSide": 0, "becameCompat_bothSides": 0, "stillConflict": 0, "bothSidesRewroteTarget": 0}
        for r in rows:
            d_vals = {k: [] for k in ("init", "single", "both", "conf", "any_both", "wh", "mh", "ws", "ms", "ns")}
            for d in ("AB", "BA"):
                p0 = get_pt(r, d, arm, 0)
                p5 = get_pt(r, d, arm, 5000)
                s0, r0 = p0["greedySenderMap"], p0["greedyReceiverMap"]
                s5, r5 = p5["greedySenderMap"], p5["greedyReceiverMap"]
                ci = cs = cb = cf = cab = 0
                for t in range(8):
                    init_ok = (r0[s0[t]] == t)
                    final_ok = (r5[s5[t]] == t)
                    both_rw = (s5[t] != s0[t]) and (r5[s5[t]] != r0[s5[t]])
                    if both_rw:
                        cab += 1
                    if not final_ok:
                        cf += 1
                    elif init_ok:
                        ci += 1
                    elif both_rw:
                        cb += 1
                    else:
                        cs += 1
                assert ci + cs + cb + cf == 8
                totals["initiallyCompatible"] += ci
                totals["becameCompat_singleSide"] += cs
                totals["becameCompat_bothSides"] += cb
                totals["stillConflict"] += cf
                totals["bothSidesRewroteTarget"] += cab
                d_vals["init"].append(ci / 8.0)
                d_vals["single"].append(cs / 8.0)
                d_vals["both"].append(cb / 8.0)
                d_vals["conf"].append(cf / 8.0)
                d_vals["any_both"].append(cab / 8.0)
                d_vals["wh"].append(p5["returnToOriginal"]["worstSideGreedy"])
                d_vals["mh"].append(p5["returnToOriginal"]["meanRetentionGreedy"])
                d_vals["ws"].append(p5["returnToOriginal"]["worstSide"])
                d_vals["ms"].append(p5["returnToOriginal"]["meanRetention"])
                d_vals["ns"].append(p5["analytical"])
            c_init.append(st.mean(d_vals["init"]))
            c_single.append(st.mean(d_vals["single"]))
            c_both.append(st.mean(d_vals["both"]))
            c_conf.append(st.mean(d_vals["conf"]))
            c_any_both_rew.append(st.mean(d_vals["any_both"]))
            w_hard.append(st.mean(d_vals["wh"]))
            m_hard.append(st.mean(d_vals["mh"]))
            w_soft.append(st.mean(d_vals["ws"]))
            m_soft.append(st.mean(d_vals["ms"]))
            n_soft.append(st.mean(d_vals["ns"]))

        gap_w_hard = [dp_w_pair[i] - w_hard[i] for i in range(20)]
        gap_m_hard = [dp_m_pair[i] - m_hard[i] for i in range(20)]
        by_arm[arm] = {
            "targetTotalsOf320": totals,
            "rates": {
                "initiallyCompatible": mean_ci_t19(c_init),
                "becameCompat_singleSide": mean_ci_t19(c_single),
                "becameCompat_bothSides": mean_ci_t19(c_both),
                "stillConflict": mean_ci_t19(c_conf),
                "bothSidesRewroteAnyTarget": mean_ci_t19(c_any_both_rew),
            },
            "actualVsFrontier": {
                "N_soft": mean_ci_t19(n_soft),
                "W_soft": mean_ci_t19(w_soft),
                "W_greedy": mean_ci_t19(w_hard),
                "M_soft": mean_ci_t19(m_soft),
                "M_greedy": mean_ci_t19(m_hard),
                "frontierMinusActualW_greedy": mean_ci_t19(gap_w_hard),
                "frontierMinusActualM_greedy": mean_ci_t19(gap_m_hard),
                "wCaptureRatioOfFrontier": st.mean(w_hard) / st.mean(dp_w_pair),
                "mCaptureRatioOfFrontier": st.mean(m_hard) / st.mean(dp_m_pair),
            },
        }

    return {
        "schemaVersion": "y1-recoding-and-frontier-v1",
        "exploratory": True,
        "sourceRun": (
            run_dir.resolve().relative_to(ROOT.resolve()).as_posix()
            if run_dir.resolve().is_relative_to(ROOT.resolve())
            else str(run_dir).replace("\\", "/")
        ),
        "dpK4BruteForceCrossCheck": bf_check,
        "informedOfflineBijectionFrontierK8": {
            "maxW": mean_ci_t19(dp_w_pair),
            "maxM": mean_ci_t19(dp_m_pair),
            "jointlyAttainableDirsOf40": dp_joint_dirs,
            "note": "Offline informed DP upper reference over all 8!=40,320 perfect bijections; NEVER enters training.",
        },
        "byArmAt5000": by_arm,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Y1 Target-Level Recoding & 8! DP Frontier")
    ap.add_argument("--run-dir", default=str(ROOT / "runs" / "024"))
    ap.add_argument("--arms", default="UL_S,SH_S,P50,P70")
    ap.add_argument("--out", default=str(ROOT / "reports" / "y1_recoding_and_frontier.json"))
    args = ap.parse_args()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    res = analyze_y1(Path(args.run_dir), arms)
    fr = res["informedOfflineBijectionFrontierK8"]
    print(f"=== Y1 Recoding & 8! DP Frontier (K=4 brute-force check: {res['dpK4BruteForceCrossCheck']['trials']}/100 exact) ===")
    print(f"Informed 8! Frontier: maxW={fr['maxW']['mean']*100:.2f}%, maxM={fr['maxM']['mean']*100:.2f}%, joint={fr['jointlyAttainableDirsOf40']}/40")
    for a, obj in res["byArmAt5000"].items():
        t = obj["targetTotalsOf320"]
        av = obj["actualVsFrontier"]
        print(
            f"  {a:4s}: init={t['initiallyCompatible']:3d} single={t['becameCompat_singleSide']:3d} "
            f"both={t['becameCompat_bothSides']:3d} conf={t['stillConflict']:3d} (of 320) | "
            f"W_greedy={av['W_greedy']['mean']*100:5.2f}% ({av['wCaptureRatioOfFrontier']*100:5.1f}% of frontier) "
            f"| M_greedy={av['M_greedy']['mean']*100:5.2f}% ({av['mCaptureRatioOfFrontier']*100:5.1f}%)"
        )
    op = Path(args.out)
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[WRITE] {op}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
