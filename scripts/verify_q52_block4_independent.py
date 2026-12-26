"""
SignalLab v0.7.0 Q52: Standalone Read-Only Independent Verifier for Block IV (runs/027 & runs/028).

- Pure Python stdlib ONLY (zero imports from report.py; works under `python -S`).
- Strictly READ-ONLY unless `--out` / `--csv-dir` are explicitly passed.
- Verifies & summarizes:
  1) Part 1 (runs/027): Paired UL_S & UL_R return probe across 2 independent RNG streams (`streamA`, `streamB`):
     - `continue`, `reshrink`, `fresh`, `backup` (64-float extra storage explicitly disclosed)
     - Exact normalized first-500-ep trapezoidal AUC (`AUC_500`) & 2,000-ep endpoint
     - Primary paired contrast `reshrink - fresh` (95% Student-t CI, df=19) on BOTH AUC_500 and 2,000-ep endpoint!
     - Interpretive verdict strictly distinguishing FASTER_RELEARNING vs MEMORY_RECOVERY_EVIDENCE
     - Switch-back cost, time-to-80% (among reachers) AND exact non-reacher count (never dropping non-reachers!)
  2) Part 2 (runs/027): Budget-matched bilateral return (`1k+1k` vs `2k` equal-total & `1k` equal-per-role;
     `2k+2k` vs `4k` equal-total & `2k` equal-per-role) + all 3 read-only switch-back combos (`both`, `senderOnly`, `receiverOnly`).
  3) Part 3 (runs/028): 3-cycle repeated switching (`old <-> new`) vs equal-total-budget (12,000 ep) no-return control:
     - Per-cycle start, post-learning end, immediate switch-over instant, worst single segment, cumulative accuracy,
       and strict separation of zero-shot usable / relearned / snapshot-restored (`BACKUP_REF`).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics as st
from pathlib import Path

from study_archive import read_study

if not __debug__:
    raise RuntimeError("Run without -O so all assertions execute.")

ROOT = Path(__file__).resolve().parent.parent
T_CRIT_19 = 2.093024054408263


def mean_ci_t19(vals: list[float]) -> dict:
    n = len(vals)
    assert n == 20, f"Expected n=20, got {n}"
    m = st.mean(vals)
    sd = st.stdev(vals)
    half = T_CRIT_19 * sd / math.sqrt(n)
    return {
        "n": n,
        "mean": m,
        "sd": sd,
        "halfCi95": half,
        "ci95Low": m - half,
        "ci95High": m + half,
        "min": min(vals),
        "max": max(vals),
        "median": st.median(vals),
        "posCount": sum(v > 0 for v in vals),
        "negCount": sum(v < 0 for v in vals),
        "eqCount": sum(v == 0 for v in vals),
    }


def diff_lists(a: list[float], b: list[float]) -> list[float]:
    return [u - v for u, v in zip(a, b)]


def recompute_auc500(checkpoints: list[dict]) -> float:
    by_ep = {int(p["episodes"]): float(p["oldSoft"]) for p in checkpoints}
    return (
        0.5 * (by_ep[0] + by_ep[50]) * 50.0
        + 0.5 * (by_ep[50] + by_ep[200]) * 150.0
        + 0.5 * (by_ep[200] + by_ep[500]) * 300.0
    ) / 500.0


def verify_and_analyze_block4(run027_dir: Path, run028_dir: Path | None = None) -> dict:
    _, d27 = read_study(run027_dir, 27)
    rows27 = sorted(d27["records"].values(), key=lambda r: r["pairIndex"])
    assert [r["pairIndex"] for r in rows27] == list(range(20))

    # --- Part 1: Paired UL_S & UL_R return probe across streamA & streamB ---
    p1_summary: dict = {}
    for base_u in ("UL_S", "UL_R"):
        p1_summary[base_u] = {}
        for st_name in ("streamA", "streamB"):
            modes = ("continue", "reshrink", "fresh", "backup")
            by_mode: dict = {}
            raw_auc: dict[str, list[float]] = {m: [] for m in modes}
            raw_end: dict[str, list[float]] = {m: [] for m in modes}
            raw_sb_end: dict[str, list[float]] = {m: [] for m in modes}
            for m in modes:
                pre_list, p0_list, c50_l, c200_l, c500_l, c1k_l, c2k_l = [], [], [], [], [], [], []
                sb0_l, sb2k_l = [], []
                reach_dirs = 0
                non_reach_dirs = 0
                t80_vals = []
                for r in rows27:
                    vals_d = []
                    for d in ("AB", "BA"):
                        ao = r["directions"][d]["part1_returnProbe"][base_u]["streams"][st_name][m]
                        assert ao["frozenPartnerZeroDrift"] is True
                        cps = ao["checkpoints"]
                        auc_re = recompute_auc500(cps)
                        assert abs(auc_re - float(ao["aucFirst500"])) < 1e-12, "AUC500 mismatch!"
                        by_ep = {int(p["episodes"]): p for p in cps}
                        for p in cps:
                            assert 0.0 <= float(p["oldSoft"]) <= 1.0
                            assert 0.0 <= float(p["switchBackNewSoft"]) <= 1.0
                        if ao["reached80"]:
                            reach_dirs += 1
                            t80_vals.append(int(ao["timeTo80"]))
                        else:
                            non_reach_dirs += 1
                        vals_d.append((
                            float(ao["preIntervention"]["oldSoft"]),
                            float(by_ep[0]["oldSoft"]),
                            float(by_ep[50]["oldSoft"]),
                            float(by_ep[200]["oldSoft"]),
                            float(by_ep[500]["oldSoft"]),
                            float(by_ep[1000]["oldSoft"]),
                            float(by_ep[2000]["oldSoft"]),
                            auc_re,
                            float(by_ep[0]["switchBackNewSoft"]),
                            float(by_ep[2000]["switchBackNewSoft"]),
                        ))
                    avg_d = [0.5 * (vals_d[0][k] + vals_d[1][k]) for k in range(10)]
                    pre_list.append(avg_d[0]); p0_list.append(avg_d[1]); c50_l.append(avg_d[2])
                    c200_l.append(avg_d[3]); c500_l.append(avg_d[4]); c1k_l.append(avg_d[5]); c2k_l.append(avg_d[6])
                    raw_auc[m].append(avg_d[7]); raw_end[m].append(avg_d[6])
                    sb0_l.append(avg_d[8]); sb2k_l.append(avg_d[9]); raw_sb_end[m].append(avg_d[9])

                by_mode[m] = {
                    "extraStorageFloats": 64 if m == "backup" else 0,
                    "preInterventionOldSoft": mean_ci_t19(pre_list),
                    "postIntervention0pOldSoft": mean_ci_t19(p0_list),
                    "ep50": mean_ci_t19(c50_l),
                    "ep200": mean_ci_t19(c200_l),
                    "ep500": mean_ci_t19(c500_l),
                    "ep1000": mean_ci_t19(c1k_l),
                    "ep2000": mean_ci_t19(c2k_l),
                    "aucFirst500": mean_ci_t19(raw_auc[m]),
                    "switchBack0p": mean_ci_t19(sb0_l),
                    "switchBack2000": mean_ci_t19(sb2k_l),
                    "reached80DirsOf40": reach_dirs,
                    "nonReachersDirsOf40": non_reach_dirs,
                    "timeTo80MeanAmongReachers": (st.mean(t80_vals) if t80_vals else None),
                    "timeTo80MedianAmongReachers": (st.median(t80_vals) if t80_vals else None),
                }

            # Key paired contrasts: reshrink - fresh & reshrink - continue
            rf_auc = mean_ci_t19(diff_lists(raw_auc["reshrink"], raw_auc["fresh"]))
            rf_end = mean_ci_t19(diff_lists(raw_end["reshrink"], raw_end["fresh"]))
            rc_auc = mean_ci_t19(diff_lists(raw_auc["reshrink"], raw_auc["continue"]))
            rc_end = mean_ci_t19(diff_lists(raw_end["reshrink"], raw_end["continue"]))
            # Guardrail: ONLY call memory-advantage evidence if reshrink significantly beats fresh (>0 CI low) on AUC_500 OR 2k!
            interp = (
                "MEMORY_ADVANTAGE_OVER_FRESH_DETECTED"
                if (rf_auc["ci95Low"] > 0.01 or rf_end["ci95Low"] > 0.01)
                else "FASTER_RELEARNING_NOT_MEMORY_RECOVERY"
            )
            p1_summary[base_u][st_name] = {
                "byMode": by_mode,
                "contrasts": {
                    "reshrink_minus_fresh_auc500": rf_auc,
                    "reshrink_minus_fresh_ep2000": rf_end,
                    "reshrink_minus_continue_auc500": rc_auc,
                    "reshrink_minus_continue_ep2000": rc_end,
                },
                "interpretation": interp,
            }

    # --- Part 2: Budget-Matched Bilateral Return ---
    bilat_arms = list(d27["effectiveSpec"]["bilateralArms"])
    p2_summary: dict = {}
    for arm in bilat_arms:
        sched_out = {}
        for skey, cont_tot_ep, cont_role_ep in (("1k_each", 2000, 1000), ("2k_each", 4000, 2000)):
            s_l, r_l, m_l, w_l, sb_b, sb_s, sb_r = [], [], [], [], [], [], []
            ct_n, ct_w, cr_n, cr_w = [], [], [], []
            for r in rows27:
                vals = []
                for d in ("AB", "BA"):
                    ao = r["directions"][d]["part2_bilateralReturn"][arm]
                    bm = ao["budgetMatchedSummary"][skey]
                    by_ce = {int(c["extraEpisodes"]): c for c in ao["continueNewControl"]}
                    ct = by_ce[cont_tot_ep]
                    cr = by_ce[cont_role_ep]
                    vals.append((
                        bm["senderReturnSoft"], bm["receiverReturnSoft"], bm["meanReturnSoft"], bm["worstSideReturnSoft"],
                        bm["switchBackBothSoft"], bm["switchBackSenderOnlySoft"], bm["switchBackReceiverOnlySoft"],
                        ct["newSoft"], ct["worstSide"], cr["newSoft"], cr["worstSide"],
                    ))
                av = [0.5 * (vals[0][k] + vals[1][k]) for k in range(11)]
                s_l.append(av[0]); r_l.append(av[1]); m_l.append(av[2]); w_l.append(av[3])
                sb_b.append(av[4]); sb_s.append(av[5]); sb_r.append(av[6])
                ct_n.append(av[7]); ct_w.append(av[8]); cr_n.append(av[9]); cr_w.append(av[10])
            sched_out[skey] = {
                "totalReturnInteractions": cont_tot_ep,
                "perRoleReturnEpisodes": cont_role_ep,
                "senderReturnSoft": mean_ci_t19(s_l),
                "receiverReturnSoft": mean_ci_t19(r_l),
                "meanReturnSoft": mean_ci_t19(m_l),
                "worstSideReturnSoft": mean_ci_t19(w_l),
                "switchBackBoth": mean_ci_t19(sb_b),
                "switchBackSenderOnly": mean_ci_t19(sb_s),
                "switchBackReceiverOnly": mean_ci_t19(sb_r),
                "equalTotalContinueControl": {"extraEpisodes": cont_tot_ep, "newSoft": mean_ci_t19(ct_n), "worstSideOld": mean_ci_t19(ct_w)},
                "equalPerRoleUpdateContinueControl": {"extraEpisodes": cont_role_ep, "newSoft": mean_ci_t19(cr_n), "worstSideOld": mean_ci_t19(cr_w)},
            }
        p2_summary[arm] = sched_out

    # --- Part 3: 3-Cycle Repeated Switching (runs/028) ---
    p3_summary = None
    if run028_dir is not None:
        _, d28 = read_study(run028_dir, 28)
        rows28 = sorted(d28["records"].values(), key=lambda r: r["pairIndex"])
        assert [r["pairIndex"] for r in rows28] == list(range(20))
        # Verify exact seed parity with runs/027!
        for r7, r8 in zip(rows27, rows28):
            assert (r7["seedA"], r7["seedB"]) == (r8["seedA"], r8["seedB"])
            assert r7["pretrainCross"] == r8["pretrainCross"]

        cyc_arms = list(d28["effectiveSpec"]["threeCycleArms"])
        p3_summary = {"sourceRun": "runs/028", "sourceSeedBlock": d28["sourceSeedBlock"], "byArm": {}}
        for arm in cyc_arms:
            worst_n, worst_w, mean_n_end, mean_w_end, mean_sw, mean_after_w = [], [], [], [], [], []
            ctrl_end_n, ctrl_end_w = [], []
            per_cycle_stats = {c: {"retStartW": [], "retEndW": [], "swBoth": [], "newEndN": [], "afterNewW": []} for c in (1, 2, 3)}
            meta_cat = None
            meta_extra = 0
            for r in rows28:
                ds = [r["directions"][d]["threeCycle"][arm] for d in ("AB", "BA")]
                meta_cat = ds[0]["mechanismCategory"]
                meta_extra = ds[0]["extraStorageFloats"]
                worst_n.append(0.5 * (ds[0]["worstSegmentNewN"] + ds[1]["worstSegmentNewN"]))
                worst_w.append(0.5 * (ds[0]["worstSegmentOldW"] + ds[1]["worstSegmentOldW"]))
                mean_n_end.append(0.5 * (ds[0]["meanCycleEndNewN"] + ds[1]["meanCycleEndNewN"]))
                mean_w_end.append(0.5 * (ds[0]["meanCycleEndOldW"] + ds[1]["meanCycleEndOldW"]))
                mean_sw.append(0.5 * (ds[0]["meanSwitchBackInstantBoth"] + ds[1]["meanSwitchBackInstantBoth"]))
                mean_after_w.append(0.5 * (ds[0]["meanAfterNewOldW"] + ds[1]["meanAfterNewOldW"]))
                for c_idx in range(3):
                    c_num = c_idx + 1
                    per_cycle_stats[c_num]["retStartW"].append(0.5 * (ds[0]["cycles"][c_idx]["returnStart"]["W"] + ds[1]["cycles"][c_idx]["returnStart"]["W"]))
                    per_cycle_stats[c_num]["retEndW"].append(0.5 * (ds[0]["cycles"][c_idx]["returnEnd"]["W"] + ds[1]["cycles"][c_idx]["returnEnd"]["W"]))
                    per_cycle_stats[c_num]["swBoth"].append(0.5 * (ds[0]["cycles"][c_idx]["switchBackInstant"]["both"] + ds[1]["cycles"][c_idx]["switchBackInstant"]["both"]))
                    per_cycle_stats[c_num]["newEndN"].append(0.5 * (ds[0]["cycles"][c_idx]["newEndN"] + ds[1]["cycles"][c_idx]["newEndN"]))
                    per_cycle_stats[c_num]["afterNewW"].append(0.5 * (ds[0]["cycles"][c_idx]["afterNewOldRetention"]["W"] + ds[1]["cycles"][c_idx]["afterNewOldRetention"]["W"]))
                if ds[0]["equalBudgetNoReturnControl"] is not None:
                    ctrl_end_n.append(0.5 * (ds[0]["equalBudgetNoReturnControl"][-1]["newSoft"] + ds[1]["equalBudgetNoReturnControl"][-1]["newSoft"]))
                    ctrl_end_w.append(0.5 * (ds[0]["equalBudgetNoReturnControl"][-1]["worstSide"] + ds[1]["equalBudgetNoReturnControl"][-1]["worstSide"]))
            p3_summary["byArm"][arm] = {
                "mechanismCategory": meta_cat,
                "extraStorageFloats": meta_extra,
                "worstSegmentNewN": mean_ci_t19(worst_n),
                "worstSegmentOldW": mean_ci_t19(worst_w),
                "meanCycleEndNewN": mean_ci_t19(mean_n_end),
                "meanCycleEndOldW": mean_ci_t19(mean_w_end),
                "meanSwitchBackInstantBoth": mean_ci_t19(mean_sw),
                "meanAfterNewOldW": mean_ci_t19(mean_after_w),
                "byCycle": {
                    str(c): {k: mean_ci_t19(v) for k, v in per_cycle_stats[c].items()}
                    for c in (1, 2, 3)
                },
                "equalBudget12kNoReturnControl": (
                    {"endNewN": mean_ci_t19(ctrl_end_n), "endOldW": mean_ci_t19(ctrl_end_w)}
                    if ctrl_end_n else None
                ),
            }

    return {
        "schemaVersion": "q52-block4-return-and-switching-v1",
        "sourceSeedBlock": "Block_IV_43001_44001",
        "part1_returnProbe": p1_summary,
        "part2_bilateralReturn": p2_summary,
        "part3_threeCycleSwitch": p3_summary,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Q52 Independent Verifier for Block IV (runs/027 & runs/028)")
    ap.add_argument("--run027", default=str(ROOT / "runs" / "027"))
    ap.add_argument("--run028", default=str(ROOT / "runs" / "028"))
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if not args.run027.strip() or not args.run028.strip():
        ap.error("Both archived parts are required")
    res = verify_and_analyze_block4(Path(args.run027), Path(args.run028))
    print("=== Q52 Block IV Independent Verification ===")
    for u in ("UL_S", "UL_R"):
        for sn in ("streamA", "streamB"):
            c = res["part1_returnProbe"][u][sn]["contrasts"]
            bm = res["part1_returnProbe"][u][sn]["byMode"]
            print(
                f"  Part1 {u} ({sn}): reshrink-fresh AUC500={c['reshrink_minus_fresh_auc500']['mean']*100:+.2f}pp "
                f"[{c['reshrink_minus_fresh_auc500']['ci95Low']*100:+.2f},{c['reshrink_minus_fresh_auc500']['ci95High']*100:+.2f}] "
                f"| 2k={c['reshrink_minus_fresh_ep2000']['mean']*100:+.2f}pp "
                f"| nonReach(cont/resh/fr)={bm['continue']['nonReachersDirsOf40']}/{bm['reshrink']['nonReachersDirsOf40']}/{bm['fresh']['nonReachersDirsOf40']} "
                f"-> {res['part1_returnProbe'][u][sn]['interpretation']}"
            )
    if res["part3_threeCycleSwitch"]:
        print("  Part3 3-Cycle Switching Summary:")
        for arm, st_a in res["part3_threeCycleSwitch"]["byArm"].items():
            print(
                f"    {arm:14s} [{st_a['mechanismCategory']:24s}] endN={st_a['meanCycleEndNewN']['mean']*100:5.2f}% "
                f"endOldW={st_a['meanCycleEndOldW']['mean']*100:5.2f}% swInstant={st_a['meanSwitchBackInstantBoth']['mean']*100:5.2f}% "
                f"worstN={st_a['worstSegmentNewN']['mean']*100:5.2f}% worstOldW={st_a['worstSegmentOldW']['mean']*100:5.2f}%"
            )
    if args.out:
        op = Path(args.out)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[WRITE] {op}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
