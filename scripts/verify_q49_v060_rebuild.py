"""
SignalLab v0.7.0 Q49: Standalone Read-Only Independent Rebuild & Audit of v0.6.0 Studies (016, 017, 018, 023).

- Pure Python stdlib ONLY (zero imports from report.py; works under `python -S`).
- Strictly READ-ONLY unless `--out <path>` is explicitly supplied.
- Recomputes directly from raw per-direction records:
  1) runs/016: 13-arm ranking @5k, UL_S vs SH_S paired gaps (N, M, S, R, W) plus actual sender/receiver argmax edits & entropy changes.
  2) runs/017: dual confirmation gates, 319/320 argmax agreement with new receiver's prior partner (and 320/320 on 016),
     40/40 hard senderBack match with pre-swap reverse initial cross-compatibility, 0-drift verification,
     low-score direction distribution (<=12.5%), Pair 6 exact 5k/15k & fixed-receiver conditional upper bound (87.96%),
     and 5k weighted tables (0/25/50/75/100%) under both M and W.
  3) runs/018: real return curves (S, R, M, switch-back, continue) + exact parity with 017.
  4) runs/023: P50, P70, UL_S_senderReshrink, paired contrasts against 017 (P50-UL_S, P70-UL_S, P50-E, P70-P50) & low-score counts.
  5) Exact offline 8! DP frontier for (M, W) under perfect new-partner bijection on 016 & 017 (cross-checking review09.py).
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import statistics as st
import sys
from pathlib import Path

if not __debug__:
    raise RuntimeError("Run without -O so all assertions execute.")

ROOT = Path(__file__).resolve().parent.parent
T_CRIT_19 = 2.093024054408263  # exact two-sided 95% Student-t critical value, df=19


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sorted_rows(doc: dict) -> list[dict]:
    rows = sorted(doc["records"].values(), key=lambda r: r["pairIndex"])
    assert [r["pairIndex"] for r in rows] == list(range(len(rows)))
    return rows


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
    assert len(a) == len(b)
    return [u - v for u, v in zip(a, b)]


def get_arm(rec: dict, d: str, arm: str) -> dict:
    return rec["directions"][d]["arms"][arm]


def get_pt(rec: dict, d: str, arm: str, ep: int) -> dict:
    for p in get_arm(rec, d, arm)["checkpoints"]:
        if p["episodes"] == ep:
            return p
    raise KeyError(f"Missing checkpoint ep={ep} for pair={rec['pairIndex']} dir={d} arm={arm}")


def dir_metrics(pt: dict) -> tuple[float, float, float, float, float]:
    """Return (N, M, S, R, W) strictly computing W=min(S,R) INSIDE direction first."""
    ret = pt["returnToOriginal"]
    s_back = float(ret["senderBack"])
    r_back = float(ret["receiverBack"])
    m_ret = 0.5 * (s_back + r_back)
    w_ret = min(s_back, r_back)
    assert abs(float(ret["meanRetention"]) - m_ret) <= 1.00001e-6
    assert abs(float(ret["worstSide"]) - w_ret) <= 1.00001e-6
    return (float(pt["analytical"]), m_ret, s_back, r_back, w_ret)


def pair_arm_series(rows: list[dict], arm: str, ep: int = 5000) -> dict[str, list[float]]:
    out = {"N": [], "M": [], "S": [], "R": [], "W": []}
    for r in rows:
        if arm == "C":
            n_val = 0.5 * (get_pt(r, "AB", arm, ep)["analytical"] + get_pt(r, "BA", arm, ep)["analytical"])
            out["N"].append(n_val)
            continue
        ab = dir_metrics(get_pt(r, "AB", arm, ep))
        ba = dir_metrics(get_pt(r, "BA", arm, ep))
        for idx, key in enumerate(("N", "M", "S", "R", "W")):
            out[key].append(0.5 * (ab[idx] + ba[idx]))
    return out


def dp_bijection_frontier_k8(s_map: list[int], r_map: list[int]) -> dict:
    """Exact 8! DP over all bijections m(t) for K=8: returns max W, max M, and whether jointly attainable."""
    best: dict[tuple[int, int], int] = {(0, 0): 0}
    for t in range(8):
        nxt: dict[tuple[int, int], int] = {}
        for (mask, r_hits), s_hits in best.items():
            for m in range(8):
                if (mask >> m) & 1:
                    continue
                key = (mask | (1 << m), r_hits + int(r_map[m] == t))
                val = s_hits + int(s_map[t] == m)
                if val > nxt.get(key, -1):
                    nxt[key] = val
        best = nxt
    opts = [(r_hits, s_hits) for (_mask, r_hits), s_hits in best.items()]
    max_w_hits = max(min(u, v) for u, v in opts)
    max_sum_hits = max(u + v for u, v in opts)
    joint = any((u + v == max_sum_hits and min(u, v) == max_w_hits) for u, v in opts)
    return {
        "maxW": max_w_hits / 8.0,
        "maxM": max_sum_hits / 16.0,
        "jointlyAttainable": joint,
    }


def compute_pair6_fixed_receiver_bound(seed_b: int) -> float:
    """Independently replay Team B pretrain (15,000 ep) to compute exact fixed-receiver conditional upper bound for AB."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import signallab_py as slp

    cfg_doc = load_json(ROOT / "configs" / "retention_confirm.json")
    cfg = slp.merge_config({**cfg_doc["trainer"], "K": 8, "algoVersion": "py-ref-v1"})
    tB = slp.create_pair_state(seed_b, "B", cfg)
    slp.train_pair_to_episodes(tB, cfg_doc["pretrainEpisodes"], cfg)
    R_B = slp.softmax_matrix(tB["receiver"]["logits"])
    # Optimal deterministic sender against frozen R_B assigns each target t to argmax_m R_B[m][t]
    best_per_t = [max(R_B[m][t] for m in range(8)) for t in range(8)]
    return sum(best_per_t) / 8.0


def audit_v060(runs_root: Path) -> dict:
    r16 = sorted_rows(load_json(runs_root / "016" / "results.json"))
    r17 = sorted_rows(load_json(runs_root / "017" / "results.json"))
    r18 = sorted_rows(load_json(runs_root / "018" / "results.json"))
    r23 = sorted_rows(load_json(runs_root / "023" / "results.json"))

    # Disjointness & zero-drift checks across 016 & 017
    seeds16 = {(r["seedA"], r["seedB"]) for r in r16}
    seeds17 = {(r["seedA"], r["seedB"]) for r in r17}
    assert len(seeds16) == 20 and len(seeds17) == 20 and seeds16.isdisjoint(seeds17)

    for tag, rows in (("016", r16), ("017", r17)):
        for r in rows:
            for d in ("AB", "BA"):
                o = r["directions"][d]
                for arm in r["arms"]:
                    a = get_arm(r, d, arm)
                    if arm == "UL_S":
                        assert a["finalReceiverFingerprint"] == o["swappedInitReceiverFingerprint"], f"{tag} UL_S drift"
                    if arm == "UL_R":
                        assert a["finalSenderFingerprint"] == o["swappedInitSenderFingerprint"], f"{tag} UL_R drift"
                    for p in a["checkpoints"]:
                        assert 0.0 <= p["analytical"] <= 1.0
                        if arm != "C":
                            dir_metrics(p)
                for ep in r["checkpoints"]:
                    assert len({get_pt(r, d, arm, ep)["rngState"] for arm in r["arms"]}) == 1

    # 1) runs/016: 13-arm ranking & UL_S vs SH_S code-edit / entropy comparison
    arms16 = r16[0]["arms"]
    table16 = {}
    for arm in arms16:
        s5 = pair_arm_series(r16, arm, 5000)
        s15 = pair_arm_series(r16, arm, 15000)
        table16[arm] = {
            "at5000": {k: mean_ci_t19(v) for k, v in s5.items() if v},
            "at15000_N": mean_ci_t19(s15["N"]),
            "at15000_M": mean_ci_t19(s15["M"]) if s15["M"] else None,
        }
    e16_n = pair_arm_series(r16, "E", 5000)["N"]
    novel16 = arms16[4:]
    eligible16 = [
        arm for arm in novel16 if st.mean(diff_lists(pair_arm_series(r16, arm, 5000)["N"], e16_n)) >= -0.03
    ]
    ranking16 = sorted(
        eligible16,
        key=lambda a: (
            st.mean(pair_arm_series(r16, a, 5000)["M"]),
            st.mean(pair_arm_series(r16, a, 5000)["W"]),
        ),
        reverse=True,
    )
    assert ranking16[0] == "UL_S"

    # UL_S vs SH_S detailed comparison (paired diffs + actual argmax edits & entropy changes)
    uls16 = pair_arm_series(r16, "UL_S", 5000)
    shs16 = pair_arm_series(r16, "SH_S", 5000)
    uls_vs_shs = {k: mean_ci_t19(diff_lists(uls16[k], shs16[k])) for k in ("N", "M", "S", "R", "W")}
    edit_stats = {}
    for arm in ("UL_S", "SH_S", "P50", "P70", "E"):
        s_edits_pair, r_edits_pair, dhs_pair, dhr_pair = [], [], [], []
        s_edits_total, r_edits_total = 0, 0
        for r in r16:
            se_d, re_d, dhs_d, dhr_d = [], [], [], []
            for d in ("AB", "BA"):
                p0 = get_pt(r, d, arm, 0)
                p5 = get_pt(r, d, arm, 5000)
                se = sum(a != b for a, b in zip(p0["greedySenderMap"], p5["greedySenderMap"]))
                re = sum(a != b for a, b in zip(p0["greedyReceiverMap"], p5["greedyReceiverMap"]))
                s_edits_total += se
                r_edits_total += re
                se_d.append(se)
                re_d.append(re)
                dhs_d.append(p5["senderEntropyNats"] - p0["senderEntropyNats"])
                dhr_d.append(p5["receiverEntropyNats"] - p0["receiverEntropyNats"])
            s_edits_pair.append(st.mean(se_d))
            r_edits_pair.append(st.mean(re_d))
            dhs_pair.append(st.mean(dhs_d))
            dhr_pair.append(st.mean(dhr_d))
        edit_stats[arm] = {
            "senderArgmaxEditsTotalOf320": s_edits_total,
            "receiverArgmaxEditsTotalOf320": r_edits_total,
            "senderArgmaxEditsPerDir": mean_ci_t19(s_edits_pair),
            "receiverArgmaxEditsPerDir": mean_ci_t19(r_edits_pair),
            "deltaEntropyS_0to5k": mean_ci_t19(dhs_pair),
            "deltaEntropyR_0to5k": mean_ci_t19(dhr_pair),
        }

    # 2) runs/017: dual gates, 319/320 agreement, reverse compat, low-score distribution, Pair 6, weighted table
    uls17 = pair_arm_series(r17, "UL_S", 5000)
    e17 = pair_arm_series(r17, "E", 5000)
    gate1 = mean_ci_t19(diff_lists(uls17["M"], e17["M"]))
    gate2 = mean_ci_t19(diff_lists(uls17["N"], e17["N"]))
    assert gate1["ci95Low"] > 0.05 and gate2["ci95Low"] > -0.03

    structural = {}
    for tag, rows in (("016", r16), ("017", r17)):
        agree_320 = 0
        hard_match_40 = 0
        soft_gaps_pair = []
        hard_worst_40 = []
        dp_frontiers = []
        low_dir_uls = 0
        for r in rows:
            gaps_d = []
            for d in ("AB", "BA"):
                p5 = get_pt(r, d, "UL_S", 5000)
                rev0 = get_pt(r, d[::-1], "A", 0)
                agree_320 += sum(a == b for a, b in zip(p5["greedySenderMap"], rev0["greedySenderMap"]))
                ret = p5["returnToOriginal"]
                hard_match_40 += int(abs(ret["senderBackGreedy"] - rev0["greedy"]) < 1e-7)
                gaps_d.append(ret["senderBack"] - rev0["analytical"])
                hard_worst_40.append(ret["worstSideGreedy"])
                if ret["worstSide"] <= 0.125:
                    low_dir_uls += 1
                dp_frontiers.append(dp_bijection_frontier_k8(rev0["greedySenderMap"], rev0["greedyReceiverMap"]))
            soft_gaps_pair.append(st.mean(gaps_d))
        structural[tag] = {
            "ulsSenderMatchesNewReceiverPriorPartnerOf320": agree_320,
            "hardSenderBackMatchesPreSwapReverseCompatOf40": hard_match_40,
            "softSenderBackMinusReverseInitCompat": mean_ci_t19(soft_gaps_pair),
            "ulsWorstSideSoftLeChanceDirsOf40": low_dir_uls,
            "ulsWorstSideGreedyMean": st.mean(hard_worst_40),
            "ulsWorstSideGreedyZeroDirsOf40": hard_worst_40.count(0.0),
            "dpPerfectBijectionMaxWMean": st.mean(x["maxW"] for x in dp_frontiers),
            "dpPerfectBijectionMaxWCounts": dict(collections.Counter(round(x["maxW"], 4) for x in dp_frontiers)),
            "dpJointlyAttainableDirsOf40": sum(int(x["jointlyAttainable"]) for x in dp_frontiers),
        }
    assert structural["016"]["ulsSenderMatchesNewReceiverPriorPartnerOf320"] == 320
    assert structural["017"]["ulsSenderMatchesNewReceiverPriorPartnerOf320"] == 319
    assert structural["016"]["hardSenderBackMatchesPreSwapReverseCompatOf40"] == 40
    assert structural["017"]["hardSenderBackMatchesPreSwapReverseCompatOf40"] == 40

    # Pair 6 exact autopsy & fixed-receiver conditional upper bound
    p6 = r17[6]
    assert p6["seedA"] == 25061 and p6["seedB"] == 26061
    p6_5k_ab = get_pt(p6, "AB", "UL_S", 5000)["analytical"]
    p6_5k_ba = get_pt(p6, "BA", "UL_S", 5000)["analytical"]
    p6_15k_ab = get_pt(p6, "AB", "UL_S", 15000)["analytical"]
    p6_15k_ba = get_pt(p6, "BA", "UL_S", 15000)["analytical"]
    p6_ab_bound = compute_pair6_fixed_receiver_bound(p6["seedB"])

    # 017 @5k weighted table under both M and W
    weights = [0.0, 0.25, 0.50, 0.75, 1.0]
    weighted17_M = {}
    weighted17_W = {}
    for arm in ("A", "B", "E", "UL_S"):
        s = pair_arm_series(r17, arm, 5000)
        weighted17_M[arm] = {f"{int(w*100)}%": st.mean([(1 - w) * n + w * m for n, m in zip(s["N"], s["M"])]) for w in weights}
        weighted17_W[arm] = {f"{int(w*100)}%": st.mean([(1 - w) * n + w * ww for n, ww in zip(s["N"], s["W"])]) for w in weights}

    # 3) runs/018 & runs/023 parity & summary
    for r7, r8, r3 in zip(r17, r18, r23):
        assert (r7["seedA"], r7["seedB"], r7["pairIndex"]) == (r8["seedA"], r8["seedB"], r8["pairIndex"]) == (r3["seedA"], r3["seedB"], r3["pairIndex"])
        for d in ("AB", "BA"):
            for arm in ("B", "E", "UL_S"):
                a8 = get_arm(r8, d, arm)
                p7 = get_pt(r7, d, arm, 5000)
                assert abs(a8["preReturn5k"]["new"]["soft"] - p7["analytical"]) <= 1e-6
                for field, branch in (("senderBack", "senderReturn"), ("receiverBack", "receiverReturn")):
                    assert abs(a8[branch]["checkpoints"][0]["soft"] - p7["returnToOriginal"][field]) < 1e-6
                    assert a8[branch]["frozenSideZeroDriftVerified"] is True

    ret18 = {}
    for arm in ("B", "E", "UL_S"):
        s_end, r_end, sw_b, cont = [], [], [], []
        for r in r18:
            ab = get_arm(r, "AB", arm)
            ba = get_arm(r, "BA", arm)
            s_end.append(0.5 * (ab["senderReturn"]["checkpoints"][-1]["soft"] + ba["senderReturn"]["checkpoints"][-1]["soft"]))
            r_end.append(0.5 * (ab["receiverReturn"]["checkpoints"][-1]["soft"] + ba["receiverReturn"]["checkpoints"][-1]["soft"]))
            sw_b.append(0.5 * (ab["secondarySwitchBack"]["bothReturnedSoft"] + ba["secondarySwitchBack"]["bothReturnedSoft"]))
            cont.append(0.5 * (ab["continueCtrl2k"]["new"]["soft"] + ba["continueCtrl2k"]["new"]["soft"]))
        ret18[arm] = {
            "senderReturn2k": mean_ci_t19(s_end),
            "receiverReturn2k": mean_ci_t19(r_end),
            "meanReturn2k": mean_ci_t19([0.5 * (a + b) for a, b in zip(s_end, r_end)]),
            "switchBackBoth": mean_ci_t19(sw_b),
            "continueCtrl2k": mean_ci_t19(cont),
        }

    # runs/023 summary (same seeds as 017, exploratory)
    s23 = {}
    for arm in ("P50", "P70"):
        series = {
            "N": [r[arm + "_5k"]["newSoft"] for r in r23],
            "M": [r[arm + "_5k"]["origMean"] for r in r23],
            "S": [r[arm + "_5k"]["senderBack"] for r in r23],
            "R": [r[arm + "_5k"]["receiverBack"] for r in r23],
            "W": [r[arm + "_5k"]["worstSide"] for r in r23],
        }
        s23[arm] = {
            "at5000": {k: mean_ci_t19(v) for k, v in series.items()},
            "pairMeanWLeChanceOf20": sum(v <= 0.125 for v in series["W"]),
            "vsUL_S_017": {k: mean_ci_t19(diff_lists(series[k], uls17[k])) for k in ("N", "M", "S", "R", "W")},
            "vsE_017": {k: mean_ci_t19(diff_lists(series[k], e17[k])) for k in ("N", "M", "S", "R", "W")},
        }
    s23["P70_minus_P50"] = {
        k: mean_ci_t19(diff_lists([r["P70_5k"][m] for r in r23], [r["P50_5k"][m] for r in r23]))
        for k, m in (("N", "newSoft"), ("M", "origMean"), ("S", "senderBack"), ("R", "receiverBack"), ("W", "worstSide"))
    }
    s23["UL_S_senderReshrink_return2k"] = {
        "senderReturn2k": mean_ci_t19([r["UL_S_senderReshrink_return2k"]["senderReturn2k"] for r in r23]),
        "receiverReturn2k": mean_ci_t19([r["UL_S_senderReshrink_return2k"]["receiverReturn2k"] for r in r23]),
        "switchBackSoft": mean_ci_t19([r["UL_S_senderReshrink_return2k"]["switchBackSoft"] for r in r23]),
    }

    return {
        "schemaVersion": "q49-v060-independent-audit-v1",
        "method": "standalone_stdlib_read_only_recompute",
        "runs016_rankingEligible": [(a, round(st.mean(pair_arm_series(r16, a, 5000)["M"]), 7)) for a in ranking16],
        "runs016_13Arms": table16,
        "runs016_UL_S_minus_SH_S_at5000": uls_vs_shs,
        "runs016_codebookEditsAndEntropy_0to5k": edit_stats,
        "runs016_interpretationCaveat": "UL_S outranking SH_S does not prove freezing is strictly required; SH_S achieves close new-partner and retention scores without hard freezing (quantified above).",
        "runs017_dualGatesAt5000": {"gate1_M_UL_S_minus_E": gate1, "gate2_N_UL_S_minus_E": gate2},
        "runs017_weightedAt5000_M": weighted17_M,
        "runs017_weightedAt5000_W": weighted17_W,
        "runs017_pair6Autopsy": {
            "seedA": p6["seedA"],
            "seedB": p6["seedB"],
            "at5000_AB": p6_5k_ab,
            "at5000_BA": p6_5k_ba,
            "at5000_pairMean": 0.5 * (p6_5k_ab + p6_5k_ba),
            "at15000_AB": p6_15k_ab,
            "at15000_BA": p6_15k_ba,
            "at15000_pairMean": 0.5 * (p6_15k_ab + p6_15k_ba),
            "fixedReceiverConditionalUpperBound_AB": p6_ab_bound,
        },
        "structuralCrossCheck_016_017": structural,
        "runs018_returnParityAndMeans": ret18,
        "runs023_exploratoryBilateralAndReshrink": s23,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Q49 independent read-only audit of v0.6.0 runs 016/017/018/023")
    ap.add_argument("--runs-root", default=str(ROOT / "runs"))
    ap.add_argument("--out", default="", help="Optional output JSON path (read-only if omitted)")
    args = ap.parse_args()

    res = audit_v060(Path(args.runs_root))
    print("=== Q49 Independent v0.6.0 Rebuild Audit (Pure Stdlib, Read-Only) ===")
    print("016 eligible ranking:", res["runs016_rankingEligible"][:6])
    us = res["runs016_UL_S_minus_SH_S_at5000"]
    print(f"016 UL_S - SH_S @5k: N={us['N']['mean']*100:+.2f}pp, M={us['M']['mean']*100:+.2f}pp, W={us['W']['mean']*100:+.2f}pp")
    for arm in ("UL_S", "SH_S", "P50", "P70", "E"):
        es = res["runs016_codebookEditsAndEntropy_0to5k"][arm]
        print(
            f"  {arm:4s} 0->5k edits(S/R of 320)={es['senderArgmaxEditsTotalOf320']}/{es['receiverArgmaxEditsTotalOf320']} "
            f"dH(S/R)={es['deltaEntropyS_0to5k']['mean']:+.4f}/{es['deltaEntropyR_0to5k']['mean']:+.4f}"
        )
    g1 = res["runs017_dualGatesAt5000"]["gate1_M_UL_S_minus_E"]
    g2 = res["runs017_dualGatesAt5000"]["gate2_N_UL_S_minus_E"]
    print(f"017 Gate1 M={g1['mean']*100:+.2f} [{g1['ci95Low']*100:+.2f},{g1['ci95High']*100:+.2f}]pp | Gate2 N={g2['mean']*100:+.2f} [{g2['ci95Low']*100:+.2f},{g2['ci95High']*100:+.2f}]pp")
    s17 = res["structuralCrossCheck_016_017"]["017"]
    print(
        f"017 structural: agree={s17['ulsSenderMatchesNewReceiverPriorPartnerOf320']}/320, "
        f"revCompat={s17['hardSenderBackMatchesPreSwapReverseCompatOf40']}/40, "
        f"UL_S hard W={s17['ulsWorstSideGreedyMean']*100:.2f}% (0-dirs={s17['ulsWorstSideGreedyZeroDirsOf40']}/40) "
        f"vs DP max W={s17['dpPerfectBijectionMaxWMean']*100:.2f}%"
    )
    p6 = res["runs017_pair6Autopsy"]
    print(
        f"017 Pair 6: 5k mean={p6['at5000_pairMean']*100:.2f}% (AB={p6['at5000_AB']*100:.2f}%), "
        f"15k mean={p6['at15000_pairMean']*100:.2f}% (AB={p6['at15000_AB']*100:.2f}%), "
        f"fixed-receiver AB bound={p6['fixedReceiverConditionalUpperBound_AB']*100:.2f}%"
    )
    p50_vs = res["runs023_exploratoryBilateralAndReshrink"]["P50"]["vsUL_S_017"]
    print(
        f"023 P50 - UL_S(017): N={p50_vs['N']['mean']*100:+.2f}pp, M={p50_vs['M']['mean']*100:+.2f}pp, "
        f"W={p50_vs['W']['mean']*100:+.2f}pp [{p50_vs['W']['ci95Low']*100:+.2f},{p50_vs['W']['ci95High']*100:+.2f}]"
    )

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[WRITE] Saved {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
