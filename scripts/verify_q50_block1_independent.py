"""
SignalLab v0.7.0 Q50: Pre-Registered Standalone Independent Verifier for Block I (P50 vs UL_S).

- Pure Python stdlib ONLY (zero imports from report.py; works under `python -S`).
- Frozen BEFORE any formal Block I record is generated.
- Strictly READ-ONLY unless `--out` / `--pairs-csv` are explicitly passed.
- Directly recomputes N, S, R, M, W from raw saved logits & T(p) at ep=5000 and ep=15000 (verifying <1e-12 match),
  enforces W = min(S, R) inside each direction first, checks cross-arm RNG parity, zero-drift on UL_S,
  computes primary P50 - UL_S dual gates + low-score risk check, LOPO across all 20 subsets,
  worst-3 pairs & failure conflict autopsy (co-rewriting same targets), weighted decision tables (M & W),
  and secondary contrasts (M, S, R, P50-E, P70-P50, pre-swap reverse initial compatibility).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics as st
from pathlib import Path

if not __debug__:
    raise RuntimeError("Run without -O so all assertions execute.")

ROOT = Path(__file__).resolve().parent.parent
T_CRIT_19 = 2.093024054408263  # exact two-sided 95% Student-t critical value, df=19


def softmax_mat(logits: list[list[float]]) -> list[list[float]]:
    out = []
    for row in logits:
        mx = max(row)
        ex = [math.exp(v - mx) for v in row]
        sm = sum(ex)
        out.append([v / sm for v in ex])
    return out


def analytic_acc(S: list[list[float]], R: list[list[float]], noise_p: float) -> float:
    K = len(S[0])
    stay = 1.0 - noise_p
    flip = (noise_p / (K - 1.0)) if K > 1 else 0.0
    tot = 0.0
    for t in range(8):
        s_row = S[t]
        for m_recv in range(K):
            p_recv = 0.0
            for m_sent in range(K):
                p_recv += s_row[m_sent] * (stay if m_sent == m_recv else flip)
            tot += p_recv * R[m_recv][t]
    return tot / 8.0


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


def t_crit_for_df(df: int) -> float:
    # Exact df=18 for LOPO (n=19) and df=19 for full (n=20)
    if df == 19:
        return T_CRIT_19
    if df == 18:
        return 2.10092204024096
    raise ValueError(f"Unsupported df={df}")


def mean_ci_lopo19(vals: list[float]) -> dict:
    n = len(vals)
    assert n == 19
    m = st.mean(vals)
    sd = st.stdev(vals)
    half = t_crit_for_df(18) * sd / math.sqrt(n)
    return {"mean": m, "ci95Low": m - half, "ci95High": m + half}


def diff_lists(a: list[float], b: list[float]) -> list[float]:
    assert len(a) == len(b)
    return [u - v for u, v in zip(a, b)]


def get_pt(rec: dict, d: str, arm: str, ep: int) -> dict:
    for p in rec["directions"][d]["arms"][arm]["checkpoints"]:
        if p["episodes"] == ep:
            return p
    raise KeyError(f"Missing ep={ep} for pair={rec['pairIndex']} {d} {arm}")


def verify_and_analyze_block1(run_dir: Path, expected_cfg_path: Path | None = None) -> tuple[dict, list[dict]]:
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    store = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    spec = manifest["effectiveSpec"]
    assert store["planHash"] == manifest["planHash"]
    if expected_cfg_path is not None:
        exp_cfg = json.loads(expected_cfg_path.read_text(encoding="utf-8"))
        assert spec["baseSeedA"] == exp_cfg["baseSeedA"] and spec["baseSeedB"] == exp_cfg["baseSeedB"]
        assert spec["arms"] == exp_cfg["arms"]
        assert spec["K"] == exp_cfg["K"] and abs(spec["noiseP"] - exp_cfg["noiseP"]) < 1e-12

    rows = sorted(store["records"].values(), key=lambda r: r["pairIndex"])
    assert [r["pairIndex"] for r in rows] == list(range(20)), "Block I must have exactly 20 pairs 0..19"
    noise_p = float(spec["noiseP"])
    arms = list(spec["arms"])
    cps = list(spec["checkpoints"])

    # Independent raw-logits verification & zero-drift / RNG alignment checks
    logits_max_err = 0.0
    for idx, r in enumerate(rows):
        assert r["seedA"] == spec["baseSeedA"] + idx * spec["seedStep"]
        assert r["seedB"] == spec["baseSeedB"] + idx * spec["seedStep"]
        for d in ("AB", "BA"):
            do = r["directions"][d]
            r_partner = softmax_mat(do["frozenOrigSenderPartnerReceiverLogits"])
            s_partner = softmax_mat(do["frozenOrigReceiverPartnerSenderLogits"])
            for ep in cps:
                assert len({get_pt(r, d, a, ep)["rngState"] for a in arms}) == 1, f"RNG divergence pair {idx} {d} ep {ep}"
            for a in arms:
                ao = do["arms"][a]
                if a == "UL_S":
                    assert ao["finalReceiverFingerprint"] == do["swappedInitReceiverFingerprint"], "UL_S frozen receiver drifted!"
                for ep_str, lg in ao.get("savedLogits", {}).items():
                    ep_int = int(ep_str)
                    pt = get_pt(r, d, a, ep_int)
                    Sm = softmax_mat(lg["sender"])
                    Rm = softmax_mat(lg["receiver"])
                    n_re = analytic_acc(Sm, Rm, noise_p)
                    s_re = analytic_acc(Sm, r_partner, noise_p)
                    r_re = analytic_acc(s_partner, Rm, noise_p)
                    m_re = 0.5 * (s_re + r_re)
                    w_re = min(s_re, r_re)
                    err = max(
                        abs(n_re - pt["analytical"]),
                        abs(s_re - pt["returnToOriginal"]["senderBack"]),
                        abs(r_re - pt["returnToOriginal"]["receiverBack"]),
                        abs(m_re - pt["returnToOriginal"]["meanRetention"]),
                        abs(w_re - pt["returnToOriginal"]["worstSide"]),
                    )
                    logits_max_err = max(logits_max_err, err)
                    assert err <= 1e-12, f"Raw-logits mismatch pair={idx} {d} {a} ep={ep_int}: {err}"

    def extract_arm_series(arm: str, ep: int) -> dict[str, list[float]]:
        out = {k: [] for k in ("N", "M", "S", "R", "W", "N_greedy", "W_greedy")}
        dir_w_all = []
        any_dir_le = 0
        pair_w_le = 0
        for r in rows:
            ab = get_pt(r, "AB", arm, ep)
            ba = get_pt(r, "BA", arm, ep)
            w_ab = min(ab["returnToOriginal"]["senderBack"], ab["returnToOriginal"]["receiverBack"])
            w_ba = min(ba["returnToOriginal"]["senderBack"], ba["returnToOriginal"]["receiverBack"])
            assert abs(w_ab - ab["returnToOriginal"]["worstSide"]) <= 1e-12
            assert abs(w_ba - ba["returnToOriginal"]["worstSide"]) <= 1e-12
            dir_w_all.extend([w_ab, w_ba])
            if min(w_ab, w_ba) <= 0.125:
                any_dir_le += 1
            if 0.5 * (w_ab + w_ba) <= 0.125:
                pair_w_le += 1
            out["N"].append(0.5 * (ab["analytical"] + ba["analytical"]))
            out["M"].append(0.5 * (ab["returnToOriginal"]["meanRetention"] + ba["returnToOriginal"]["meanRetention"]))
            out["S"].append(0.5 * (ab["returnToOriginal"]["senderBack"] + ba["returnToOriginal"]["senderBack"]))
            out["R"].append(0.5 * (ab["returnToOriginal"]["receiverBack"] + ba["returnToOriginal"]["receiverBack"]))
            out["W"].append(0.5 * (w_ab + w_ba))
            out["N_greedy"].append(0.5 * (ab["greedy"] + ba["greedy"]))
            out["W_greedy"].append(0.5 * (ab["returnToOriginal"]["worstSideGreedy"] + ba["returnToOriginal"]["worstSideGreedy"]))
        out["dirW_all40"] = dir_w_all
        out["pairMeanWLeChance"] = pair_w_le
        out["anyDirWLeChance"] = any_dir_le
        out["totalDirsWLeChance"] = sum(v <= 0.125 for v in dir_w_all)
        out["globalWorstDirW"] = min(dir_w_all)
        return out

    by_arm_5k = {}
    by_arm_15k = {}
    raw_5k = {}
    for a in arms:
        s5 = extract_arm_series(a, 5000)
        s15 = extract_arm_series(a, 15000)
        raw_5k[a] = s5
        by_arm_5k[a] = {
            "N": mean_ci_t19(s5["N"]),
            "M": mean_ci_t19(s5["M"]),
            "S": mean_ci_t19(s5["S"]),
            "R": mean_ci_t19(s5["R"]),
            "W": mean_ci_t19(s5["W"]),
            "N_greedy": mean_ci_t19(s5["N_greedy"]),
            "W_greedy": mean_ci_t19(s5["W_greedy"]),
            "pairMeanWLeChanceOf20": s5["pairMeanWLeChance"],
            "anyDirWLeChanceOf20": s5["anyDirWLeChance"],
            "totalDirsWLeChanceOf40": s5["totalDirsWLeChance"],
            "globalWorstDirW": s5["globalWorstDirW"],
        }
        by_arm_15k[a] = {
            "N": mean_ci_t19(s15["N"]),
            "M": mean_ci_t19(s15["M"]),
            "S": mean_ci_t19(s15["S"]),
            "R": mean_ci_t19(s15["R"]),
            "W": mean_ci_t19(s15["W"]),
            "pairMeanWLeChanceOf20": s15["pairMeanWLeChance"],
            "anyDirWLeChanceOf20": s15["anyDirWLeChance"],
            "totalDirsWLeChanceOf40": s15["totalDirsWLeChance"],
        }

    # Primary confirmatory test: P50 - UL_S at 5,000 ep
    d_n = diff_lists(raw_5k["P50"]["N"], raw_5k["UL_S"]["N"])
    d_w = diff_lists(raw_5k["P50"]["W"], raw_5k["UL_S"]["W"])
    d_m = diff_lists(raw_5k["P50"]["M"], raw_5k["UL_S"]["M"])
    d_s = diff_lists(raw_5k["P50"]["S"], raw_5k["UL_S"]["S"])
    d_r = diff_lists(raw_5k["P50"]["R"], raw_5k["UL_S"]["R"])
    g1 = mean_ci_t19(d_n)
    g2 = mean_ci_t19(d_w)
    g1_pass = bool(g1["ci95Low"] > -0.03)
    g2_pass = bool(g2["ci95Low"] > 0.05)
    both_gates_pass = g1_pass and g2_pass

    risk_pair_ok = raw_5k["P50"]["pairMeanWLeChance"] <= 3
    risk_any_lt_uls = raw_5k["P50"]["anyDirWLeChance"] < raw_5k["UL_S"]["anyDirWLeChance"]
    risk_pass = bool(risk_pair_ok and risk_any_lt_uls)

    # LOPO stability across all 20 leave-one-pair-out subsets
    lopo_g1_min_low = float("inf")
    lopo_g2_min_low = float("inf")
    lopo_pass_count = 0
    for drop_i in range(20):
        sub_n = [d_n[j] for j in range(20) if j != drop_i]
        sub_w = [d_w[j] for j in range(20) if j != drop_i]
        sn = mean_ci_lopo19(sub_n)
        sw = mean_ci_lopo19(sub_w)
        lopo_g1_min_low = min(lopo_g1_min_low, sn["ci95Low"])
        lopo_g2_min_low = min(lopo_g2_min_low, sw["ci95Low"])
        if sn["ci95Low"] > -0.03 and sw["ci95Low"] > 0.05:
            lopo_pass_count += 1

    # Secondary contrasts: P50 - E, P70 - P50, P50 - SH_S
    secondary = {
        "P50_minus_UL_S_full": {
            "N": g1, "W": g2, "M": mean_ci_t19(d_m), "S": mean_ci_t19(d_s), "R": mean_ci_t19(d_r),
        },
        "P50_minus_E": {k: mean_ci_t19(diff_lists(raw_5k["P50"][k], raw_5k["E"][k])) for k in ("N", "M", "S", "R", "W")},
        "P70_minus_P50": {k: mean_ci_t19(diff_lists(raw_5k["P70"][k], raw_5k["P50"][k])) for k in ("N", "M", "S", "R", "W")},
        "P50_minus_SH_S": {k: mean_ci_t19(diff_lists(raw_5k["P50"][k], raw_5k["SH_S"][k])) for k in ("N", "M", "S", "R", "W")},
    }

    # Weighted decision tables at 5k under BOTH M and W (orig weight = 0, 25, 50, 75, 100%)
    weights = [0.0, 0.25, 0.50, 0.75, 1.0]
    weighted_M = {}
    weighted_W = {}
    for a in arms:
        weighted_M[a] = {f"{int(w*100)}%": st.mean([(1 - w) * n + w * m for n, m in zip(raw_5k[a]["N"], raw_5k[a]["M"])]) for w in weights}
        weighted_W[a] = {f"{int(w*100)}%": st.mean([(1 - w) * n + w * ww for n, ww in zip(raw_5k[a]["N"], raw_5k[a]["W"])]) for w in weights}

    # Per-pair table + worst-3 P50 pairs & conflict/co-rewriting autopsy + pre-swap reverse compatibility
    pair_rows = []
    low_score_cases = []
    for i, r in enumerate(rows):
        ab_p50 = get_pt(r, "AB", "P50", 5000)
        ba_p50 = get_pt(r, "BA", "P50", 5000)
        ab_uls = get_pt(r, "AB", "UL_S", 5000)
        ba_uls = get_pt(r, "BA", "UL_S", 5000)
        rev_compat_ab = get_pt(r, "BA", "A", 0)["analytical"]
        rev_compat_ba = get_pt(r, "AB", "A", 0)["analytical"]

        # Co-rewriting count: how many targets t had BOTH sender changed argmax AND receiver changed argmax for t's final symbol
        co_rewrite_dirs = {}
        for d in ("AB", "BA"):
            p0 = get_pt(r, d, "P50", 0)
            p5 = get_pt(r, d, "P50", 5000)
            s_changed = [t for t in range(8) if p5["greedySenderMap"][t] != p0["greedySenderMap"][t]]
            r_changed_syms = {m for m in range(8) if p5["greedyReceiverMap"][m] != p0["greedyReceiverMap"][m]}
            both_changed = [t for t in s_changed if p5["greedySenderMap"][t] in r_changed_syms]
            co_rewrite_dirs[d] = {
                "senderChangedTargets": len(s_changed),
                "receiverChangedSymbols": len(r_changed_syms),
                "bothSidesRewroteSameTargetCount": len(both_changed),
                "W_5k": p5["returnToOriginal"]["worstSide"],
                "S_5k": p5["returnToOriginal"]["senderBack"],
                "R_5k": p5["returnToOriginal"]["receiverBack"],
                "N_5k": p5["analytical"],
            }
            if p5["returnToOriginal"]["worstSide"] <= 0.125:
                low_score_cases.append({
                    "pairIndex": i, "seedA": r["seedA"], "seedB": r["seedB"], "direction": d,
                    **co_rewrite_dirs[d],
                    "reverseInitCompat": rev_compat_ab if d == "AB" else rev_compat_ba,
                })

        pair_rows.append({
            "pairIndex": i,
            "seedA": r["seedA"],
            "seedB": r["seedB"],
            "pretrainAA": r["pretrainCross"]["AA"],
            "pretrainBB": r["pretrainCross"]["BB"],
            "initCrossMean": 0.5 * (r["pretrainCross"]["AB"] + r["pretrainCross"]["BA"]),
            "P50_N_5k": raw_5k["P50"]["N"][i],
            "P50_M_5k": raw_5k["P50"]["M"][i],
            "P50_S_5k": raw_5k["P50"]["S"][i],
            "P50_R_5k": raw_5k["P50"]["R"][i],
            "P50_W_5k": raw_5k["P50"]["W"][i],
            "P50_W_AB": ab_p50["returnToOriginal"]["worstSide"],
            "P50_W_BA": ba_p50["returnToOriginal"]["worstSide"],
            "UL_S_N_5k": raw_5k["UL_S"]["N"][i],
            "UL_S_M_5k": raw_5k["UL_S"]["M"][i],
            "UL_S_W_5k": raw_5k["UL_S"]["W"][i],
            "UL_S_W_AB": ab_uls["returnToOriginal"]["worstSide"],
            "UL_S_W_BA": ba_uls["returnToOriginal"]["worstSide"],
            "diff_N_P50_minus_UL_S": d_n[i],
            "diff_W_P50_minus_UL_S": d_w[i],
            "E_N_5k": raw_5k["E"]["N"][i],
            "E_W_5k": raw_5k["E"]["W"][i],
            "P70_N_5k": raw_5k["P70"]["N"][i],
            "P70_W_5k": raw_5k["P70"]["W"][i],
            "P50_coRewrite_AB": co_rewrite_dirs["AB"]["bothSidesRewroteSameTargetCount"],
            "P50_coRewrite_BA": co_rewrite_dirs["BA"]["bothSidesRewroteSameTargetCount"],
        })

    worst3_p50 = sorted(pair_rows, key=lambda x: x["P50_W_5k"])[:3]
    worst3_diff_w = sorted(pair_rows, key=lambda x: x["diff_W_P50_minus_UL_S"])[:3]

    verdict = "CONFIRMED_BILATERAL_BALANCE" if both_gates_pass else "UNCONFIRMED_GATE_FAILED"
    risk_badge = "PASSED_LOW_SCORE_RISK_CHECK" if risk_pass else "FAILED_LOW_SCORE_RISK_CHECK"

    report = {
        "schemaVersion": "q50-block1-p50-confirm-v1",
        "method": "standalone_stdlib_read_only_raw_logits_verified",
        "sourceRun": (
            run_dir.resolve().relative_to(ROOT.resolve()).as_posix()
            if run_dir.resolve().is_relative_to(ROOT.resolve())
            else str(run_dir).replace("\\", "/")
        ),
        "planHash": manifest["planHash"],
        "rawLogitsMaxAbsError": logits_max_err,
        "primaryComparison": "P50 - UL_S @ 5000 ep (n=20 pairs, df=19)",
        "verdict": verdict,
        "riskCheckBadge": risk_badge,
        "dualGatesAt5000": {
            "gate1_N_P50_minus_UL_S": g1,
            "gate1Threshold": -0.03,
            "gate1Passed": g1_pass,
            "gate2_W_P50_minus_UL_S": g2,
            "gate2Threshold": 0.05,
            "gate2Passed": g2_pass,
            "bothGatesPassed": both_gates_pass,
        },
        "lowScoreRiskCheckAt5000": {
            "P50_pairMeanWLeChanceOf20": raw_5k["P50"]["pairMeanWLeChance"],
            "pairMeanThresholdMax": 3,
            "pairMeanCheckPassed": risk_pair_ok,
            "P50_anyDirWLeChanceOf20": raw_5k["P50"]["anyDirWLeChance"],
            "UL_S_anyDirWLeChanceOf20": raw_5k["UL_S"]["anyDirWLeChance"],
            "anyDirStrictLtBaselinePassed": risk_any_lt_uls,
            "P50_totalDirsWLeChanceOf40": raw_5k["P50"]["totalDirsWLeChance"],
            "UL_S_totalDirsWLeChanceOf40": raw_5k["UL_S"]["totalDirsWLeChance"],
            "riskCheckPassed": risk_pass,
        },
        "lopoSensitivity": {
            "subsetsPassingBothGatesOf20": lopo_pass_count,
            "minGate1Ci95Low": lopo_g1_min_low,
            "minGate2Ci95Low": lopo_g2_min_low,
        },
        "byArmAt5000": by_arm_5k,
        "byArmAt15000": by_arm_15k,
        "secondaryContrastsAt5000": secondary,
        "weightedTablesAt5000": {"byM": weighted_M, "byW": weighted_W},
        "worst3PairsByP50_W": worst3_p50,
        "worst3PairsByDiffW": worst3_diff_w,
        "p50LowScoreDirectionsLeChance": low_score_cases,
    }
    return report, pair_rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Q50 Independent Read-Only Verifier for Block I (P50 vs UL_S)")
    ap.add_argument("--run-dir", default=str(ROOT / "runs" / "024"))
    ap.add_argument("--config", default=str(ROOT / "configs" / "v070_block1_p50_confirm.json"))
    ap.add_argument("--out", default="", help="Optional JSON output path (read-only if omitted)")
    ap.add_argument("--pairs-csv", default="", help="Optional per-pair CSV output path")
    args = ap.parse_args()

    rep, pair_rows = verify_and_analyze_block1(Path(args.run_dir), Path(args.config) if args.config else None)
    g1 = rep["dualGatesAt5000"]["gate1_N_P50_minus_UL_S"]
    g2 = rep["dualGatesAt5000"]["gate2_W_P50_minus_UL_S"]
    rk = rep["lowScoreRiskCheckAt5000"]
    print(f"=== Q50 Block I Independent Verification ({rep['verdict']} | {rep['riskCheckBadge']}) ===")
    print(f"Raw-logits exact recompute max|err| = {rep['rawLogitsMaxAbsError']:.3e}")
    print(f"Gate 1 (N P50-UL_S > -3pp): {g1['mean']*100:+.2f}pp [{g1['ci95Low']*100:+.2f}, {g1['ci95High']*100:+.2f}] (+{g1['posCount']}/-{g1['negCount']}) -> {'PASS' if rep['dualGatesAt5000']['gate1Passed'] else 'FAIL'}")
    print(f"Gate 2 (W P50-UL_S > +5pp): {g2['mean']*100:+.2f}pp [{g2['ci95Low']*100:+.2f}, {g2['ci95High']*100:+.2f}] (+{g2['posCount']}/-{g2['negCount']}) -> {'PASS' if rep['dualGatesAt5000']['gate2Passed'] else 'FAIL'}")
    print(f"Risk Check: pairMeanW<=12.5% = {rk['P50_pairMeanWLeChanceOf20']}/20 (<=3), anyDir<=12.5% = {rk['P50_anyDirWLeChanceOf20']}/20 vs UL_S {rk['UL_S_anyDirWLeChanceOf20']}/20 -> {'PASS' if rk['riskCheckPassed'] else 'FAIL'}")
    print(f"LOPO both-gates pass: {rep['lopoSensitivity']['subsetsPassingBothGatesOf20']}/20 (min G1 low={rep['lopoSensitivity']['minGate1Ci95Low']*100:+.2f}pp, min G2 low={rep['lopoSensitivity']['minGate2Ci95Low']*100:+.2f}pp)")

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[WRITE] {out_p}")
    if args.pairs_csv:
        csv_p = Path(args.pairs_csv)
        csv_p.parent.mkdir(parents=True, exist_ok=True)
        with open(csv_p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(pair_rows[0].keys()))
            w.writeheader()
            w.writerows(pair_rows)
        print(f"[WRITE] {csv_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
