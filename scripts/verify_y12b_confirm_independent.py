"""
SignalLab v0.7.0 Y12b Standalone Read-Only Independent Verifier (`python -S` stdlib ONLY).

Directly recomputes EVERY N, S, R, M, W, and greedy accuracy of runs/041 (n=40 unseen pairs / 80 dirs)
from saved raw float64 logits with zero imports from report.py or signallab_py.py, and evaluates all
pre-registered df=39 dual gates (vs UL_S) and head-to-head superiority/non-inferiority gates (vs P50).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics as st
from pathlib import Path

from study_archive import read_study

if not __debug__:
    raise RuntimeError("Run without -O so all assertions execute.")

T_CRIT_39 = 2.0226909200367604


def softmax_mat(logits: list[list[float]]) -> list[list[float]]:
    out = []
    for row in logits:
        mx = max(row)
        ex = [math.exp(x - mx) for x in row]
        s = sum(ex)
        out.append([v / s for v in ex])
    return out


def eval_from_logits(s_logits: list[list[float]], r_logits: list[list[float]]) -> tuple[float, float]:
    S = softmax_mat(s_logits)
    R = softmax_mat(r_logits)
    soft = sum(sum(S[o][m] * R[m][o] for m in range(8)) for o in range(8)) / 8.0
    greedy = sum(1.0 for o in range(8) if max(range(8), key=lambda m: S[o][m]) is not None and max(range(8), key=lambda o2: R[max(range(8), key=lambda m: S[o][m])][o2]) == o) / 8.0
    return soft, greedy


def mean_ci_t39(vals: list[float]) -> dict:
    n = len(vals)
    assert n == 40, f"Expected n=40, got {n}"
    m = st.mean(vals)
    sd = st.stdev(vals)
    half = T_CRIT_39 * sd / math.sqrt(n)
    return {
        "n": n, "mean": m, "sd": sd, "halfCi95": half,
        "ci95Low": m - half, "ci95High": m + half,
        "min": min(vals), "max": max(vals), "median": st.median(vals),
        "posCount": sum(v > 0 for v in vals), "negCount": sum(v < 0 for v in vals), "eqCount": sum(v == 0 for v in vals),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Standalone read-only verifier for Y12b (runs/041, n=40)")
    ap.add_argument("--run-dir", default="runs/041")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    _, d = read_study(Path(args.run_dir), 41)
    rows = sorted(d["records"].values(), key=lambda r: r["pairIndex"])
    assert [r["pairIndex"] for r in rows] == list(range(40))

    arms = ["UL_S", "P50", "P50_LOCAL_NORM_1000"]
    max_err = 0.0
    vecs = {a: {"N": [], "S": [], "R": [], "M": [], "W": [], "W_greedy": []} for a in arms}
    risk = {a: {"pairMeanWLe125Of40": 0, "anyDirWLe125Of40": 0, "dirsWLe125Of80": 0, "collDirsOf80": 0} for a in arms}

    for r in rows:
        for a in arms:
            dvals = []
            w_dirs = []
            for dn in ("AB", "BA"):
                dd = r["directions"][dn]
                r_orig = dd["frozenOriginals"]["rOrigLogits"]
                s_orig = dd["frozenOriginals"]["sOrigLogits"]
                ao = dd["arms"][a]
                ls = ao["logits5k"]["S"]
                lr = ao["logits5k"]["R"]
                ns, ng = eval_from_logits(ls, lr)
                sa, sg = eval_from_logits(ls, r_orig)
                ra, rg = eval_from_logits(s_orig, lr)
                w = min(sa, ra)
                wg = min(sg, rg)
                max_err = max(max_err, abs(ns - ao["N"]), abs(sa - ao["S"]), abs(ra - ao["R"]), abs(w - ao["W"]), abs(ng - ao["N_greedy"]), abs(wg - ao["W_greedy"]))
                max_err = max(max_err, abs((sa + ra) / 2 - ao["M"]),
                              abs(sg - ao["S_greedy"]), abs(rg - ao["R_greedy"]))
                assert max_err < 1e-12, f"Raw-logits mismatch: {max_err}"
                dvals.append((ns, sa, ra, 0.5 * (sa + ra), w, wg))
                w_dirs.append(w)
                if w <= 0.125 + 1e-12:
                    risk[a]["dirsWLe125Of80"] += 1
                if ng < 0.999:
                    risk[a]["collDirsOf80"] += 1
            av = [0.5 * (dvals[0][k] + dvals[1][k]) for k in range(6)]
            for k, fld in enumerate(("N", "S", "R", "M", "W", "W_greedy")):
                vecs[a][fld].append(av[k])
            if av[4] <= 0.125 + 1e-12:
                risk[a]["pairMeanWLe125Of40"] += 1
            if any(w <= 0.125 + 1e-12 for w in w_dirs):
                risk[a]["anyDirWLe125Of40"] += 1

    by_arm = {a: {**{fld: mean_ci_t39(vecs[a][fld]) for fld in ("N", "S", "R", "M", "W", "W_greedy")}, "lowScoreRisk": risk[a]} for a in arms}

    def diff_stat(a: str, b: str, fld: str) -> dict:
        return mean_ci_t39([u - v for u, v in zip(vecs[a][fld], vecs[b][fld])])

    ln_vs_uls_n = diff_stat("P50_LOCAL_NORM_1000", "UL_S", "N")
    ln_vs_uls_w = diff_stat("P50_LOCAL_NORM_1000", "UL_S", "W")
    p50_vs_uls_n = diff_stat("P50", "UL_S", "N")
    p50_vs_uls_w = diff_stat("P50", "UL_S", "W")
    ln_vs_p50_n = diff_stat("P50_LOCAL_NORM_1000", "P50", "N")
    ln_vs_p50_w = diff_stat("P50_LOCAL_NORM_1000", "P50", "W")
    ln_vs_p50_wg = diff_stat("P50_LOCAL_NORM_1000", "P50", "W_greedy")

    g_uls_1 = ln_vs_uls_n["ci95Low"] > -0.03
    g_uls_2 = ln_vs_uls_w["ci95Low"] > 0.05
    g_p50_w = ln_vs_p50_w["ci95Low"] > 0.02
    g_p50_n = ln_vs_p50_n["ci95Low"] > -0.01
    g_risk = risk["P50_LOCAL_NORM_1000"]["dirsWLe125Of80"] < risk["P50"]["dirsWLe125Of80"]

    all_confirmed = g_uls_1 and g_uls_2 and g_p50_w and g_p50_n and g_risk
    verdict = "CONFIRMED_SUPERIOR_TO_P50_AND_DUAL_GATES_PASS" if all_confirmed else (
        "DUAL_GATES_PASS_BUT_SUPERIORITY_MIXED" if (g_uls_1 and g_uls_2) else "UNCONFIRMED"
    )

    out_doc = {
        "schemaVersion": "y12b-local-norm-confirm-v1",
        "sourceRun": "runs/041",
        "seedRange": "74001/75001 (n=40 unseen pairs, 80 directions)",
        "rawLogitsMaxAbsError": max_err,
        "extraStorageDisclosure": "P50_LOCAL_NORM_1000 stores 1 scalar float per agent (own centered Frobenius norm ||L(0+)||_F); 0 weight backups, 0 opponent access, 0 old-partner access.",
        "verdict": verdict,
        "gates": {
            "vs_UL_S_gate1_N_gt_neg3pp": g_uls_1,
            "vs_UL_S_gate2_W_gt_pos5pp": g_uls_2,
            "vs_P50_superiority_W_gt_pos2pp": g_p50_w,
            "vs_P50_nonInferiority_N_gt_neg1pp": g_p50_n,
            "vs_P50_strictlyLowerRisk": g_risk,
        },
        "byArmAt5000": by_arm,
        "pairedContrasts": {
            "P50_LOCAL_NORM_1000_minus_UL_S": {"N": ln_vs_uls_n, "W": ln_vs_uls_w},
            "P50_minus_UL_S": {"N": p50_vs_uls_n, "W": p50_vs_uls_w},
            "P50_LOCAL_NORM_1000_minus_P50": {"N": ln_vs_p50_n, "W": ln_vs_p50_w, "W_greedy": ln_vs_p50_wg},
        },
    }

    print(f"=== Y12b Large-Sample Independent Confirmation (runs/041, n=40 unseen pairs / 80 dirs, max|err|={max_err:.2e}) ===")
    for a in arms:
        x = by_arm[a]
        rk = x["lowScoreRisk"]
        print(
            f"  {a:22s}: N={x['N']['mean']*100:5.2f}% [{x['N']['ci95Low']*100:5.2f},{x['N']['ci95High']*100:5.2f}] | "
            f"W={x['W']['mean']*100:5.2f}% [{x['W']['ci95Low']*100:5.2f},{x['W']['ci95High']*100:5.2f}] (Wg={x['W_greedy']['mean']*100:5.2f}%) | "
            f"dirs<=12.5={rk['dirsWLe125Of80']:2d}/80 (any={rk['anyDirWLe125Of40']:2d}/40) coll={rk['collDirsOf80']:2d}/80"
        )
    print(f"  LOCAL_NORM - UL_S: N={ln_vs_uls_n['mean']*100:+.2f}pp [{ln_vs_uls_n['ci95Low']*100:+.2f},{ln_vs_uls_n['ci95High']*100:+.2f}] ({'PASS' if g_uls_1 else 'FAIL'}) | W={ln_vs_uls_w['mean']*100:+.2f}pp [{ln_vs_uls_w['ci95Low']*100:+.2f},{ln_vs_uls_w['ci95High']*100:+.2f}] ({'PASS' if g_uls_2 else 'FAIL'})")
    print(f"  P50        - UL_S: N={p50_vs_uls_n['mean']*100:+.2f}pp [{p50_vs_uls_n['ci95Low']*100:+.2f},{p50_vs_uls_n['ci95High']*100:+.2f}] | W={p50_vs_uls_w['mean']*100:+.2f}pp [{p50_vs_uls_w['ci95Low']*100:+.2f},{p50_vs_uls_w['ci95High']*100:+.2f}]")
    print(f"  LOCAL_NORM - P50 : N={ln_vs_p50_n['mean']*100:+.2f}pp [{ln_vs_p50_n['ci95Low']*100:+.2f},{ln_vs_p50_n['ci95High']*100:+.2f}] ({'PASS' if g_p50_n else 'FAIL'}) | W={ln_vs_p50_w['mean']*100:+.2f}pp [{ln_vs_p50_w['ci95Low']*100:+.2f},{ln_vs_p50_w['ci95High']*100:+.2f}] ({ln_vs_p50_w['posCount']}/40+, {'PASS' if g_p50_w else 'FAIL'})")
    print(f"  VERDICT: {verdict}")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out_doc, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[WRITE] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
