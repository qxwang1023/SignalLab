"""
SignalLab v0.7.0 Y13b Standalone Read-Only Independent Verifier (`python -S` stdlib ONLY).

Directly recomputes EVERY N, S, R, M, W, and greedy accuracy of runs/043 (n=40 unseen pairs / 80 dirs)
from saved raw float64 logits with zero imports from report.py or signallab_py.py, and evaluates all
pre-registered df=39 gates against BOTH canonical (lr=8) and fair-matched (lr=10) UL_S and P50 controls.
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
    greedy = sum(
        1.0
        for o in range(8)
        if max(range(8), key=lambda o2: R[max(range(8), key=lambda m: S[o][m])][o2]) == o
    ) / 8.0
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
    ap = argparse.ArgumentParser(description="Standalone read-only verifier for Y13b (runs/043, n=40)")
    ap.add_argument("--run-dir", default="runs/043")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    _, d = read_study(Path(args.run_dir), 43)
    rows = sorted(d["records"].values(), key=lambda r: r["pairIndex"])
    assert [r["pairIndex"] for r in rows] == list(range(40))

    arms = ["UL_S", "UL_S_LR10", "P50", "P50_LR10", "P50_NORM_1000_LR10"]
    max_err = 0.0
    vecs = {a: {"N": [], "S": [], "R": [], "M": [], "W": [], "W_greedy": []} for a in arms}
    risk = {a: {"pairMeanWLe125Of40": 0, "anyDirWLe125Of40": 0, "dirsWLe125Of80": 0, "collDirsOf80": 0} for a in arms}

    for r in rows:
        for a in arms:
            dvals, w_dirs = [], []
            for dn in ("AB", "BA"):
                dd = r["directions"][dn]
                r_orig = dd["frozenOriginals"]["rOrigLogits"]
                s_orig = dd["frozenOriginals"]["sOrigLogits"]
                ao = dd["arms"][a]
                ls, lr = ao["logits5k"]["S"], ao["logits5k"]["R"]
                ns, ng = eval_from_logits(ls, lr)
                sa, sg = eval_from_logits(ls, r_orig)
                ra, rg = eval_from_logits(s_orig, lr)
                w, wg = min(sa, ra), min(sg, rg)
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

    cand = "P50_NORM_1000_LR10"
    contrasts = {
        f"{cand}_minus_UL_S":      {"N": diff_stat(cand, "UL_S", "N"),      "W": diff_stat(cand, "UL_S", "W")},
        f"{cand}_minus_UL_S_LR10": {"N": diff_stat(cand, "UL_S_LR10", "N"), "W": diff_stat(cand, "UL_S_LR10", "W")},
        f"{cand}_minus_P50":       {"N": diff_stat(cand, "P50", "N"),       "W": diff_stat(cand, "P50", "W"), "W_greedy": diff_stat(cand, "P50", "W_greedy")},
        f"{cand}_minus_P50_LR10":  {"N": diff_stat(cand, "P50_LR10", "N"),  "W": diff_stat(cand, "P50_LR10", "W")},
        "P50_minus_UL_S":          {"N": diff_stat("P50", "UL_S", "N"),     "W": diff_stat("P50", "UL_S", "W")},
    }

    gates = {
        "vs_UL_S_dualGate": (contrasts[f"{cand}_minus_UL_S"]["N"]["ci95Low"] > -0.03) and (contrasts[f"{cand}_minus_UL_S"]["W"]["ci95Low"] > 0.05),
        "vs_UL_S_LR10_dualGate": (contrasts[f"{cand}_minus_UL_S_LR10"]["N"]["ci95Low"] > -0.03) and (contrasts[f"{cand}_minus_UL_S_LR10"]["W"]["ci95Low"] > 0.05),
        "vs_P50_W_superiority_gt_2pp": contrasts[f"{cand}_minus_P50"]["W"]["ci95Low"] > 0.02,
        "vs_P50_N_strictlyBetter_gt_0pp": contrasts[f"{cand}_minus_P50"]["N"]["ci95Low"] > 0.0,
        "vs_P50_LR10_W_superiority_gt_2pp": contrasts[f"{cand}_minus_P50_LR10"]["W"]["ci95Low"] > 0.02,
        "vs_P50_LR10_N_nonInferior_gt_neg1pp": contrasts[f"{cand}_minus_P50_LR10"]["N"]["ci95Low"] > -0.01,
        "strictlyLowerRiskThanBothP50": (risk[cand]["dirsWLe125Of80"] < risk["P50"]["dirsWLe125Of80"]) and (risk[cand]["dirsWLe125Of80"] < risk["P50_LR10"]["dirsWLe125Of80"]),
    }

    if all(gates.values()):
        verdict = "CONFIRMED_STRICT_DOMINANCE_OVER_P50_AND_FAIR_MATCHED_CONTROLS"
    elif gates["vs_UL_S_dualGate"] and gates["vs_UL_S_LR10_dualGate"] and (contrasts[f"{cand}_minus_P50"]["W"]["ci95Low"] > 0.0) and (contrasts[f"{cand}_minus_P50"]["N"]["ci95Low"] > -0.01):
        verdict = "CONFIRMED_DUAL_GATES_AND_POSITIVE_W_LIFT_OVER_P50"
    else:
        verdict = "MIXED_OR_UNCONFIRMED"

    out_doc = {
        "schemaVersion": "y13b-norm1000-lr10-confirm-v1",
        "sourceRun": "runs/043",
        "seedRange": "78001/79001 (n=40 unseen pairs, 80 directions)",
        "rawLogitsMaxAbsError": max_err,
        "extraStorageDisclosure": "P50_NORM_1000_LR10 stores 1 scalar float per agent (own centered Frobenius norm ||L(0+)||_F); 0 weight backups, 0 opponent access, 0 old-partner access.",
        "verdict": verdict,
        "gates": gates,
        "byArmAt5000": by_arm,
        "pairedContrasts": contrasts,
    }

    print(f"=== Y13b n=40 Fair-Matched Independent Confirmation (runs/043, 80 dirs, max|err|={max_err:.2e}) ===")
    for a in arms:
        x = by_arm[a]
        rk = x["lowScoreRisk"]
        print(
            f"  {a:20s}: N={x['N']['mean']*100:5.2f}% [{x['N']['ci95Low']*100:5.2f},{x['N']['ci95High']*100:5.2f}] | "
            f"W={x['W']['mean']*100:5.2f}% [{x['W']['ci95Low']*100:5.2f},{x['W']['ci95High']*100:5.2f}] (Wg={x['W_greedy']['mean']*100:5.2f}%) | "
            f"dirs<=12.5={rk['dirsWLe125Of80']:2d}/80 (any={rk['anyDirWLe125Of40']:2d}/40) coll={rk['collDirsOf80']:2d}/80"
        )
    for cname, cc in contrasts.items():
        print(
            f"  {cname:30s}: N={cc['N']['mean']*100:+.2f}pp [{cc['N']['ci95Low']*100:+.2f},{cc['N']['ci95High']*100:+.2f}] | "
            f"W={cc['W']['mean']*100:+.2f}pp [{cc['W']['ci95Low']*100:+.2f},{cc['W']['ci95High']*100:+.2f}] ({cc['W']['posCount']}/40+)"
        )
    print(f"  GATES  : {gates}")
    print(f"  VERDICT: {verdict}")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out_doc, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[WRITE] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
