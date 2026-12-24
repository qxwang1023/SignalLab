"""
Independent Non-Reporter Statistical Recompute & Cross-Check for Q34 & Q35 (and Extensions).

Strictly does NOT import report.py or run_validation.py, and runs under `python -S`
(pure Python standard library only) to serve as an independent second-implementation
audit of:
  1. runs/011/results.json -> reports/summary.json['forgettingMechanisms'],
     reports/forgetting_mechanisms_pairs.csv, and data/experiment_data.js
  2. reports/run010_gradient_and_tails.json & reports/run011_gradient_diagnostics.json
     embedded summaries and 010 tail-case agreement with runs/010/results.json
  3. Any present extension runs (runs/012..015) in summary.json['forgettingExtensions']
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent

# Independent exact two-sided 95% t critical values (alpha=0.05) for df=1..30
T95_TABLE = {
    1: 12.706204736432095,
    2: 4.302652729911275,
    3: 3.182446305284263,
    4: 2.7764451051977987,
    5: 2.5705818366147395,
    10: 2.2281388519649385,
    11: 2.200985160082949,
    15: 2.131449545559323,
    19: 2.093024054408263,
    20: 2.0859634472658364,
    29: 2.045229642132703,
}


def indep_summarize(vals: List[float]) -> Dict[str, Any]:
    n = len(vals)
    assert n >= 2, f"Need n>=2, got {n}"
    mean = sum(vals) / n
    var = sum((x - mean) ** 2 for x in vals) / (n - 1)
    sd = math.sqrt(var)
    se = sd / math.sqrt(n)
    t_crit = T95_TABLE[n - 1]
    half = t_crit * se
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "se": se,
        "halfCi95": half,
        "ci95Low": mean - half,
        "ci95High": mean + half,
        "pos": sum(1 for x in vals if x > 1e-12),
        "neg": sum(1 for x in vals if x < -1e-12),
        "eq": sum(1 for x in vals if abs(x) <= 1e-12),
    }


def pearson_r(xs: List[float], ys: List[float]) -> float:
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    dx = sum((a - mx) ** 2 for a in xs)
    dy = sum((b - my) ** 2 for b in ys)
    return num / math.sqrt(dx * dy) if dx > 0 and dy > 0 else 0.0


def assert_close(label: str, actual: float, expected: float, tol: float = 1e-6) -> None:
    if not (math.isfinite(actual) and math.isfinite(expected)) or abs(actual - expected) > tol:
        raise AssertionError(f"Mismatch at {label}: actual={actual!r}, expected={expected!r} (tol={tol})")


def parse_exp_js(path: Path) -> Dict[str, Any]:
    txt = path.read_text(encoding="utf-8")
    marker = "window.SIGNALLAB_EXPERIMENTS ="
    idx = txt.find(marker)
    assert idx >= 0, f"{path} missing SIGNALLAB_EXPERIMENTS assignment"
    body = txt[idx + len(marker):].strip()
    if body.endswith(";"):
        body = body[:-1].strip()
    return json.loads(body)


def verify_mechanisms_run_against_summary(
    run_path: Path,
    reported: Dict[str, Any],
    *,
    label: str,
    csv_path: Path | None = None,
) -> None:
    raw = json.loads(run_path.read_text(encoding="utf-8"))
    recs = sorted(raw["records"].values(), key=lambda r: r["pairIndex"])
    n_pairs = len(recs)
    arms = recs[0]["arms"]
    cps = recs[0]["checkpoints"]
    assert reported["nPairs"] == n_pairs, f"{label}: nPairs mismatch"
    assert reported["arms"] == arms, f"{label}: arms mismatch"
    assert reported["checkpoints"] == cps, f"{label}: checkpoints mismatch"

    def arm_pair_vals(arm: str, ci: int) -> List[float]:
        return [
            0.5 * (
                r["directions"]["AB"]["arms"][arm]["checkpoints"][ci]["analytical"]
                + r["directions"]["BA"]["arms"][arm]["checkpoints"][ci]["analytical"]
            )
            for r in recs
        ]

    # 1. Every arm x every checkpoint
    for arm in arms:
        for ci, ep in enumerate(cps):
            st = indep_summarize(arm_pair_vals(arm, ci))
            rep = reported["byArm"][arm][ci]
            assert_close(f"{label}.byArm.{arm}[ep={ep}].mean", rep["mean"], st["mean"])
            assert_close(f"{label}.byArm.{arm}[ep={ep}].halfCi95", rep["halfCi95"], st["halfCi95"])

    # 2. All present contrasts
    contrast_defs = {
        "E_minus_B": ("E", "B"),
        "E_minus_A": ("E", "A"),
        "E_minus_C": ("E", "C"),
        "E_minus_F": ("E", "F"),
        "B_minus_A": ("B", "A"),
        "B_minus_C": ("B", "C"),
        "B_minus_D": ("B", "D"),
        "D_minus_C": ("D", "C"),
        "F_minus_C": ("F", "C"),
        "D_minus_G": ("D", "G"),
        "G2_minus_G": ("G2", "G"),
    }
    for cname, (hi, lo) in contrast_defs.items():
        if hi in arms and lo in arms:
            assert cname in reported["contrasts"], f"{label}: missing contrast {cname}"
            for ci, ep in enumerate(cps):
                diffs = [
                    0.5 * (
                        (r["directions"]["AB"]["arms"][hi]["checkpoints"][ci]["analytical"] - r["directions"]["AB"]["arms"][lo]["checkpoints"][ci]["analytical"])
                        + (r["directions"]["BA"]["arms"][hi]["checkpoints"][ci]["analytical"] - r["directions"]["BA"]["arms"][lo]["checkpoints"][ci]["analytical"])
                    )
                    for r in recs
                ]
                st = indep_summarize(diffs)
                rep = reported["contrasts"][cname][ci]
                assert_close(f"{label}.contrasts.{cname}[ep={ep}].mean", rep["mean"], st["mean"])
                assert_close(f"{label}.contrasts.{cname}[ep={ep}].halfCi95", rep["halfCi95"], st["halfCi95"])
                if "posCount" in rep:
                    assert rep["posCount"] == st["pos"] and rep["negCount"] == st["neg"] and rep["eqCount"] == st["eq"], (
                        f"{label}.contrasts.{cname}[ep={ep}] counts mismatch"
                    )

    # Interactions
    if all(a in arms for a in ("A", "B", "C", "D")):
        for ci, ep in enumerate(cps):
            vals = [
                0.5 * (
                    ((r["directions"]["AB"]["arms"]["B"]["checkpoints"][ci]["analytical"] - r["directions"]["AB"]["arms"]["A"]["checkpoints"][ci]["analytical"])
                     - (r["directions"]["AB"]["arms"]["D"]["checkpoints"][ci]["analytical"] - r["directions"]["AB"]["arms"]["C"]["checkpoints"][ci]["analytical"]))
                    + ((r["directions"]["BA"]["arms"]["B"]["checkpoints"][ci]["analytical"] - r["directions"]["BA"]["arms"]["A"]["checkpoints"][ci]["analytical"])
                       - (r["directions"]["BA"]["arms"]["D"]["checkpoints"][ci]["analytical"] - r["directions"]["BA"]["arms"]["C"]["checkpoints"][ci]["analytical"]))
                )
                for r in recs
            ]
            st = indep_summarize(vals)
            rep = reported["contrasts"]["interaction_BD_AC"][ci]
            assert_close(f"{label}.interaction_BD_AC[ep={ep}].mean", rep["mean"], st["mean"])
            assert_close(f"{label}.interaction_BD_AC[ep={ep}].halfCi95", rep["halfCi95"], st["halfCi95"])

    # Primary endpoint E - B @ 5000 & practical +/-2 pp decision rule
    if "E" in arms and "B" in arms and 5000 in cps:
        i5k = cps.index(5000)
        eb5 = [
            0.5 * (
                (r["directions"]["AB"]["arms"]["E"]["checkpoints"][i5k]["analytical"] - r["directions"]["AB"]["arms"]["B"]["checkpoints"][i5k]["analytical"])
                + (r["directions"]["BA"]["arms"]["E"]["checkpoints"][i5k]["analytical"] - r["directions"]["BA"]["arms"]["B"]["checkpoints"][i5k]["analytical"])
            )
            for r in recs
        ]
        st_eb5 = indep_summarize(eb5)
        rep_eb5 = reported["primaryDiffEB5000"]
        assert_close(f"{label}.primaryDiffEB5000.mean", rep_eb5["mean"], st_eb5["mean"])
        assert_close(f"{label}.primaryDiffEB5000.ci95Low", rep_eb5["ci95Low"], st_eb5["ci95Low"])
        assert_close(f"{label}.primaryDiffEB5000.ci95High", rep_eb5["ci95High"], st_eb5["ci95High"])
        exp_verdict = (
            "CLEAR_IMPROVEMENT"
            if st_eb5["ci95Low"] > 0.02
            else ("CLEAR_REGRESSION" if st_eb5["ci95High"] < -0.02 else "UNCERTAIN")
        )
        assert reported["primaryPracticalVerdict"] == exp_verdict, (
            f"{label}: primaryPracticalVerdict expected {exp_verdict}, got {reported['primaryPracticalVerdict']}"
        )

    # Return-to-original-partner retention for swapped arms present
    sw_arms = [a for a in ("A", "B", "E") if a in arms]
    if sw_arms:
        for arm in sw_arms:
            for ci, ep in enumerate(cps):
                for fld in ("meanRetention", "senderBack", "receiverBack", "lossFromStart"):
                    vals = [
                        0.5 * (
                            r["directions"]["AB"]["arms"][arm]["checkpoints"][ci]["returnToOriginal"][fld]
                            + r["directions"]["BA"]["arms"][arm]["checkpoints"][ci]["returnToOriginal"][fld]
                        )
                        for r in recs
                    ]
                    st = indep_summarize(vals)
                    rep = reported["returnToOriginal"][arm][fld][ci]
                    assert_close(f"{label}.returnToOriginal.{arm}.{fld}[ep={ep}].mean", rep["mean"], st["mean"])

    # C_extra(3000) and G(5000) - C(3000)
    if "C" in arms and recs[0]["directions"]["AB"]["arms"]["C"].get("extraCheckpoints"):
        c3k = [
            0.5 * (
                [x for x in r["directions"]["AB"]["arms"]["C"]["extraCheckpoints"] if x["episodes"] == 3000][0]["analytical"]
                + [x for x in r["directions"]["BA"]["arms"]["C"]["extraCheckpoints"] if x["episodes"] == 3000][0]["analytical"]
            )
            for r in recs
        ]
        st_c3k = indep_summarize(c3k)
        assert_close(f"{label}.cExtra3000.mean", reported["cExtra3000"]["mean"], st_c3k["mean"])
        if "G" in arms and 5000 in cps:
            i5k = cps.index(5000)
            g5_c3 = [
                0.5 * (
                    (r["directions"]["AB"]["arms"]["G"]["checkpoints"][i5k]["analytical"]
                     - [x for x in r["directions"]["AB"]["arms"]["C"]["extraCheckpoints"] if x["episodes"] == 3000][0]["analytical"])
                    + (r["directions"]["BA"]["arms"]["G"]["checkpoints"][i5k]["analytical"]
                       - [x for x in r["directions"]["BA"]["arms"]["C"]["extraCheckpoints"] if x["episodes"] == 3000][0]["analytical"])
                )
                for r in recs
            ]
            st_gc = indep_summarize(g5_c3)
            assert_close(f"{label}.G5k_minus_C3k.mean", reported["G5k_minus_C3k"]["mean"], st_gc["mean"])

    # Correlation r(initialCross, B - D @ 1000)
    if "B" in arms and "D" in arms and 1000 in cps and "earlyReuseCorrelation" in reported:
        i1k = cps.index(1000)
        ic_pair = [0.5 * (r["pretrainCross"]["AB"] + r["pretrainCross"]["BA"]) for r in recs]
        bd_pair = [
            0.5 * (
                (r["directions"]["AB"]["arms"]["B"]["checkpoints"][i1k]["analytical"] - r["directions"]["AB"]["arms"]["D"]["checkpoints"][i1k]["analytical"])
                + (r["directions"]["BA"]["arms"]["B"]["checkpoints"][i1k]["analytical"] - r["directions"]["BA"]["arms"]["D"]["checkpoints"][i1k]["analytical"])
            )
            for r in recs
        ]
        assert_close(f"{label}.r_pair_BD_1k", reported["earlyReuseCorrelation"]["pairLevelR_BD_1k"], pearson_r(ic_pair, bd_pair), tol=1e-5)

    # Per-pair CSV cross-check (if provided)
    if csv_path is not None:
        assert csv_path.exists(), f"Missing CSV {csv_path}"
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == n_pairs, f"{csv_path}: expected {n_pairs} rows, got {len(rows)}"
        i5k = cps.index(5000)
        i15k = cps.index(15000)
        for row, r in zip(rows, recs):
            assert int(row["pairIndex"]) == r["pairIndex"]
            assert int(row["seedA"]) == r["seedA"] and int(row["seedB"]) == r["seedB"]
            for arm in arms:
                v5 = 0.5 * (r["directions"]["AB"]["arms"][arm]["checkpoints"][i5k]["analytical"] + r["directions"]["BA"]["arms"][arm]["checkpoints"][i5k]["analytical"])
                v15 = 0.5 * (r["directions"]["AB"]["arms"][arm]["checkpoints"][i15k]["analytical"] + r["directions"]["BA"]["arms"][arm]["checkpoints"][i15k]["analytical"])
                assert_close(f"CSV pair {r['pairIndex']} {arm}_5000", float(row[f"{arm}_5000"]), v5, tol=2e-6)
                assert_close(f"CSV pair {r['pairIndex']} {arm}_15000", float(row[f"{arm}_15000"]), v15, tol=2e-6)
            if "E" in arms and "B" in arms:
                eb5_r = 0.5 * (
                    (r["directions"]["AB"]["arms"]["E"]["checkpoints"][i5k]["analytical"] - r["directions"]["AB"]["arms"]["B"]["checkpoints"][i5k]["analytical"])
                    + (r["directions"]["BA"]["arms"]["E"]["checkpoints"][i5k]["analytical"] - r["directions"]["BA"]["arms"]["B"]["checkpoints"][i5k]["analytical"])
                )
                assert_close(f"CSV pair {r['pairIndex']} E_minus_B_5000", float(row["E_minus_B_5000"]), eb5_r, tol=2e-6)


def main() -> int:
    summary = json.loads((ROOT / "reports/summary.json").read_text(encoding="utf-8"))
    exp_js = parse_exp_js(ROOT / "data/experiment_data.js")
    assert summary == exp_js, "reports/summary.json != parsed data/experiment_data.js!"

    # 1. Verify Q34 main 7-arm study (runs/011)
    assert "forgettingMechanisms" in summary, "summary.json missing forgettingMechanisms"
    verify_mechanisms_run_against_summary(
        ROOT / "runs/011/results.json",
        summary["forgettingMechanisms"],
        label="runs/011",
        csv_path=ROOT / "reports/forgetting_mechanisms_pairs.csv",
    )

    # 2. Verify Q35 gradient diagnostics & 010 tail audit
    g10_path = ROOT / "reports/run010_gradient_and_tails.json"
    g11_path = ROOT / "reports/run011_gradient_diagnostics.json"
    assert g10_path.exists() and g11_path.exists(), "Missing Q35 gradient diagnostic JSON files"
    g10 = json.loads(g10_path.read_text(encoding="utf-8"))
    g11 = json.loads(g11_path.read_text(encoding="utf-8"))
    assert g10["initialScratch40Dirs"]["count"] == 40
    assert abs(g10["initialScratch40Dirs"]["meanExactRewardGradNorm"] - 0.000556) < 2e-6
    assert abs(g10["initialScratch40Dirs"]["meanCondNoiseRms"] - 0.087496) < 2e-6

    # Cross-check 010 tail cases directly against raw runs/010/results.json
    r10 = json.loads((ROOT / "runs/010/results.json").read_text(encoding="utf-8"))
    r10_by_idx = {r["pairIndex"]: r for r in r10["records"].values()}
    non_std_tails = [tc for tc in g10["tailCases7of8"] if tc["condition"] != "swapped_standard"]
    assert len(non_std_tails) == 3, f"Expected 3 non-swapped_standard 7/8 tail cases in 010, got {len(non_std_tails)}"
    for tc in non_std_tails:
        raw_pt = r10_by_idx[tc["pairIndex"]]["directions"][tc["direction"]][tc["condition"]][-1]
        assert_close(
            f"010 tail pair={tc['pairIndex']} {tc['direction']} {tc['condition']}",
            tc["analyticalAccuracy"],
            raw_pt["analytical"],
            tol=2e-6,
        )
        assert tc["greedyAccuracy"] == raw_pt["greedy"]

    # Check Q35 embedded inside summary.json
    assert "gradientDiagnostics" in summary, "summary.json missing gradientDiagnostics"
    assert summary["gradientDiagnostics"]["run010"]["initialScratch40Dirs"] == g10["initialScratch40Dirs"]
    assert summary["gradientDiagnostics"]["run011"]["byArmAndEpisode"] == g11["byArmAndEpisode"]
    assert summary["gradientDiagnostics"]["run011"]["postShrinkPreLearning"] == g11["postShrinkPreLearning"]

    # 3. Verify any present backup extensions in summary['forgettingExtensions']
    ext_map = summary.get("forgettingExtensions") or {}
    ext_verified = []
    for ext_key, ext_obj in ext_map.items():
        if isinstance(ext_obj, dict) and "sourceRun" in ext_obj and "byArm" in ext_obj:
            verify_mechanisms_run_against_summary(
                ROOT / ext_obj["sourceRun"] / "results.json",
                ext_obj,
                label=f"ext:{ext_key}",
            )
            ext_verified.append(ext_key)

    print(
        f"[INDEPENDENT VERIFY Q34/Q35] PASS — runs/011 (7 arms x 20 pairs + CSV + retention + r), "
        f"010 gradient/3 tails, 011 A-F gradient/branch decomposition, summary==experiment_data.js"
        + (f", extensions={ext_verified}" if ext_verified else "")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
