"""
SignalLab v0.5.0 Extension B4:
  1. Leave-One-Pair-Out (LOPO) sensitivity analysis on runs/011 (n=20) — preserving full n=20 primary result untouched.
  2. Noisy-channel RNG stream alignment audit on runs/015 (K=8, p=0.2) across all 5 arms x 8 checkpoints x 20 pairs x 2 dirs.
  3. Adversarial multi-K / batchSize / reachable-vs-unreachable checkpoint matrix strictly inside `.tmp/`.
Outputs machine-readable summary to reports/b4_sensitivity_and_audit.json (optional --out).
"""

from __future__ import annotations

import json
import math
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable

T95 = {18: 2.10092204024096, 19: 2.093024054408263}


def ci95(vals: list[float]) -> dict:
    n = len(vals)
    m = statistics.mean(vals)
    sd = statistics.stdev(vals)
    h = T95[n - 1] * sd / math.sqrt(n)
    return {
        "n": n,
        "mean": round(m, 6),
        "halfCi95": round(h, 6),
        "ci95Low": round(m - h, 6),
        "ci95High": round(m + h, 6),
        "verdict": "CLEAR_IMPROVEMENT" if (m - h) > 0.02 else ("CLEAR_REGRESSION" if (m + h) < -0.02 else "UNCERTAIN"),
    }


def run_lopo_on_011() -> dict:
    recs = sorted(
        json.loads((ROOT / "runs/011/results.json").read_text(encoding="utf-8"))["records"].values(),
        key=lambda r: r["pairIndex"],
    )
    i5k = recs[0]["checkpoints"].index(5000)
    eb5 = [
        0.5 * (
            (r["directions"]["AB"]["arms"]["E"]["checkpoints"][i5k]["analytical"] - r["directions"]["AB"]["arms"]["B"]["checkpoints"][i5k]["analytical"])
            + (r["directions"]["BA"]["arms"]["E"]["checkpoints"][i5k]["analytical"] - r["directions"]["BA"]["arms"]["B"]["checkpoints"][i5k]["analytical"])
        )
        for r in recs
    ]
    full = ci95(eb5)
    lopo_rows = []
    for drop_i in range(len(eb5)):
        sub = [v for idx, v in enumerate(eb5) if idx != drop_i]
        st = ci95(sub)
        lopo_rows.append({
            "droppedPairIndex": drop_i,
            "droppedSeedA": recs[drop_i]["seedA"],
            "droppedSeedB": recs[drop_i]["seedB"],
            "droppedPairEB5000": round(eb5[drop_i], 6),
            **st,
        })
    min_mean_row = min(lopo_rows, key=lambda x: x["mean"])
    max_mean_row = max(lopo_rows, key=lambda x: x["mean"])
    min_ci_lo_row = min(lopo_rows, key=lambda x: x["ci95Low"])
    all_clear = all(x["verdict"] == "CLEAR_IMPROVEMENT" for x in lopo_rows)
    return {
        "sourceRun": "runs/011",
        "note": "Sensitivity check only; full n=20 result remains the sole authoritative primary estimate.",
        "fullN20Primary": full,
        "all20LopoClearImprovement": all_clear,
        "minLopoMean": min_mean_row,
        "maxLopoMean": max_mean_row,
        "lowestCi95Low": min_ci_lo_row,
    }


def run_015_rng_alignment_audit() -> dict:
    recs = sorted(
        json.loads((ROOT / "runs/015/results.json").read_text(encoding="utf-8"))["records"].values(),
        key=lambda r: r["pairIndex"],
    )
    arms = recs[0]["arms"]
    cps = recs[0]["checkpoints"]
    total_slots = 0
    exact_match_slots = 0
    divergent_examples = []
    for r in recs:
        for d in ("AB", "BA"):
            for ci, ep in enumerate(cps):
                total_slots += 1
                states = {a: r["directions"][d]["arms"][a]["checkpoints"][ci]["rngState"] for a in arms}
                if len(set(states.values())) == 1:
                    exact_match_slots += 1
                elif len(divergent_examples) < 5:
                    divergent_examples.append({"pairIndex": r["pairIndex"], "dir": d, "ep": ep, "states": states})
    return {
        "sourceRun": "runs/015",
        "K": 8,
        "noiseP": 0.2,
        "armsChecked": arms,
        "totalDirectionCheckpoints": total_slots,
        "exactRngMatchSlots": exact_match_slots,
        "divergentSlots": total_slots - exact_match_slots,
        "explanation": (
            "In signallab_py.apply_channel_noise(), the flip decision and conditional offset draw depend ONLY on the shared PRNG stream "
            "(independent of sent symbol or policy logits), while sample_categorical always consumes exactly 1 draw. "
            "Consequently all non-delayed arms A/B/C/D/E remain 100% RNG-synchronized even under noiseP=0.2 (0 divergent slots)."
            if exact_match_slots == total_slots
            else "Conditional noise branch caused RNG divergence between arms."
        ),
        "divergentExamples": divergent_examples,
    }


def run_adversarial_matrix() -> dict:
    tmp_base = ROOT / ".tmp"
    tmp_base.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="b4_adv_", dir=str(tmp_base)))
    cases = [
        # (name, K, batchSize, ep, cps, expect_ok)
        ("K2_b25_ok", 2, 25, 100, [0, 50, 100], True),
        ("K2_b30_bad", 2, 30, 100, [0, 50, 100], False),
        ("K4_b30_ok", 4, 30, 120, [0, 60, 120], True),
        ("K4_b40_bad", 4, 40, 100, [0, 50, 100], False),
        ("K8_b50_ok", 8, 50, 150, [0, 50, 100, 150], True),
        ("K8_b50_bad_mid", 8, 50, 150, [0, 75, 150], False),
    ]
    results = []
    try:
        for name, K, bsz, ep, cps, expect_ok in cases:
            cfg = {
                "methodName": f"adv_{name}",
                "episodesPerTeam": ep,
                "readaptEpisodes": ep,
                "trainCheckpoints": cps,
                "readaptCheckpoints": cps,
                "mcEvalEpisodes": 20,
                "KList": [K],
                "numSeedPairs": 1,
                "baseSeedA": 99001,
                "baseSeedB": 99501,
                "seedStep": 10,
                "trainer": {"lr": 8.0, "batchSize": bsz},
            }
            cp = tmp / f"{name}.json"
            cp.write_text(json.dumps(cfg), encoding="utf-8")
            rd = tmp / f"run_{name}"
            p = subprocess.run(
                [PY, "-u", str(ROOT / "experiment.py"), "--mode", "main", "--config", str(cp), "--run-dir", str(rd), "--minutes", "1"],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            ok = (p.returncode == 0) == expect_ok
            if not expect_ok:
                ok = ok and (not rd.exists())
            results.append({"case": name, "K": K, "batchSize": bsz, "cps": cps, "expectOk": expect_ok, "exitCode": p.returncode, "passed": ok})
            assert ok, f"Adversarial case {name} failed! exit={p.returncode}, stderr={p.stderr}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return {"totalCases": len(results), "passedCases": sum(1 for x in results if x["passed"]), "cases": results}


def main() -> int:
    lopo = run_lopo_on_011()
    rng015 = run_015_rng_alignment_audit()
    adv = run_adversarial_matrix()
    out = {"lopo011": lopo, "rngAlignment015": rng015, "adversarialMatrix": adv}
    out_path = ROOT / "reports/b4_sensitivity_and_audit.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[B4 LOPO 011] full n=20: {lopo['fullN20Primary']['mean']*100:+.2f}% [{lopo['fullN20Primary']['ci95Low']*100:+.2f}, {lopo['fullN20Primary']['ci95High']*100:+.2f}] pp | "
        f"all20LOPO_CLEAR={lopo['all20LopoClearImprovement']} | "
        f"minMean={lopo['minLopoMean']['mean']*100:+.2f}pp (drop pair {lopo['minLopoMean']['droppedPairIndex']}), "
        f"lowestCiLo={lopo['lowestCi95Low']['ci95Low']*100:+.2f}pp"
    )
    print(
        f"[B4 RNG 015] exactRngMatch={rng015['exactRngMatchSlots']}/{rng015['totalDirectionCheckpoints']} "
        f"(divergent={rng015['divergentSlots']})"
    )
    print(f"[B4 ADVERSARIAL] PASS — {adv['passedCases']}/{adv['totalCases']} multi-K/batch/checkpoint cases verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
