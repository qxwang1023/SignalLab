"""
Independent Reproducibility & Numeric Integrity Audit (Q26):
1. Independently recomputes runs/009 (Q19) statistics strictly from raw AB and BA direction arrays
   (without reading pre-stored diff5000 / diff15000 / pairMean) and asserts exact match with
   reports/summary.json and reports/forgetting_pairs.csv (+66.21 pp @ 5k, +57.58 pp @ 15k, 20/20 positive).
2. Performs a genuine empty-directory mini retraining in `.tmp/` (explicitly distinguishing true
   from-seed retraining into an empty directory from reading archived runs/008) on K=4/17 (1171/2171)
   and K=8/0 (1001/2001), confirming 0.000e+00 match against runs/004 and runs/008.
3. Verifies pure-stdlib built-in Student-t critical value matches SciPy (when installed) to < 1e-10
   and verifies exact 18-pair sensitivity numbers on runs/004 (excluding 2 pairs shared with runs/001).
"""

from __future__ import annotations

import csv
import json
import math
import statistics
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
import report as rep_mod


def verify_csv(records: list[dict], path: Path) -> None:
    """Compare all 17 published fields with the individual observations."""
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        names = reader.fieldnames or []
        assert len(names) == len(set(names)) == 17
        rows = list(reader)
    assert len(records) == len(rows) == 20
    for i, (record, row) in enumerate(zip(records, rows, strict=True)):
        assert record["pairIndex"] == i
        expected = {key: record[key] for key in ("pairIndex", "seedA", "seedB")}
        prior = record["pretrainCross"]
        expected["preOwnMean"] = (prior["AA"] + prior["BB"]) / 2
        expected["preCrossMean"] = (prior["AB"] + prior["BA"]) / 2
        for episode in (5000, 15000):
            pos = record["checkpoints"].index(episode)
            for key, method in (("std", "standard"), ("dec", "decay")):
                pair = []
                for direction in ("AB", "BA"):
                    item = record["directions"][direction][method][pos]
                    assert item["episodes"] == episode
                    value = item["analytical"]
                    pair.append(value)
                    if episode == 5000:
                        expected[f"{direction}_{key}_5000"] = value
                expected[f"pairMean_{key}_{episode}"] = sum(pair) / 2
            expected[f"diff_{episode}"] = (expected[f"pairMean_dec_{episode}"] -
                                          expected[f"pairMean_std_{episode}"])
            assert record["scratch"][pos]["episodes"] == episode
            expected[f"scratch_{episode}"] = record["scratch"][pos]["analytical"]
        assert set(expected) == set(row)
        for field, value in expected.items():
            assert float(row[field]) == round(value, 6), f"Incorrect CSV field {i} {field}"


def verify_009_independent_recompute() -> None:
    r009 = json.loads((ROOT / "runs" / "009" / "results.json").read_text(encoding="utf-8"))
    recs = sorted(r009["records"].values(), key=lambda r: r["pairIndex"])
    assert len(recs) == 20, f"Expected 20 pairs in runs/009, got {len(recs)}"
    verify_csv(recs, ROOT / "reports" / "forgetting_pairs.csv")
    cps = recs[0]["checkpoints"]
    i5k = cps.index(5000)
    i15k = cps.index(15000)

    diffs_5k = []
    diffs_15k = []
    for r in recs:
        assert r["checkpoints"] == cps
        ab_std_5k = r["directions"]["AB"]["standard"][i5k]["analytical"]
        ab_dec_5k = r["directions"]["AB"]["decay"][i5k]["analytical"]
        ba_std_5k = r["directions"]["BA"]["standard"][i5k]["analytical"]
        ba_dec_5k = r["directions"]["BA"]["decay"][i5k]["analytical"]
        d5 = 0.5 * ((ab_dec_5k - ab_std_5k) + (ba_dec_5k - ba_std_5k))

        ab_std_15k = r["directions"]["AB"]["standard"][i15k]["analytical"]
        ab_dec_15k = r["directions"]["AB"]["decay"][i15k]["analytical"]
        ba_std_15k = r["directions"]["BA"]["standard"][i15k]["analytical"]
        ba_dec_15k = r["directions"]["BA"]["decay"][i15k]["analytical"]
        d15 = 0.5 * ((ab_dec_15k - ab_std_15k) + (ba_dec_15k - ba_std_15k))

        diffs_5k.append(d5)
        diffs_15k.append(d15)

    s5 = rep_mod.summarize(diffs_5k)
    s15 = rep_mod.summarize(diffs_15k)
    pos5 = sum(1 for x in diffs_5k if x > 0)
    pos15 = sum(1 for x in diffs_15k if x > 0)

    summ = json.loads((ROOT / "reports" / "summary.json").read_text(encoding="utf-8"))
    fg = summ["forgetting"]
    for values, key in ((diffs_5k, "primaryDiff5000"), (diffs_15k, "secondaryDiff15000")):
        reported = fg[key]
        assert reported["n"] == len(values) == len(reported["values"])
        assert all(abs(a - b) < 1e-12 for a, b in zip(values, reported["values"], strict=True))
        mu = statistics.mean(values)
        se = statistics.stdev(values) / math.sqrt(len(values))
        assert se > 0
        for sign, field in ((-1, "ci95Low"), (1, "ci95High")):
            distance = sign * (reported[field] - mu) / se
            assert distance > 0 and abs(_central_mass(distance, len(values) - 1) - .95) < 1e-10
    assert abs(s5["mean"] - fg["primaryDiff5000"]["mean"]) < 1e-12
    assert abs(s15["mean"] - fg["secondaryDiff15000"]["mean"]) < 1e-12
    assert pos5 == 20 and pos15 == 20 and fg["positiveCount5000"] == 20 and fg["positiveCount15000"] == 20
    print(
        f"[REPRO 1/3] runs/009 independent raw AB/BA recomputation and 340 CSV cells PASS: "
        f"@5k {s5['mean']*100:+.2f} pp (95% CI [{s5['ci95Low']*100:+.2f}, {s5['ci95High']*100:+.2f}]), "
        f"@15k {s15['mean']*100:+.2f} pp (95% CI [{s15['ci95Low']*100:+.2f}, {s15['ci95High']*100:+.2f}]), 20/20 positive"
    )


def verify_true_empty_dir_retrain(k: int, index: int) -> None:
    tmp_parent = ROOT / ".tmp"
    tmp_parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="q26_empty_retrain_", dir=str(tmp_parent)))
    try:
        main_cfg = json.loads((ROOT / "configs" / "main.json").read_text(encoding="utf-8"))
        seed_a, seed_b = 1001 + 10 * index, 2001 + 10 * index
        mini_cfg = {
            **main_cfg,
            "KList": [k],
            "numSeedPairs": 1,
            "baseSeedA": seed_a,
            "baseSeedB": seed_b,
            "readaptEpisodes": 0,
            "readaptCheckpoints": [],
            "mcEvalEpisodes": 200,
        }
        cfg_p = tmp_dir / f"cfg_k{k}_{index}.json"
        cfg_p.write_text(json.dumps(mini_cfg, indent=2), encoding="utf-8")
        out_run = tmp_dir / "fresh_run"
        proc = subprocess.run(
            [
                sys.executable, "-u", str(ROOT / "experiment.py"),
                "--mode", "main",
                "--config", str(cfg_p),
                "--algo-version", "py-ref-v1",
                "--run-dir", str(out_run),
                "--minutes", "2",
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"Empty-dir retrain failed:\n{proc.stdout}\n{proc.stderr}"
        assert "newly_run=1, skipped=0, total=1" in proc.stdout, f"Did not retrain fresh: {proc.stdout}"
        records = json.loads((out_run / "results.json").read_bytes())["records"]
        assert len(records) == 1
        fresh = next(iter(records.values()))
        assert (fresh["K"], fresh["seedA"], fresh["seedB"]) == (k, seed_a, seed_b)
        for name in ("004", "008"):
            saved = json.loads((ROOT / "runs" / name / "results.json").read_bytes())["records"]
            matching = [r for r in saved.values() if r["K"] == k and r["pairIndex"] == index]
            assert len(matching) == 1
            ref = matching[0]
            assert (ref["seedA"], ref["seedB"]) == (seed_a, seed_b)
            for metric in ("AA", "BB", "AB", "BA"):
                assert fresh["cross"][metric] == ref["cross"][metric], (name, k, index, metric)
        print(
            f"[REPRO 2/3] True empty-dir retrain (K={k}/{index}, {seed_a}/{seed_b}, newly_run=1, skipped=0) PASS: "
            f"AB={fresh['cross']['AB']*100:.4f}%, max|diff| vs runs/004 and runs/008 = 0.000e+00"
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _central_mass(cutoff: float, df: int) -> float:
    """Independently integrate the t density via x = sqrt(df) * tan(angle)."""
    def integral(theta: float) -> float:
        # J_n(theta) integrates cos(angle)^n from zero to theta.
        sine, cosine = math.sin(theta), math.cos(theta)
        previous, current = theta, sine
        if df == 1:
            return previous
        for n in range(2, df):
            previous, current = current, (sine * cosine ** (n - 1) + (n - 1) * previous) / n
        return current

    return integral(math.atan(cutoff / math.sqrt(df))) / integral(math.pi / 2)


def verify_critical_values() -> str:
    """Check the actual data path even when running without site packages."""
    try:
        from scipy import stats
    except ModuleNotFoundError as error:
        if error.name != "scipy":
            raise
        stats = None
    dfs = [*range(1, 41), 47, 59, 79, 119]
    errors = []
    reference_errors = []
    for df in dfs:
        cutoff = rep_mod.t_crit_95(df)
        assert math.isfinite(cutoff) and cutoff > 0
        gap = abs(_central_mass(cutoff, df) - 0.95)
        assert gap < 1e-10, f"df={df} central mass differs by {gap}"
        errors.append(gap)
        if stats is not None:
            reference = float(stats.t.ppf(0.975, df=df))
            err = abs(cutoff - reference)
            assert err < 1e-10, f"df={df} cutoff differs from SciPy by {err}"
            reference_errors.append(err)
    scipy = (f"SciPy max cutoff difference {max(reference_errors):.2e}"
             if reference_errors else "SciPy unavailable, optional comparison not run")
    return f"{len(dfs)} t cutoffs, max mass difference {max(errors):.2e}, {scipy}"


def verify_stdlib_t_and_18pair_sensitivity() -> None:
    cutoff_check = verify_critical_values()

    # Verify exact 18-pair sensitivity mean on raw runs/004/results.json (excluding 1001/2001 & 1011/2011)
    r004 = json.loads((ROOT / "runs" / "004" / "results.json").read_text(encoding="utf-8"))["records"]
    k8_18 = [r for r in r004.values() if r["K"] == 8 and r["pairIndex"] >= 2]
    assert len(k8_18) == 18
    assert {(r["seedA"], r["seedB"]) for r in k8_18} == {
        (1001 + 10*i, 2001 + 10*i) for i in range(2, 20)
    }
    for r in k8_18:
        c = r["cross"]
        assert abs(c["ownMean"] - (c["AA"] + c["BB"])/2) < 1e-12
        assert abs(c["crossMean"] - (c["AB"] + c["BA"])/2) < 1e-12
    own18 = sum(r["cross"]["ownMean"] for r in k8_18) / 18.0
    cross18 = sum(r["cross"]["crossMean"] for r in k8_18) / 18.0
    assert abs(own18 - 0.9888957778710178) < 1e-12
    assert abs(cross18 - 0.08408703907318534) < 1e-12
    print(
        f"[REPRO 3/3] {cutoff_check}. "
        f"runs/004 K=8 n=18 sensitivity: own={own18*100:.5f}% ({own18*100:.2f}%), cross={cross18*100:.5f}% ({cross18*100:.2f}%)"
    )


def main() -> int:
    verify_009_independent_recompute()
    verify_true_empty_dir_retrain(4, 17)
    verify_true_empty_dir_retrain(8, 0)
    verify_stdlib_t_and_18pair_sensitivity()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
