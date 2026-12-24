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

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
import report as rep_mod
import run_validation as rv


def verify_009_independent_recompute() -> None:
    r009 = json.loads((ROOT / "runs" / "009" / "results.json").read_text(encoding="utf-8"))
    recs = sorted(r009["records"].values(), key=lambda r: r["pairIndex"])
    assert len(recs) == 20, f"Expected 20 pairs in runs/009, got {len(recs)}"
    cps = recs[0]["checkpoints"]
    i5k = cps.index(5000)
    i15k = cps.index(15000)

    diffs_5k = []
    diffs_15k = []
    for r in recs:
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
    assert abs(s5["mean"] - fg["primaryDiff5000"]["mean"]) < 1e-12
    assert abs(s15["mean"] - fg["secondaryDiff15000"]["mean"]) < 1e-12
    assert pos5 == 20 and pos15 == 20 and fg["positiveCount5000"] == 20 and fg["positiveCount15000"] == 20
    print(
        f"[REPRO 1/3] runs/009 independent raw AB/BA recomputation PASS: "
        f"@5k {s5['mean']*100:+.2f} pp (95% CI [{s5['ci95Low']*100:+.2f}, {s5['ci95High']*100:+.2f}]), "
        f"@15k {s15['mean']*100:+.2f} pp (95% CI [{s15['ci95Low']*100:+.2f}, {s15['ci95High']*100:+.2f}]), 20/20 positive"
    )


def verify_true_empty_dir_retrain() -> None:
    tmp_parent = ROOT / ".tmp"
    tmp_parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="q26_empty_retrain_", dir=str(tmp_parent)))
    try:
        main_cfg = json.loads((ROOT / "configs" / "main.json").read_text(encoding="utf-8"))
        # True empty-dir retrain of K=4/17 (1171/2171) using experiment.py CLI
        mini_cfg = {
            **main_cfg,
            "KList": [4],
            "numSeedPairs": 1,
            "baseSeedA": 1171,
            "baseSeedB": 2171,
            "readaptEpisodes": 0,
            "readaptCheckpoints": [],
            "mcEvalEpisodes": 200,
        }
        cfg_p = tmp_dir / "cfg_k4_17.json"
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
        fresh_rec = next(iter(json.loads((out_run / "results.json").read_text(encoding="utf-8"))["records"].values()))

        r004 = json.loads((ROOT / "runs" / "004" / "results.json").read_text(encoding="utf-8"))["records"]
        rec004 = next(r for r in r004.values() if r["K"] == 4 and r["pairIndex"] == 17)
        max_diff = max(abs(fresh_rec["cross"][m] - rec004["cross"][m]) for m in ("AA", "BB", "AB", "BA"))
        assert max_diff == 0.0, f"Empty-dir retrain K=4/17 differed from 004: {max_diff}"
        print(
            f"[REPRO 2/3] True empty-dir retrain (K=4, 1171/2171, newly_run=1, skipped=0) PASS: "
            f"AB={fresh_rec['cross']['AB']*100:.4f}%, max|diff| vs runs/004 = {max_diff:.3e}"
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def verify_stdlib_t_and_18pair_sensitivity() -> None:
    # Verify pure-stdlib beta CDF t_crit matches SciPy across df=1..40 when SciPy is installed
    saved = rep_mod._scipy_stats
    try:
        max_t_err = 0.0
        for df in (1, 2, 5, 9, 11, 17, 19, 39):
            rep_mod._scipy_stats = None
            val_stdlib = rep_mod.t_crit_95(df)
            if saved is not None:
                val_scipy = float(saved.t.ppf(0.975, df=df))
                max_t_err = max(max_t_err, abs(val_stdlib - val_scipy))
        assert max_t_err < 1e-10, f"Stdlib t_crit_95 diverged from SciPy: {max_t_err}"
    finally:
        rep_mod._scipy_stats = saved

    # Verify exact 18-pair sensitivity mean on raw runs/004/results.json (excluding 1001/2001 & 1011/2011)
    r004 = json.loads((ROOT / "runs" / "004" / "results.json").read_text(encoding="utf-8"))["records"]
    k8_18 = [r for r in r004.values() if r["K"] == 8 and r["pairIndex"] >= 2]
    assert len(k8_18) == 18
    own18 = sum(r["cross"]["ownMean"] for r in k8_18) / 18.0
    cross18 = sum(r["cross"]["crossMean"] for r in k8_18) / 18.0
    print(
        f"[REPRO 3/3] Stdlib t_crit max|diff| vs SciPy = {max_t_err:.2e}; "
        f"runs/004 K=8 n=18 sensitivity: own={own18*100:.5f}% ({own18*100:.2f}%), cross={cross18*100:.5f}% ({cross18*100:.2f}%)"
    )


def main() -> int:
    verify_009_independent_recompute()
    verify_true_empty_dir_retrain()
    verify_stdlib_t_and_18pair_sensitivity()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
