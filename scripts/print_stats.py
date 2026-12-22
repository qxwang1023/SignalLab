"""Print a concise auditable markdown-ready table of all metrics from reports/summary.json and runs/007/results.json."""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
s = json.loads((ROOT / "reports" / "summary.json").read_text(encoding="utf-8"))

print("=== EXP 1: MAIN SWAP GAP (runs/004) ===")
for k, d in s["main"]["byK"].items():
    print(
        f"K={k} n={d['ownMean']['n']} | bound={d['theoreticalBound']*100:.0f}% | "
        f"own={d['ownMean']['mean']*100:.2f}% (SD {d['ownMean']['sd']*100:.2f}%, 95%CI +/-{d['ownMean']['halfCi95']*100:.2f}%, med {d['ownMean']['median']*100:.2f}%) | "
        f"cross={d['crossMean']['mean']*100:.2f}% (SD {d['crossMean']['sd']*100:.2f}%, 95%CI +/-{d['crossMean']['halfCi95']*100:.2f}%, med {d['crossMean']['median']*100:.2f}%, range {d['crossMean']['min']*100:.2f}%..{d['crossMean']['max']*100:.2f}%) | "
        f"drop={d['swapDrop']['mean']*100:.2f}pp | greedyOwn={d['greedyOwnMean']['mean']*100:.2f}% | "
        f"col={d['collapsedTeams']}/{d['totalTeams']} | worstTeam={d['worstTeamAnalytical']*100:.2f}% | "
        f"mcMAE={d['mcMeanAbsError']*100:.2f}pp mcMax={d['mcMaxAbsError']*100:.2f}pp"
    )

print("\n=== EXP 1: READAPTATION K=8 (runs/004) ===")
ra = s["main"]["byK"]["8"]["readapt"]
for i, ep in enumerate(ra["checkpoints"]):
    sw = ra["swappedMean"][i]
    sc = ra["scratch"][i]
    print(f"ep={ep:5d} | swapped={sw['mean']*100:5.2f}% (+/-{sw['halfCi95']*100:.2f}%) | scratch={sc['mean']*100:5.2f}% (+/-{sc['halfCi95']*100:.2f}%)")

print("\n=== EXP 2: POPULATION (runs/005_full) ===")
for k, modes in s["population"]["byK"].items():
    for mode, md in modes.items():
        print(
            f"K={k} {mode:8s} n={md['seenWithin']['n']} ep={md['episodesPerAgent']} | "
            f"seen={md['seenWithin']['mean']*100:.2f}% (+/-{md['seenWithin']['halfCi95']*100:.2f}%) | "
            f"heldOut={md['heldOutWithin']['mean']*100:.2f}% (+/-{md['heldOutWithin']['halfCi95']*100:.2f}%, range {md['heldOutWithin']['min']*100:.1f}%..{md['heldOutWithin']['max']*100:.1f}%) | "
            f"crossPop={md['crossPopulation']['mean']*100:.2f}% (+/-{md['crossPopulation']['halfCi95']*100:.2f}%, range {md['crossPopulation']['min']*100:.1f}%..{md['crossPopulation']['max']*100:.1f}%)"
        )

print("\n=== EXP 3: CHANNEL NOISE (runs/006) ===")
for k, lvs in s["noise"]["byK"].items():
    for lv in lvs:
        print(
            f"K={k} p={lv['noiseP']:.4f} | cleanTr_testP={lv['cleanTrain_testP_own']['mean']*100:.2f}% (+/-{lv['cleanTrain_testP_own']['halfCi95']*100:.2f}%) | "
            f"noiseTr_testP={lv['noiseTrain_testP_own']['mean']*100:.2f}% (+/-{lv['noiseTrain_testP_own']['halfCi95']*100:.2f}%) | "
            f"noiseTr_test0={lv['noiseTrain_test0_own']['mean']*100:.2f}%"
        )

print("\n=== CANONICAL MISTRANSLATION REPLAY ===")
rep = s["main"]["mistranslationReplay"]
print(json.dumps(rep["event"], indent=2))
