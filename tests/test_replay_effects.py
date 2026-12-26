"""A replay is diagnostic only. Compare its summaries with the unrounded table."""
from __future__ import annotations

from copy import deepcopy
import csv
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from replay_effects import replay_effects


class Sensitivity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.studies = json.loads((ROOT / "reports/v080_bilateral.json").read_bytes())["blocks"]
        cls.data = {b: {} for b in ("046", "049", "050", "051", "052", "059", "061")}
        with (ROOT / "reports/v080_directions.csv").open(encoding="utf8", newline="") as f:
            for r in csv.DictReader(f):
                if r["block"] not in cls.data:
                    continue
                i, d, m = int(r["i"]), r["direction"], r["arm"]
                row = cls.data[r["block"]].setdefault(
                    (i, d, m), dict(i=i, direction=d, arm=m, endpoints={}))
                assert r["ep"] not in row["endpoints"]
                row["endpoints"][r["ep"]] = {k: float(r[k]) for k in ("N", "S", "R", "success")}

    def test_csv_matches_all_saved_intervals_and_decisions(self):
        self.assertEqual(sum(len(v) for v in self.data.values()), 4480)
        checked = 0
        for b, rows in self.data.items():
            study = self.studies[b]["result"]
            result = replay_effects(study, list(rows.values()))
            for endpoint in result.values():
                for m in endpoint["methods"].values():
                    self.assertFalse(any(m["lowCountDifference"].values()))
                    for x in m["meanDifference"].values():
                        self.assertLess(abs(x), 1e-14)
                for c in endpoint["comparisons"].values():
                    checked += 1
                    self.assertFalse(c["changedGates"])
                    self.assertFalse(c["changedRiskDecision"])
                    for k in ("meanDifference", "lowerDifference"):
                        for x in c[k].values():
                            self.assertLess(abs(x), 1e-14)
        self.assertEqual(checked, 33)

    def test_single_direction_before_pair_average_and_delayed_drift(self):
        study = self.studies["050"]["result"]
        raw = deepcopy(self.data["050"])
        changed = raw[14, "AB", "Keep65"]["endpoints"]["15000"]
        old = min(changed["S"], changed["R"])
        changed["S"] = 0
        result = replay_effects(study, list(raw.values()))
        def delta(time):
            return result[time]["comparisons"]["Keep65-N10"]["meanDifference"]
        self.assertAlmostEqual(delta("5000")["W"], 0)
        self.assertAlmostEqual(delta("15000")["W"], -old / (2*study["n"]))
        self.assertAlmostEqual(delta("15000")["N"], 0)

    def test_gate_changes_and_incomplete_trials(self):
        study = self.studies["049"]["result"]
        data = deepcopy(list(self.data["049"].values()))
        for trial in data:
            if trial["arm"] == "Keep65":
                trial["endpoints"]["5000"].update(N=0, R=0)
        result = replay_effects(study, data)
        pair = result["5000"]["comparisons"]["Keep65-N10"]
        self.assertEqual(set(pair["changedGates"]), {"N", "W"})
        self.assertTrue(pair["changedRiskDecision"])
        for broken in (data[1:], data + data[:1]):
            with self.assertRaises(ValueError):
                replay_effects(study, broken)
        data[0]["endpoints"]["5000"]["S"] = float("nan")
        with self.assertRaises(ValueError):
            replay_effects(study, data)
        data[0]["endpoints"] = {}
        with self.assertRaises(ValueError):
            replay_effects(study, data)


if __name__ == "__main__":
    unittest.main()
