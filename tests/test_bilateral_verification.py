"""Numerical and adversarial checks using disposable copies of a sealed study."""
from __future__ import annotations

from copy import deepcopy
from itertools import permutations
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_bilateral as report
import bilateral_io as store
from bilateral_design import PROTOCOL
from bilateral_diagnostics import conflict, paired_tail
from study_archive import digest, read
from verify_bilateral import critical, correct, verify


class BilateralNumbers(unittest.TestCase):
    def test_exact_bound_exhaustive_up_to_six_symbols(self):
        # Relabeling symbols turns the first reference into the identity.
        for n in range(2, 7):
            a = tuple(range(n))
            perms = list(permutations(a))
            overlap_a = [sum(i == x for i, x in enumerate(p)) for p in perms]
            for b in perms:
                best = max(min(h, sum(x == y for x, y in zip(p, b))) for p, h in zip(perms, overlap_a))
                self.assertEqual(conflict(a, b)["maxMinGreedy"], best/n)
        self.assertIsNone(conflict((0, 0), (1, 0)))
        self.assertEqual(conflict(tuple(range(8)), (1, 2, 3, 4, 5, 6, 7, 0))["maxMinGreedy"], .375)
        self.assertEqual(paired_tail([False]*5, [True]*5)["twoSided"], .0625)

    def test_inverse_t_and_channel(self):
        for n, value in PROTOCOL["t975"].items():
            self.assertAlmostEqual(critical(int(n)), value, places=12)
        for k in (2, 4, 8):
            s = [[int(i % k == j) for j in range(k)] for i in range(8)]
            r = [[int(i == j) for j in range(8)] for i in range(k)]
            self.assertAlmostEqual(correct(s, r, 0), k/8)
            self.assertAlmostEqual(correct(s, r, 0.2), .8*k/8)
            self.assertAlmostEqual(correct(s, r, (k-1)/k), .125)
            arbitrary = [[(j+1)/36 for j in range(8)] for _ in range(k)]
            self.assertAlmostEqual(correct(s, arbitrary, 0.3), .125)

    def test_risk_is_directional_and_precedes_pair_averaging(self):
        rows = []
        for d, a, b in (("AB", .125, .875), ("BA", .75, .25)):
            point = {m: .5 for m in report.METRICS}
            rows.append(dict(point, direction=d, i=0, S=a, R=b, W=min(a, b)))
        result, pairs, low = report.aggregate(rows, 1.0)
        self.assertEqual(result["W"], .1875)
        self.assertNotEqual(result["W"], min(result["S"], result["R"]))
        self.assertEqual(low, [[0, "AB"]])
        self.assertEqual((result["anyLowPairs"], result["lowPairMeans"]), (1, 0))

    def test_hash_consistent_relabel_and_permuted_direction(self):
        plan = store.plan_for("046")
        data = store.load(ROOT / "runs/046", plan)
        for field in ("swap", "point", "order"):
            raw = deepcopy(data["records"][0])
            runs = raw["directions"]["AB"]
            if field == "swap":
                runs["N10"], runs["P10"] = runs["P10"], runs["N10"]
            elif field == "point":
                runs["N10"][1]["logits"] = runs["N10"][2]["logits"]
            else:
                raw["directions"]["AB"], raw["directions"]["BA"] = raw["directions"]["BA"], raw["directions"]["AB"]
            raw["sha256"] = digest({k: v for k, v in raw.items() if k != "sha256"})
            with self.subTest(field=field), self.assertRaises(ValueError):
                store.validate({**store.header(plan), "records": [raw]}, plan, partial=True)

    def test_metadata_and_manifest_before_skip(self):
        (ROOT / ".tmp").mkdir(exist_ok=True)
        plan = store.plan_for("046")
        with tempfile.TemporaryDirectory(dir=ROOT / ".tmp") as tmp:
            folder = Path(tmp)
            for f in ("config_used.json", "run_manifest.json"):
                shutil.copyfile(ROOT / "runs/046" / f, folder / f)
            store.save(folder / "results.json", {**store.header(plan), "records": []})
            store.load(folder, plan, partial=True)
            m = read(folder / "run_manifest.json")
            m["sourceSha256"]["signallab_py.py"] = "f" * 64
            store.save(folder / "run_manifest.json", m)
            with self.assertRaises(ValueError):
                store.load(folder, plan, partial=True)

    def test_published_outcome_and_numeric_crosscheck(self):
        plan = store.plan_for("046")
        folder = ROOT / "runs/046"
        summary, rows = report.analyze(plan, folder)
        audit = verify(plan, folder, summary, rows)
        self.assertEqual(audit["checkpoints"], 7680)
        self.assertLess(audit["maxAbsDifference"], 2e-12)
        primary = summary["comparisons"]["5000"]["N10-P10"]
        self.assertEqual(primary["passed"], {"N": True, "W": False})
        self.assertTrue(primary["riskNoWorse"])
        primary["both"] = True
        with self.assertRaisesRegex(ValueError, "Bad decision"):
            verify(plan, folder, summary)


if __name__ == "__main__":
    unittest.main()
