"""Preflight against v0.7, paired streams and stop/resume on excluded seeds only."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import bilateral_io as store
from bilateral_methods import CONTROLS, Method, adapt
from bilateral_design import initial_state, seed_row, stream, trainer
import run_bilateral as run
from run_y13b_confirm import run_arm
import signallab_py as slp
from study_archive import digest, read


def capture(*args):
    points = []
    final = adapt(*args, lambda p, n: points.append(run.record_point(p, n)))
    return final, points


class BilateralPilot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (ROOT / ".tmp").mkdir(exist_ok=True)
        tmp = tempfile.TemporaryDirectory(prefix="v8-pilot-", dir=ROOT / ".tmp")
        cls.addClassCleanup(tmp.cleanup)
        cls.tmp = Path(tmp.name)
        cls.cfg = trainer("pilot")
        cls.seeds = seed_row("pilot", 0)
        cls.ta = slp.create_pair_state(cls.seeds["A"], "A", cls.cfg)
        cls.tb = slp.create_pair_state(cls.seeds["B"], "B", cls.cfg)
        for team in (cls.ta, cls.tb):
            slp.train_pair_to_episodes(team, 15000, cls.cfg)
        cls.plan = run.pilot_plan()

    def test_controls_are_bit_identical_to_y13b(self):
        names = {"UL_S": "UL8", "UL_S_LR10": "UL10", "P50": "P8",
                 "P50_LR10": "P10", "P50_NORM_1000_LR10": "N10"}
        for d, a, b in [("AB", self.ta, self.tb), ("BA", self.tb, self.ta)]:
            seed, _ = stream(self.seeds, d)
            for old, new in names.items():
                with self.subTest(direction=d, old=old):
                    ref = run_arm(old, a["sender"], b["receiver"], a["receiver"], b["sender"],
                                  seed, d, self.cfg)
                    final, _ = capture(a["sender"], b["receiver"], seed, f"y13b-{d}", self.cfg,
                                       CONTROLS[new], [0, 5000])
                    for key, role in (("S", "sender"), ("R", "receiver")):
                        self.assertEqual(ref["logits5k"][key], final[role]["logits"])

    def test_zero_strength_is_identity_and_sampling_is_paired(self):
        args = (self.ta["sender"], self.tb["receiver"], *stream(self.seeds, "AB"), self.cfg)
        steps = self.plan["steps"]
        control = CONTROLS["N10"]
        _, x = capture(*args, control, steps)
        _, y = capture(*args, replace(control, floor=0.50, guardUntil=2000, strength=0, balanceUntil=1000), steps)
        self.assertEqual(x, y)
        _, z = capture(*args, Method(floor=0.45, strength=2, guardUntil=1500, balance=0.3, balanceUntil=1500), steps)
        self.assertNotEqual(x[-1]["logits"], z[-1]["logits"])
        self.assertEqual([p["rng"] for p in x], [p["rng"] for p in z])
        self.assertEqual(x[0]["rng"], initial_state(*stream(self.seeds, "AB")))

    def test_stop_resume_and_independent_complete_run(self):
        path = self.tmp / "stopped"
        stop = self.tmp / "stop"
        def interrupt(plan, i):
            row = original(plan, i)
            stop.touch()
            return row
        original = run.run_pair
        with patch.object(run, "run_pair", interrupt), self.assertRaises(InterruptedError):
            run.execute(path, self.plan, stop=stop)
        self.assertTrue(stop.exists())
        partial = read(path / "results.json")
        self.assertEqual(len(partial["records"]), 1)
        with self.assertRaises(InterruptedError):
            run.execute(path, self.plan, resume=True, stop=stop)
        stop.unlink()
        with self.assertRaises(ValueError):
            store.load(path, self.plan)
        data_path = path / "results.json"
        for key in ("seeds", "direction", "nan", "count", "stream", "hash", "method", "config"):
            with self.subTest(key=key):
                bad = deepcopy(partial)
                row = bad["records"][0]
                points = row["directions"]["AB"]["N10"]
                if key == "seeds":
                    row["seeds"]["A"] += 10
                elif key == "direction":
                    row["directions"]["AB"] = row["directions"]["BA"]
                elif key == "nan":
                    points[-1]["logits"] = "AAAAAAAA+H8A" + points[-1]["logits"][12:]
                elif key == "count":
                    points[1]["hits"] = -1
                elif key == "stream":
                    points[-1]["rng"] += 1
                elif key == "hash":
                    points[-1]["logits"] = points[-2]["logits"]
                elif key == "method":
                    row["directions"]["AB"]["bogus"] = row["directions"]["AB"].pop("N10")
                elif key == "config":
                    bad["plan"] = "0" * 64
                if key != "hash":
                    row["sha256"] = digest({k: v for k, v in row.items() if k != "sha256"})
                store.save(data_path, bad)
                before = data_path.read_bytes()
                with self.assertRaises(ValueError):
                    run.execute(path, self.plan, resume=True)
                self.assertEqual(data_path.read_bytes(), before)
        store.save(data_path, partial)
        run.execute(path, self.plan, resume=True)
        run.execute(self.tmp / "whole", self.plan)
        self.assertEqual(data_path.read_bytes(), (self.tmp / "whole/results.json").read_bytes())

    def test_bad_inputs_fail_before_training(self):
        base = self.tmp / "incomplete"
        store.save(base / "run_manifest.json", store.manifest(self.plan))
        with self.assertRaises(ValueError):
            run.execute(base, self.plan, resume=True)
        with self.assertRaises(ValueError):
            run.execute(base, self.plan)
        self.assertFalse((base / "results.json").exists())
        with self.assertRaises(ValueError):
            store.encode([[float("nan")]], [[1]])
        with self.assertRaises(ValueError):
            store.decode("AA==", 8)
        with self.assertRaises(ValueError):
            Method(unilateral=True)
        with self.assertRaises(ValueError):
            Method(balance=1.2)


if __name__ == "__main__":
    unittest.main()
