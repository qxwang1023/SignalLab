"""Out-of-sample preflight using a reserved pilot triple, independent of outcome files."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bilateral_switches as switch
from bilateral_design import seed_row, trainer
import signallab_py as slp
from register_bilateral_switches import define


class SwitchProbe(unittest.TestCase):
    def test_inputs_and_streams(self):
        cfg, seeds = trainer("pilot"), seed_row("pilot", 2)
        teams = {key: slp.create_pair_state(seed, key, cfg) for key, seed in seeds.items()}
        for team in teams.values():
            slp.train_pair_to_episodes(team, 15000, cfg)
        before = str([t[r]["logits"] for t in teams.values() for r in ("sender", "receiver")])
        for block, arms in (("053", ["P8", "P8Match"]), ("054", ["Plain", "Keep65", "Recall"])):
            plan = define(block)
            for d in ("AB", "BA"):
                outputs = [switch.run_series(plan, teams, seeds, d, arm) for arm in arms]
                states = [switch.check_series(x, plan, seeds, d) for x in outputs]
                for j in range(1, len(arms)):
                    self.assertEqual(states[0], states[j])
                    self.assertEqual(outputs[0]["first"], outputs[j]["first"])
                if block == "054":
                    for i in range(3):
                        self.assertEqual(outputs[0]["cycles"][i]["stayNew"], outputs[1]["cycles"][i]["stayNew"])
                    self.assertNotEqual(outputs[0]["cycles"][0]["returnS"][0]["logits"],
                                        outputs[2]["cycles"][0]["returnS"][0]["logits"])
        self.assertEqual(before, str([t[r]["logits"] for t in teams.values() for r in ("sender", "receiver")]))


if __name__ == "__main__":
    unittest.main()
