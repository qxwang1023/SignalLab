"""Private-action semantics, turn accounting and independent trace reconstruction."""
import base64
from copy import deepcopy
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bilateral_conventions import LocalPlayer, invert, agreed_map, repair, run_series, check_series
from bilateral_design import seed_row
from bilateral_io import encode
from register_conventions import define
from verify_conventions import verify_trace, convention
import signallab_py as slp


class ConventionChecks(unittest.TestCase):
    def test_inverse_role_beliefs_and_shared_solution(self):
        rng = random.Random(828)
        for _ in range(300):
            a = tuple(rng.sample(range(8), 8))
            decoder = tuple(rng.sample(range(8), 8))
            s = LocalPlayer("sender", a)
            r = LocalPlayer("receiver", decoder)
            for target in range(8):
                r.learn(a[target], target, 1)
                s.learn(target, decoder.index(target), 1)
            for rule in ("whole", "split", "sender"):
                z = s.result(rule)
                self.assertEqual(z, invert(r.result(rule)))
                self.assertEqual(z, agreed_map(a, decoder, rule))
                self.assertEqual(list(z), convention(list(a), list(decoder), rule))
                if rule == "split":
                    self.assertGreaterEqual(sum(i == j for i, j in zip(z, a)), 3)
                    self.assertGreaterEqual(sum(i == j for i, j in zip(z, invert(decoder))), 3)
        self.assertEqual(repair([3,3,3,4,2,1,5,5]), (3,0,6,4,2,1,5,7))

    def test_each_action_comes_from_local_history(self):
        seeds = seed_row("pilot", 3)
        seeds.pop("C")
        for p in (0.0, .2):
            plan = define("055")
            plan["config"]["noiseP"] = p
            cfg = plan["config"]
            teams = {k: slp.create_pair_state(v,k,cfg) for k,v in seeds.items()}
            for t in teams.values():
                slp.train_pair_to_episodes(t,15000,cfg)
            row = {"seeds": seeds, "originals": {k:encode(t["sender"]["logits"], t["receiver"]["logits"])
                                                   for k,t in teams.items()}}
            for d in ("AB", "BA"):
                states = []
                for arm in ("Keep65", "Split100", "Split400", "Sender", "Whole"):
                    play = run_series(plan, teams[d[0]]["sender"], teams[d[1]]["receiver"], seeds,d,arm)
                    states.append(check_series(play,plan,seeds,d,arm))
                    if "probe" not in play:
                        continue
                    spec = plan["details"]["players"][arm]
                    result = verify_trace(row,d,play,spec,p)
                    if arm == "Split400" and not p:
                        self.assertEqual(result["wrongEstimate"], 0)
                        self.assertEqual(result["disagreement"], 0)
                    bad = deepcopy(play)
                    trace = bytearray(base64.b64decode(bad["probe"]["trace"]))
                    trace[3] = (trace[3]+1)%8
                    bad["probe"]["trace"] = base64.b64encode(trace).decode("ascii")
                    with self.assertRaisesRegex(ValueError,"local information"):
                        verify_trace(row,d,bad,spec,p)
                self.assertTrue(all(x == states[0] for x in states))


if __name__ == "__main__":
    unittest.main()
