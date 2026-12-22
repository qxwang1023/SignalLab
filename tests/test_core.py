"""
Python unit tests for SignalLab parity core (scripts/signallab_py.py) and
experiment invariants. Run with: python -m unittest tests/test_core.py -v
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import signallab_py as slp


class TestSignalLabCore(unittest.TestCase):
    def test_uniform_policy_exact_12_5_percent(self):
        for K in (2, 4, 8):
            S = [[1.0 / K] * K for _ in range(8)]
            R = [[1.0 / 8] * 8 for _ in range(K)]
            acc = slp.compute_analytical_accuracy(S, R, 0.0)
            self.assertAlmostEqual(acc, 0.125, places=12)
            mc = slp.sample_accuracy(S, R, 4000, slp.PRNG(1000 + K), 0.0)
            self.assertLessEqual(abs(mc["sampledAccuracy"] - 0.125), 4.0 * mc["standardError"])

    def test_identity_8_symbol_100_percent(self):
        S = [[1.0 if i == j else 0.0 for j in range(8)] for i in range(8)]
        R = [[1.0 if i == j else 0.0 for j in range(8)] for i in range(8)]
        self.assertAlmostEqual(slp.compute_analytical_accuracy(S, R, 0.0), 1.0, places=12)
        self.assertAlmostEqual(slp.compute_greedy_accuracy(S, R, 0.0), 1.0, places=12)

    def test_derangement_0_percent(self):
        S = [[1.0 if i == j else 0.0 for j in range(8)] for i in range(8)]
        R = [[1.0 if (i + 1) % 8 == j else 0.0 for j in range(8)] for i in range(8)]
        self.assertAlmostEqual(slp.compute_analytical_accuracy(S, R, 0.0), 0.0, places=12)

    def test_4_symbol_valid_construction_50_percent(self):
        S = [[1.0 if j == t // 2 else 0.0 for j in range(4)] for t in range(8)]
        R = [[1.0 if c == m * 2 else 0.0 for c in range(8)] for m in range(4)]
        self.assertAlmostEqual(slp.compute_analytical_accuracy(S, R, 0.0), 0.5, places=12)

    def test_extreme_logits_softmax(self):
        for vec in ([-1000.0, 1000.0], [1e6, 1e6 - 1.0, 1e6 - 2.0], [500.0, 500.0, -500.0]):
            p = slp.softmax_row(vec)
            self.assertAlmostEqual(sum(p), 1.0, places=12)
            self.assertTrue(all(math.isfinite(x) and 0.0 <= x <= 1.0 for x in p))
        with self.assertRaises(ValueError):
            slp.softmax_row([0.0, float("nan")])
        with self.assertRaises(ValueError):
            slp.softmax_row([0.0, float("inf")])

    def test_noise_invariants(self):
        eye = [[1.0 if i == j else 0.0 for j in range(8)] for i in range(8)]
        self.assertAlmostEqual(slp.compute_analytical_accuracy(eye, eye, 0.0), 1.0, places=12)
        self.assertAlmostEqual(slp.compute_analytical_accuracy(eye, eye, 7.0 / 8.0), 0.125, places=12)
        for K in (2, 4, 8):
            cfg = slp.merge_config({"K": K, "lr": 0.5, "batchSize": 25})
            p = slp.create_pair_state(500 + K, "A", cfg)
            slp.train_pair_to_episodes(p, 500, cfg)
            S = slp.softmax_matrix(p["sender"]["logits"])
            R = slp.softmax_matrix(p["receiver"]["logits"])
            self.assertAlmostEqual(
                slp.compute_analytical_accuracy(S, R, (K - 1) / K), 0.125, places=12
            )

    def test_population_invariants(self):
        cfg = slp.merge_config({"K": 8, "lr": 0.35, "batchSize": 25})
        pop1 = slp.create_population(111, "P1", "rotating", 3, 2, cfg)
        pop2 = slp.create_population(222, "P2", "rotating", 3, 2, cfg)
        slp.train_population_to_episodes_per_agent(pop1, 300, cfg)
        slp.train_population_to_episodes_per_agent(pop2, 300, cfg)
        slp.verify_population_invariants(pop1)
        slp.verify_population_invariants(pop2)
        self.assertEqual(pop1["senderEpisodes"], [300, 300, 300])
        self.assertEqual(pop1["receiverEpisodes"], [300, 300, 300])
        res = slp.evaluate_population_group(pop1, pop2, 0.0)
        self.assertTrue(0.0 <= res["seenWithin"] <= 1.0)
        self.assertTrue(0.0 <= res["heldOutWithin"] <= 1.0)
        self.assertTrue(0.0 <= res["crossPopulation"] <= 1.0)


if __name__ == "__main__":
    unittest.main()
