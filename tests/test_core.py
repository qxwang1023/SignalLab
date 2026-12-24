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

    def test_instrumented_batch_bit_identical_to_py_ref_v1(self):
        cfg = slp.merge_config({"K": 8, "algoVersion": "py-ref-v1"})
        # 1. Without decay (decay_factor=1.0): 40 batches bit-identical to train_batch
        p_ref = slp.create_pair_state(13001, "A", cfg)
        p_ins = slp.create_pair_state(13001, "A", cfg)
        for _ in range(40):
            r_ref = slp.train_batch(p_ref, cfg)
            r_ins = slp.train_batch_instrumented(p_ins, cfg, decay_factor=1.0, decay_until=0)
            self.assertEqual(r_ins["hits"], r_ref["hits"])
            self.assertEqual(r_ins["decayDeltaNorm"], 0.0)
            self.assertGreaterEqual(r_ins["rewardGradNorm"], 0.0)
            self.assertGreater(r_ins["entropyGradNorm"], 0.0)
            self.assertGreater(r_ins["policyStepNorm"], 0.0)
        self.assertEqual(p_ref["trainRng"].get_state(), p_ins["trainRng"].get_state())
        self.assertEqual(p_ref["sender"]["logits"], p_ins["sender"]["logits"])
        self.assertEqual(p_ref["receiver"]["logits"], p_ins["receiver"]["logits"])
        self.assertEqual(
            slp.policy_fingerprint(p_ref["sender"], p_ref["receiver"]),
            slp.policy_fingerprint(p_ins["sender"], p_ins["receiver"]),
        )

        # 2. With decay (0.96 for first 2000 ep): bit-identical to runs/009 decay loop
        p_ref_d = slp.create_pair_state(13001, "A", cfg)
        p_ins_d = slp.create_pair_state(13001, "A", cfg)
        for _ in range(100):
            if p_ref_d["episodes"] < 2000:
                for row in p_ref_d["sender"]["logits"]:
                    for j in range(len(row)):
                        row[j] *= 0.96
                for row in p_ref_d["receiver"]["logits"]:
                    for j in range(len(row)):
                        row[j] *= 0.96
            slp.train_batch(p_ref_d, cfg)
            res_d = slp.train_batch_instrumented(p_ins_d, cfg, decay_factor=0.96, decay_until=2000)
            if p_ins_d["episodes"] <= 2000:
                self.assertGreater(res_d["decayDeltaNorm"], 0.0)
            else:
                self.assertEqual(res_d["decayDeltaNorm"], 0.0)
        self.assertEqual(p_ref_d["trainRng"].get_state(), p_ins_d["trainRng"].get_state())
        self.assertEqual(p_ref_d["sender"]["logits"], p_ins_d["sender"]["logits"])
        self.assertEqual(p_ref_d["receiver"]["logits"], p_ins_d["receiver"]["logits"])

    def test_q27_seeds_strictly_disjoint_from_all_prior_runs(self):
        import json
        q27_cfg = json.loads((ROOT / "configs" / "forgetting_factorial.json").read_text(encoding="utf-8"))
        q27_seeds = set()
        for i in range(q27_cfg["numSeedPairs"]):
            q27_seeds.add(q27_cfg["baseSeedA"] + i * q27_cfg["seedStep"])
            q27_seeds.add(q27_cfg["baseSeedB"] + i * q27_cfg["seedStep"])
        self.assertEqual(len(q27_seeds), 40)

        prior_seeds = set()
        for run_name in ("001", "002", "003", "003b", "004", "005", "005_full", "006", "007", "008", "009"):
            rp = ROOT / "runs" / run_name / "results.json"
            if not rp.exists():
                continue
            d = json.loads(rp.read_text(encoding="utf-8"))
            for r in (d.get("records") or {}).values():
                for fld in ("seedA", "seedB", "seedPop1", "seedPop2"):
                    if fld in r:
                        prior_seeds.add(r[fld])
        self.assertEqual(q27_seeds & prior_seeds, set(), f"Seed overlap found: {q27_seeds & prior_seeds}")

    def test_q35_exact_gradient_finite_difference_and_noise_rms(self):
        import gradient_diagnostics as gd

        # 1. Exact uniform analytical identities (K=8, b=1/8, B=25, p=0 -> J=0.125, ||E[g]||=0, RMS=0.0875)
        zS = [[0.0] * 8 for _ in range(8)]
        zR = [[0.0] * 8 for _ in range(8)]
        u = gd.exact_expected_reward_gradient_and_noise_rms(zS, zR, baseline=0.125, batch_size=25, noise_p=0.0)
        self.assertAlmostEqual(u["J"], 0.125, places=15)
        self.assertAlmostEqual(u["exactRewardGradNorm"], 0.0, places=15)
        self.assertAlmostEqual(u["condNoiseRms"], 0.0875, places=12)

        # 2. Central finite-difference verification of E[g_rew] across K in (2, 4, 8) and noiseP in (0.0, 0.2)
        eps = 1e-6
        for K in (2, 4, 8):
            for noise_p in (0.0, 0.2):
                rng = slp.PRNG(7700 + K * 10 + int(noise_p * 100))
                s_logits = [[(rng.next_float() - 0.5) * 3.0 for _ in range(K)] for _ in range(8)]
                r_logits = [[(rng.next_float() - 0.5) * 3.0 for _ in range(8)] for _ in range(K)]
                res = gd.exact_expected_reward_gradient_and_noise_rms(
                    s_logits, r_logits, baseline=0.2, batch_size=25, noise_p=noise_p
                )
                J_ref = slp.compute_analytical_accuracy(
                    slp.softmax_matrix(s_logits), slp.softmax_matrix(r_logits), noise_p
                )
                self.assertAlmostEqual(res["J"], J_ref, places=14)
                max_diff = 0.0
                for t in range(8):
                    for m in range(K):
                        orig = s_logits[t][m]
                        s_logits[t][m] = orig + eps
                        jp = slp.compute_analytical_accuracy(slp.softmax_matrix(s_logits), slp.softmax_matrix(r_logits), noise_p)
                        s_logits[t][m] = orig - eps
                        jm = slp.compute_analytical_accuracy(slp.softmax_matrix(s_logits), slp.softmax_matrix(r_logits), noise_p)
                        s_logits[t][m] = orig
                        fd = (jp - jm) / (2.0 * eps)
                        max_diff = max(max_diff, abs(fd - res["egS"][t][m]))
                for m in range(K):
                    for c in range(8):
                        orig = r_logits[m][c]
                        r_logits[m][c] = orig + eps
                        jp = slp.compute_analytical_accuracy(slp.softmax_matrix(s_logits), slp.softmax_matrix(r_logits), noise_p)
                        r_logits[m][c] = orig - eps
                        jm = slp.compute_analytical_accuracy(slp.softmax_matrix(s_logits), slp.softmax_matrix(r_logits), noise_p)
                        r_logits[m][c] = orig
                        fd = (jp - jm) / (2.0 * eps)
                        max_diff = max(max_diff, abs(fd - res["egR"][m][c]))
                self.assertLess(max_diff, 1e-9, f"Finite-diff mismatch for K={K}, noise_p={noise_p}: {max_diff}")

        # 3. Zero RNG / state perturbation when calling diagnose_pre_update_step
        cfg = slp.merge_config({"K": 8, "algoVersion": "py-ref-v1", "noiseP": 0.0})
        st_a = slp.create_pair_state(4242, "A", cfg)
        st_b = slp.create_pair_state(4242, "A", cfg)
        for _ in range(10):
            rng_before = st_a["trainRng"].get_state()
            diag = gd.diagnose_pre_update_step(st_a, cfg, anneal_ep=st_a["episodes"], step_decay_factor=0.96)
            self.assertEqual(st_a["trainRng"].get_state(), rng_before)
            self.assertGreaterEqual(diag["condNoiseRms"], 0.0)
            slp.train_batch_instrumented(st_a, cfg, decay_factor=0.96, decay_until=2000)
            slp.train_batch_instrumented(st_b, cfg, decay_factor=0.96, decay_until=2000)
        self.assertEqual(st_a["sender"]["logits"], st_b["sender"]["logits"])
        self.assertEqual(st_a["receiver"]["logits"], st_b["receiver"]["logits"])
        self.assertEqual(st_a["trainRng"].get_state(), st_b["trainRng"].get_state())


if __name__ == "__main__":
    unittest.main()
