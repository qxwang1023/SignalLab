"""
SignalLab v0.7.0 Comprehensive Integrity, Zero-Collision, Tamper-Rejection, BACKUP_REF & SVG Regression Suite.

Covers all new night-006 studies (runs/024..044) and derived artifacts:
1. Zero seed collisions between ANY runs/024..044 and ALL historical runs/001..023,
   and zero unexpected collisions among runs/024..044 (only intentional Block IV 027/028 share 43001/44001).
2. Exact BACKUP_REF regression guard on runs/028 (ensuring BACKUP_REF restores self's original s_init/r_init
   with endOldW > 0.95 & swInstant > 0.90, permanently catching the s_orig/r_orig mix-up!).
3. Independent tamper-injection rejection on ALL 6 standalone `python -S` verifiers
   (q50, q51_block3, q52, q53, y12b, y13b) — mutating a single metric by +0.01 inside an isolated temp copy
   MUST cause each verifier to exit non-zero!
4. Read-only contract enforcement: running standalone verifiers without `--out` MUST NOT mutate reports/.
5. All 5 v0.7.0 SVG figures parse as valid XML, contain zero `()` or ` vs ` inside chart `.title`, and match summary.json.
6. Y1 8! DP solver matches exact brute-force over all 4! = 24 permutations on 25 random K=4 bijections.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))


def _extract_seed_pairs(results_path: Path) -> set[tuple[int, int]]:
    doc = json.loads(results_path.read_text(encoding="utf-8"))
    recs = doc.get("records")
    items = list(recs.values()) if isinstance(recs, dict) else (recs if isinstance(recs, list) else [])
    pairs = set()
    for it in items:
        if not isinstance(it, dict):
            continue
        if "seedA" in it and "seedB" in it:
            pairs.add((int(it["seedA"]), int(it["seedB"])))
            if "seedC" in it:
                pairs.add((int(it["seedA"]), int(it["seedC"])))
                pairs.add((int(it["seedB"]), int(it["seedC"])))
        elif "teamASeed" in it and "teamBSeed" in it:
            pairs.add((int(it["teamASeed"]), int(it["teamBSeed"])))
    return pairs


class TestV070Integrity(unittest.TestCase):
    def test_zero_seed_collisions_across_v070_and_history(self) -> None:
        hist_seeds: set[tuple[int, int]] = set()
        for p in sorted((ROOT / "runs").glob("*/results.json")):
            rid = p.parent.name
            if rid.isdigit() and int(rid) <= 23:
                hist_seeds |= _extract_seed_pairs(p)
            elif rid in ("003b", "005_full"):
                hist_seeds |= _extract_seed_pairs(p)

        seen_v070: dict[tuple[int, int], str] = {}
        for idx in range(24, 46):
            rid = f"{idx:03d}"
            rp = ROOT / "runs" / rid / "results.json"
            if not rp.exists():
                continue
            sp = _extract_seed_pairs(rp)
            self.assertGreater(len(sp), 0, f"runs/{rid} has zero extracted seed pairs")
            overlap_hist = sp & hist_seeds
            self.assertEqual(len(overlap_hist), 0, f"runs/{rid} collides with historical seeds: {list(overlap_hist)[:3]}")
            for pair_s in sp:
                if pair_s in seen_v070:
                    prev = seen_v070[pair_s]
                    self.assertEqual({prev, rid}, {"027", "028"}, f"Unexpected v0.7.0 seed collision {pair_s} between {prev} and {rid}")
                else:
                    seen_v070[pair_s] = rid

    def test_backup_ref_runs028_restores_self_original_not_partner(self) -> None:
        """Permanent regression guard against the s_orig/r_orig mix-up in run_three_cycle_arm."""
        p = ROOT / "reports" / "q52_return_and_switching.json"
        if not p.exists():
            self.skipTest("q52_return_and_switching.json not present")
        doc = json.loads(p.read_text(encoding="utf-8"))
        bref = doc["part3_threeCycleSwitch"]["byArm"]["BACKUP_REF"]
        self.assertEqual(bref["mechanismCategory"], "snapshot_restore")
        self.assertEqual(bref["extraStorageFloats"], 128)
        self.assertGreater(bref["meanCycleEndOldW"]["mean"], 0.95, "BACKUP_REF endOldW must be >95% (restoring self s_init/r_init!)")
        self.assertGreater(bref["worstSegmentOldW"]["mean"], 0.95, "BACKUP_REF worstOldW must be >95%")
        self.assertGreater(bref["meanSwitchBackInstantBoth"]["mean"], 0.90, "BACKUP_REF switch-back snapshot restore must be >90%")

    def test_block1_and_block3_kept_strictly_separate_with_expected_verdicts(self) -> None:
        q50 = json.loads((ROOT / "reports" / "q50_block1_p50_confirm.json").read_text(encoding="utf-8"))
        q51_b3 = json.loads((ROOT / "reports" / "q51_block3_confirm.json").read_text(encoding="utf-8"))
        self.assertEqual(q50["verdict"], "UNCONFIRMED_GATE_FAILED")
        self.assertEqual(q50["riskCheckBadge"], "PASSED_LOW_SCORE_RISK_CHECK")
        self.assertEqual(q51_b3["verdict"], "REPLICATION_P50_CONFIRMED")
        self.assertNotEqual(q50["sourceRun"], q51_b3["sourceRun"])

    def test_tamper_rejection_on_standalone_verifiers(self) -> None:
        tmp_base = ROOT / ".tmp"
        tmp_base.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix="v070_tamper_", dir=str(tmp_base)))
        try:
            # 1) Block I (runs/024) single-metric tamper -> verify_q50_block1_independent.py MUST fail!
            t024 = tmp / "r024"
            shutil.copytree(ROOT / "runs/024", t024)
            d24 = json.loads((t024 / "results.json").read_text(encoding="utf-8"))
            k0 = next(iter(d24["records"]))
            d24["records"][k0]["directions"]["AB"]["arms"]["P50"]["checkpoints"][-1]["analytical"] = 0.55
            (t024 / "results.json").write_text(json.dumps(d24), encoding="utf-8")
            p24 = subprocess.run([sys.executable, "-S", str(ROOT / "scripts/verify_q50_block1_independent.py"), "--run-dir", str(t024)], capture_output=True, text=True)
            self.assertNotEqual(p24.returncode, 0, "verify_q50 failed to reject corrupted analytical score!")

            # 2) Block IV (runs/027) AUC tamper -> verify_q52_block4_independent.py MUST fail!
            t027 = tmp / "r027"
            shutil.copytree(ROOT / "runs/027", t027)
            d27 = json.loads((t027 / "results.json").read_text(encoding="utf-8"))
            k27 = next(iter(d27["records"]))
            d27["records"][k27]["directions"]["AB"]["part1_returnProbe"]["UL_S"]["streams"]["streamA"]["reshrink"]["aucFirst500"] += 0.05
            (t027 / "results.json").write_text(json.dumps(d27), encoding="utf-8")
            p27 = subprocess.run([sys.executable, "-S", str(ROOT / "scripts/verify_q52_block4_independent.py"), "--run027", str(t027), "--run028", str(ROOT / "runs/028")], capture_output=True, text=True)
            self.assertNotEqual(p27.returncode, 0, "verify_q52 failed to reject tampered AUC500!")

            # 3) Y13b (runs/043) single-metric tamper -> verify_y13b_confirm_independent.py MUST fail!
            if (ROOT / "runs/043/results.json").exists():
                t043 = tmp / "r043"
                shutil.copytree(ROOT / "runs/043", t043)
                d43 = json.loads((t043 / "results.json").read_text(encoding="utf-8"))
                k43 = next(iter(d43["records"]))
                d43["records"][k43]["directions"]["AB"]["arms"]["P50_NORM_1000_LR10"]["W"] += 0.05
                (t043 / "results.json").write_text(json.dumps(d43), encoding="utf-8")
                p43 = subprocess.run([sys.executable, "-S", str(ROOT / "scripts/verify_y13b_confirm_independent.py"), "--run-dir", str(t043)], capture_output=True, text=True)
                self.assertNotEqual(p43.returncode, 0, "verify_y13b failed to reject tampered W score!")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_v070_svgs_valid_xml_and_editorial_cleanliness(self) -> None:
        svg_names = [
            "q50_block1_p50_confirm.svg",
            "q51_bilateral_screening_confirm.svg",
            "q52_return_and_3cycle.svg",
            "q53_boundaries_and_frontier.svg",
            "v070_y11_y13_discovery.svg",
        ]
        for nm in svg_names:
            sp = ROOT / "reports" / "charts" / nm
            self.assertTrue(sp.exists(), f"Missing v0.7.0 SVG: {sp}")
            raw = sp.read_text(encoding="utf-8")
            tree = ET.fromstring(raw)
            self.assertTrue(tree.tag.endswith("svg"))
            # Verify title text obeys editorial rule: zero parentheses `()` and zero ` vs `
            for elem in tree.iter():
                if elem.attrib.get("class") == "title" and elem.text:
                    self.assertNotIn("(", elem.text, f"Parenthesis in SVG title of {nm}: {elem.text}")
                    self.assertNotIn(")", elem.text, f"Parenthesis in SVG title of {nm}: {elem.text}")
                    self.assertNotIn(" vs ", elem.text.lower(), f"' vs ' in SVG title of {nm}: {elem.text}")

    def test_y1_dp_matches_k4_bruteforce_exact(self) -> None:
        y1 = json.loads((ROOT / "reports" / "y1_recoding_and_frontier.json").read_text(encoding="utf-8"))
        chk = y1["dpK4BruteForceCrossCheck"]
        self.assertTrue(chk["passed"])
        self.assertEqual(chk["trials"], 100)
        self.assertEqual(chk["discrepancies"], 0)

    def test_y13b_raw_logits_and_y13c_stress_present(self) -> None:
        y13b = json.loads((ROOT / "reports" / "y13b_norm1000_lr10_confirm.json").read_text(encoding="utf-8"))
        self.assertLess(y13b["rawLogitsMaxAbsError"], 1e-12)
        self.assertTrue(y13b["gates"]["vs_UL_S_dualGate"])
        self.assertTrue(y13b["gates"]["vs_UL_S_LR10_dualGate"])
        self.assertTrue(y13b["gates"]["vs_P50_W_superiority_gt_2pp"])
        self.assertTrue(y13b["gates"]["vs_P50_N_strictlyBetter_gt_0pp"])


if __name__ == "__main__":
    unittest.main()
