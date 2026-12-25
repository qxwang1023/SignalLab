"""
Generate/refresh configs/archived_runs_registry.json (v2) from strictly read-only archived runs (002..023).
Records study role, config path, mode, algoVersion, planHash, K, noiseP, arms, checkpoints, seeds,
allowedReuseOf relations (e.g. 012->011, 018->017, 023->017), study-level canonicalContentSha256,
and per-record canonicalContentSha256 (stripping only volatile timing keys).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import run_validation as rv


SLOT_SPECS = [
    ("ablationLR", "runs/002", None, "ablation", None, "Round-1 LR sweep"),
    ("ablationAC", "runs/003", None, "ablation", None, "Round-1 anti-collapse ablation"),
    ("ablationACExtra", "runs/003b", None, "ablation", None, "Round-1 joint entropy annealing ablation"),
    ("main", "runs/004", None, "pair_swap", None, "Round-1 Experiment 1 (K=2,4,8 x 20 pairs)"),
    ("population", "runs/005_full", None, "population", None, "Round-1 Experiment 2 (fixed vs 3x3 rotating)"),
    ("noise", "runs/006", None, "noise", None, "Round-1 Experiment 3 (channel noise)"),
    ("forgetting", "runs/009", "configs/forgetting.json", "forgetting", None, "Q19 paired forgetting replication (n=20)"),
    ("forgettingFactorial", "runs/010", "configs/forgetting_factorial.json", "forgetting_factorial", None, "Q27 2x2 factorial decay study (n=20)"),
    ("forgettingMechanisms", "runs/011", "configs/forgetting_mechanisms.json", "forgetting_mechanisms", None, "Q34 7-arm mechanism & retention discovery (n=20)"),
    ("ext_g2Anneal", "runs/012", "configs/ext_g2_anneal.json", "forgetting_mechanisms", "forgettingMechanisms", "B1 G2 annealing clock companion (reuses 011 seeds & Arm G)"),
    ("ext_replication", "runs/013", "configs/ext_replication.json", "forgetting_mechanisms", None, "B2 independent seed replication (n=20)"),
    ("ext_k4Boundary", "runs/014", "configs/ext_k4_boundary.json", "forgetting_mechanisms", None, "B3a K=4 p=0 capacity boundary (n=20)"),
    ("ext_noiseP02", "runs/015", "configs/ext_noise_p02.json", "forgetting_mechanisms", None, "B3b K=8 p=0.2 noisy boundary (n=20)"),
    ("q42_screening", "runs/016", "configs/retention_screening.json", "retention_study", None, "Q42 13-arm retention screening (23001/24001, n=20)"),
    ("q43_confirmation", "runs/017", "configs/retention_confirm.json", "retention_study", None, "Q43 independent confirmation of locked UL_S (25001/26001, n=20)"),
    ("q44_returnRetrain", "runs/018", "configs/return_retrain.json", "return_retrain", "q43_confirmation", "Q44 real return retraining & switch-back (branches from 017 ep=5k)"),
    ("x1_k4Repl", "runs/019", "configs/ext_x1_k4_repl.json", "forgetting_mechanisms", None, "X1 fresh K=4 who-changes-first replication (27001/28001, n=20)"),
    ("x2_scheduleDecomp", "runs/020", "configs/ext_x2_schedule.json", "schedule_decomposition", None, "X2 6-arm schedule decomposition (29001/30001, n=20)"),
    ("x3a_noise02", "runs/021", "configs/ext_x3a_noise02.json", "retention_study", None, "X3a noisy K=8 p=0.2 generalization of UL_S (31001/32001, n=20)"),
    ("x3b_k4", "runs/022", "configs/ext_x3b_k4.json", "retention_study", None, "X3b K=4 p=0 generalization of UL_S (33001/34001, n=20)"),
    ("x5_bilateralProbe", "runs/023", None, "bilateral_inertia_probe", "q43_confirmation", "X5 out-of-sample P50/P70 & causal reshrink probe (same seeds as 017)"),
    ("q50_block1", "runs/024", "configs/v070_block1_p50_confirm.json", "v070_study", None, "Q50 Block I formal confirmatory test P50 vs UL_S (37001/38001, n=20)"),
    ("q51_block2", "runs/025", "configs/v070_block2_bilateral_screen.json", "v070_study", None, "Q51 Block II 11-arm bilateral exploration & selection (39001/40001, n=20)"),
    ("q51_block3", "runs/026", "configs/v070_block3_challenger_confirm.json", "v070_study", None, "Q51 Block III independent P50 vs UL_S replication (41001/42001, n=20)"),
    ("q52_block4_return", "runs/027", "configs/v070_block4_return_switch.json", "v070_block4_return", None, "Q52 Block IV paired return probe & budget-matched bilateral return (43001/44001, n=20)"),
    ("q52_block4_3cycle", "runs/028", "configs/v070_block4_return_switch.json", "v070_block4_3cycle", "q52_block4_return", "Q52 Block IV 3-cycle repeated switching (branches from exact Block IV 43001/44001 5k states)"),
    ("q53_block5_k4", "runs/029", "configs/v070_block5_k4.json", "v070_study", None, "Q53 Block V K=4 p=0 capacity boundary (45001/46001, n=20)"),
    ("q53_block6_noise02", "runs/030", "configs/v070_block6_noise02.json", "v070_study", None, "Q53 Block VI K=8 p=0.2 noisy boundary + chaos invariant (47001/48001, n=20)"),
    ("y3_oldRehearsal", "runs/031", None, "y3_rehearsal", None, "Exploratory Y3 5%/10% frozen old-partner rehearsal (51001/52001, n=20)"),
    ("y4_switchSens", "runs/032", None, "y4_sensitivity", None, "Exploratory Y4 switch-length, anneal-clock & baseline sensitivity (53001/54001, n=20)"),
    ("y6_gentleAnchor", "runs/033", None, "y6_anchor_screen", None, "Exploratory Y6 gentle constant & early-decayed local self-anchor frontier (55001/56001, n=20)"),
    ("y7_zeroStorage", "runs/034", None, "y7_zero_storage", None, "Exploratory Y7 zero-extra-storage mechanistic ablations on P50 (57001/58001, n=20)"),
    ("y7b_lrHorizon", "runs/035", None, "y7b_lr_horizon", None, "Exploratory Y7b fair lr=12 & 15,000-ep long-horizon confirmation (59001/60001, n=20)"),
    ("y8_phaseDiagram", "runs/036", None, "y8_phase_diagram", None, "Exploratory Y8 K=2 bottleneck (ceil 25%) & K=8 p=0.1 intermediate noise (61001/62001, n=20)"),
    ("y9_continualChain", "runs/037", None, "y9_continual_chain", None, "Exploratory Y9 3-team sequential continual transfer chain A->B->C (63001/64001/65001, n=20 triples)"),
    ("y10_noisy3Cycle", "runs/038", None, "y10_noisy_3cycle", None, "Exploratory Y10 3-cycle repeated switching under p=0.1 channel noise (67001/68001, n=20)"),
    ("y11_gradBifurcation", "runs/039", None, "y11_grad_bifurcation", None, "Exploratory Y11 gradient-norm bifurcation & causal Hop-2 norm-match test (69001/70001/71001, n=20 triples)"),
    ("y12_normClampScreen", "runs/040", None, "y12_norm_clamp", None, "Exploratory Y12 local sphere norm-clamp & scalar-sync bifurcation control (72001/73001, n=20)"),
    ("y12b_localNormConfirm", "runs/041", "configs/v070_y12b_local_norm_confirm.json", "y12b_confirm", None, "Post-Y12 large-sample (n=40 unseen pairs / 80 dirs) confirmation of P50_LOCAL_NORM_1000 (74001/75001)"),
    ("y13_normControlScreen", "runs/042", None, "y13_norm_control", None, "Exploratory Y13 collision-free local norm-control screening (76001/77001, n=20)"),
    ("y13b_norm1000Lr10Confirm", "runs/043", "configs/v070_y13b_norm1000_lr10_confirm.json", "y13b_confirm", None, "Post-Y13 large-sample fair-matched confirmation (n=40 / 80 dirs) of P50_NORM_1000_LR10 (78001/79001)"),
    ("y13c_stressTest", "runs/044", None, "y13c_stress_test", None, "Post-Y13 multi-regime stress test (3-cycle, p=0.2, K=4) of P50_NORM_1000_LR10 (80001/81001, n=20)"),
    ("y14_sphereRobustness", "runs/045", None, "y14_sphere_robustness", None, "Exploratory Y14 clamp-window plateau (400..1600), 15k horizon, bilateral return & 3-team continual chain (82001/83001/84001, n=20)"),
]


def build_registry() -> Dict[str, Any]:
    slots: Dict[str, Any] = {}
    for slot_name, run_rel, cfg_rel, mode, allowed_reuse, role in SLOT_SPECS:
        rdir = ROOT / run_rel
        res_p = rdir / "results.json"
        if not res_p.exists():
            continue
        raw = json.loads(res_p.read_text(encoding="utf-8"))
        man_p = rdir / "run_manifest.json"
        man = json.loads(man_p.read_text(encoding="utf-8")) if man_p.exists() else None
        spec = man.get("effectiveSpec") if isinstance(man, dict) else None
        cfg_doc = json.loads((ROOT / cfg_rel).read_text(encoding="utf-8")) if (cfg_rel and (ROOT / cfg_rel).exists()) else None
        eff = spec or cfg_doc or {}

        recs = raw.get("records")
        rec_hashes: Dict[str, str] = {}
        seeds_summary: Optional[Dict[str, Any]] = None
        if isinstance(recs, dict):
            for rk, rv_obj in sorted(recs.items()):
                rec_hashes[rk] = rv.canonical_results_content_sha256(rv_obj)
            pair_recs = [v for v in recs.values() if isinstance(v, dict) and "seedA" in v and "seedB" in v]
            if pair_recs:
                sa = sorted({int(v["seedA"]) for v in pair_recs})
                sb = sorted({int(v["seedB"]) for v in pair_recs})
                seeds_summary = {
                    "count": len(pair_recs),
                    "minSeedA": sa[0],
                    "maxSeedA": sa[-1],
                    "minSeedB": sb[0],
                    "maxSeedB": sb[-1],
                }
        elif isinstance(recs, list):
            for i, rv_obj in enumerate(recs):
                rec_hashes[str(i)] = rv.canonical_results_content_sha256(rv_obj)

        slots[slot_name] = {
            "canonicalRun": run_rel,
            "role": role,
            "mode": (man.get("mode") if isinstance(man, dict) else None) or raw.get("mode") or mode,
            "algoVersion": (man.get("algoVersion") if isinstance(man, dict) else None) or raw.get("algoVersion") or "py-ref-v1",
            "configFile": cfg_rel,
            "planHash": (man.get("planHash") if isinstance(man, dict) else None) or raw.get("planHash"),
            "K": eff.get("K") or eff.get("KList"),
            "noiseP": (eff.get("trainer") or {}).get("noiseP", eff.get("noiseP")),
            "arms": eff.get("arms"),
            "checkpoints": eff.get("checkpoints") or eff.get("returnCheckpoints"),
            "rngTagPrefix": eff.get("rngTagPrefix") or eff.get("returnRngTagPrefix"),
            "allowedReuseOf": allowed_reuse,
            "seeds": seeds_summary,
            "canonicalContentSha256": rv.canonical_results_content_sha256(raw),
            "recordCanonicalSha256": rec_hashes,
        }

    return {
        "schemaVersion": "signallab.registry.v2",
        "description": (
            "Frozen canonical study registry (Q46) binding archived runs 002..023 to their exact role, config, "
            "planHash, allowed reuse graph, study-level canonicalContentSha256, and per-record canonical SHA-256 "
            "(stripping only volatile timing keys so LF/CRLF and clean empty-dir retrains pass while any tamper fails)."
        ),
        "volatileKeysStripped": sorted(rv.VOLATILE_RESULT_KEYS),
        "allowedReuseRelations": [
            {"child": "ext_g2Anneal", "parent": "forgettingMechanisms", "reason": "Shared seeds & bit-identical Arm G baseline comparing G2 display-clock anneal"},
            {"child": "q44_returnRetrain", "parent": "q43_confirmation", "reason": "Branches from exact ep=5000 checkpoints of runs/017 for real return retraining"},
            {"child": "x5_bilateralProbe", "parent": "q43_confirmation", "reason": "Same-seed exploratory probe of P50/P70 & causal reshrink on runs/017 seeds"},
            {"child": "q52_block4_3cycle", "parent": "q52_block4_return", "reason": "Same Block IV (43001/44001) 5k states branched into 3-cycle repeated old<->new switching"},
        ],
        "slots": slots,
    }


def main() -> int:
    reg = build_registry()
    out_p = ROOT / "configs" / "archived_runs_registry.json"
    out_p.write_text(json.dumps(reg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"[REGISTRY] Wrote {len(reg['slots'])} frozen study slots to {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
