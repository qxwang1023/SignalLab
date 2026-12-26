"""
SignalLab v0.7.0 Report Integration Bridge (Q50-Q53 and Y1-Y14).

Pure stdlib module imported by `report.py` to:
1) Validate raw v0.7.0 run files (024..045) against their manifest & saved-logits/summary consistency.
2) Build the compact `v070BilateralStudies` payload for `reports/summary.json` and offline `data/experiment_data.js`
   (including per-pair, per-direction, per-checkpoint N/S/R/M/W arrays for interactive exploration without bloating size).
3) Return the 5 v0.7.0 SVG chart files for transactional commit in `report.py`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import v070_charts as v7c
from study_archive import verified_reports


def _extract_compact_pairs(doc: dict, cps_keep: List[int]) -> List[Dict[str, Any]]:
    """Extract the very same bytes we checked, without re-opening the raw input."""
    rows = sorted(doc["records"].values(), key=lambda r: int(r["pairIndex"]))
    out = []
    for r in rows:
        dirs_c = {}
        for d in ("AB", "BA"):
            arms_c = {}
            for arm in r["arms"]:
                by_ep = {int(p["episodes"]): p for p in r["directions"][d]["arms"][arm]["checkpoints"]}
                ep_map = {}
                for ep in cps_keep:
                    if ep in by_ep:
                        p = by_ep[ep]
                        rt = p["returnToOriginal"]
                        ep_map[str(ep)] = [
                            round(float(p["analytical"]), 4),
                            round(float(rt["senderBack"]), 4),
                            round(float(rt["receiverBack"]), 4),
                            round(float(rt["meanRetention"]), 4),
                            round(float(rt["worstSide"]), 4),
                        ]
                arms_c[arm] = ep_map
            dirs_c[d] = arms_c
        out.append({
            "pairIndex": int(r["pairIndex"]),
            "seedA": int(r["seedA"]),
            "seedB": int(r["seedB"]),
            "initCross": [round(float(r["pretrainCross"]["AB"]), 4), round(float(r["pretrainCross"]["BA"]), 4)],
            "dirs": dirs_c,
        })
    return out


def build_v070_bundle(root: Path, reports_dir: Path) -> Tuple[Optional[Dict[str, Any]], List[Tuple[str, str]]]:
    summaries, records = verified_reports(root, reports_dir)
    q50 = summaries["q50_block1_p50_confirm.json"]
    q51_b2 = summaries["q51_block2_screening.json"]
    q51_b3 = summaries["q51_block3_confirm.json"]
    q52 = summaries["q52_return_and_switching.json"]
    q53 = summaries["q53_boundaries.json"]
    q49 = summaries["q49_v060_independent_audit.json"]
    y1 = summaries["y1_recoding_and_frontier.json"]
    y2 = summaries["y2_p50_failure_analysis.json"]
    y3 = summaries["y3_old_rehearsal.json"]
    y4 = summaries["y4_switch_sensitivity.json"]
    y5 = summaries["y5_external_audit.json"]
    y6 = summaries["y6_gentle_anchor_screen.json"]
    y7 = summaries["y7_zero_storage_screen.json"]
    y7b = summaries["y7b_lr_horizon_confirm.json"]
    # Keep the original artifact intact, but do not repeat its incorrect "unseen"
    # claim in the interactive report. The early pilot used indices 0 and 1.
    y8 = dict(summaries["y8_phase_diagram.json"],
              seedRange="61001/62001 (20 pairs including two pilot seed pairs)",
              pilotOverlapIndices=[0, 1])
    y9 = summaries["y9_continual_chain.json"]
    y10 = summaries["y10_noisy_3cycle.json"]
    y11 = summaries["y11_gradient_bifurcation.json"]
    y12 = summaries["y12_norm_clamp.json"]
    y12b = summaries["y12b_local_norm_confirm.json"]
    y13 = summaries["y13_norm_control_screen.json"]
    y13b = summaries["y13b_norm1000_lr10_confirm.json"]
    y13c = summaries["y13c_stress_test.json"]
    y14 = summaries["y14_sphere_robustness.json"]

    matched = y13b["pairedContrasts"]["P50_NORM_1000_LR10_minus_P50_LR10"]
    if (y13b["gates"]["vs_P50_LR10_W_superiority_gt_2pp"] != (matched["W"]["ci95Low"] > 0.02)
            or y13b["gates"]["vs_P50_LR10_N_nonInferior_gt_neg1pp"] != (matched["N"]["ci95Low"] > -0.01)):
        raise ValueError("Inconsistent Y13b matched-rate decision")
    charts: List[Tuple[str, str]] = []
    if q50:
        charts.append(("q50_block1_p50_confirm.svg", v7c.build_q50_block1_svg(q50)))
    if q51_b2 and q51_b3:
        charts.append(("q51_bilateral_screening_confirm.svg", v7c.build_q51_screen_confirm_svg(q51_b2, q51_b3)))
    if q52:
        charts.append(("q52_return_and_3cycle.svg", v7c.build_q52_return_3cycle_svg(q52)))
    if q53 and y1:
        charts.append(("q53_boundaries_and_frontier.svg", v7c.build_q53_boundaries_frontier_svg(q53, y1)))
    if y11 and y13b:
        charts.append(("v070_y11_y13_discovery.svg", v7c.build_y11_y13_discovery_svg(y11, y13b, y13c)))

    # Compact interactive pair drill-downs (Block I full checkpoints; Blocks II/III/V/VI at 5000 & 15000)
    drilldown = {
        "block1_024": _extract_compact_pairs(records["024"], [0, 50, 200, 500, 1000, 2000, 3000, 5000, 15000]),
        "block2_025": _extract_compact_pairs(records["025"], [5000, 15000]),
        "block3_026": _extract_compact_pairs(records["026"], [5000, 15000]),
        "block5_029": _extract_compact_pairs(records["029"], [5000, 15000]),
        "block6_030": _extract_compact_pairs(records["030"], [5000, 15000]),
    }

    # Compact Y2 (strip huge 200-step batch trajectories from browser JS to keep experiment_data.js fast & small)
    y2_compact = None
    if y2:
        y2_compact = {k: v for k, v in y2.items() if k != "block1_batchByBatchTrajectoriesP50"}
        y2_compact["trajectoryPairCount"] = len(y2.get("block1_batchByBatchTrajectoriesP50", {}))

    payload: Dict[str, Any] = {
        "schemaVersion": "signallab-v070-studies-v1",
        "q49_v060Audit": (
            {
                "ulsVsShs016": q49["runs016_UL_S_minus_SH_S_at5000"],
                "edits016": q49["runs016_codebookEditsAndEntropy_0to5k"],
                "structural017": q49["structuralCrossCheck_016_017"]["017"],
                "pair6Autopsy": q49["runs017_pair6Autopsy"],
            }
            if q49 else None
        ),
        "q50_block1": q50,
        "q51_block2": q51_b2,
        "q51_block3": q51_b3,
        "q52_block4": q52,
        "q53_boundaries": q53,
        "exploratory": {
            "y1_recodingFrontier": y1,
            "y2_failurePredictors": y2_compact,
            "y3_oldRehearsal": y3,
            "y4_switchSensitivity": y4,
            "y5_externalAudit": y5,
            "y6_gentleAnchor": y6,
            "y7_zeroStorage": y7,
            "y7b_lrHorizon": y7b,
            "y8_phaseDiagram": y8,
            "y9_continualChain": y9,
            "y10_noisy3Cycle": y10,
            "y11_gradientBifurcation": y11,
            "y12_normClamp": y12,
            "y12b_localNormConfirm": y12b,
            "y13_normControlScreen": y13,
            "y13b_norm1000Lr10Confirm": y13b,
            "y13c_stressTest": y13c,
            "y14_sphereRobustness": y14,
        },
        "pairDrilldown": drilldown,
    }
    return payload, charts
