"""
Independent Q42 13-Arm Screening Analysis & Frozen-Rule Candidate Selection (runs/016).

Strictly computes all statistics from raw AB/BA direction trajectories (averaging AB and BA
within each of the n=20 independent seed pairs first; df=19, exact two-sided 95% Student-t).
Applies the EXACT pre-registered selection rule from configs/protocol_v060.md:
  1. Among the 9 new arms (P10, P20, P35, P50, P70, SH_S, SH_R, UL_S, UL_R) at ep=5,000,
     keep arms with mean(new_arm - new_E) >= -0.03 (-3.0 pp).
  2. Pick the eligible arm with highest mean origPartnerMean = mean(0.5*(senderBack + receiverBack)).
  3. Tie-break: higher mean worstSide = mean(min(senderBack, receiverBack)), then protocol order.
  4. If eligible set is empty, pick arm closest to >= E - 3.0 pp and flag SCREEN_THRESHOLD_UNMET.
"""

from __future__ import annotations

import csv
import io
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import run_validation as rv

T95_19 = 2.093024054408263
PROTOCOL_NEW_ORDER = ("P10", "P20", "P35", "P50", "P70", "SH_S", "SH_R", "UL_S", "UL_R")


def summarize(vals: Sequence[float]) -> Dict[str, Any]:
    arr = [float(x) for x in vals]
    n = len(arr)
    mean = sum(arr) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in arr) / (n - 1)) if n > 1 else 0.0
    half = T95_19 * sd / math.sqrt(n) if n == 20 else (1.96 * sd / math.sqrt(n))
    s_arr = sorted(arr)
    med = 0.5 * (s_arr[n // 2 - 1] + s_arr[n // 2]) if n % 2 == 0 else s_arr[n // 2]
    return {
        "n": n,
        "mean": round(mean, 8),
        "sd": round(sd, 8),
        "halfCi95": round(half, 8),
        "ci95Low": round(mean - half, 8),
        "ci95High": round(mean + half, 8),
        "median": round(med, 8),
        "min": round(s_arr[0], 8),
        "max": round(s_arr[-1], 8),
        "posCount": sum(1 for x in arr if x > 1e-12),
        "negCount": sum(1 for x in arr if x < -1e-12),
        "eqCount": sum(1 for x in arr if abs(x) <= 1e-12),
    }


def main() -> int:
    run_dir = ROOT / "runs/016"
    man, raw, _ = rv.validate_manifested_run(run_dir, expected_experiment="retention_study", require_complete=True)
    recs = sorted(raw["records"].values(), key=lambda r: r["pairIndex"])
    arms = list(recs[0]["arms"])
    cps = list(recs[0]["checkpoints"])
    i5k = cps.index(5000)
    i15k = cps.index(15000)

    def pair_vals(arm: str, ci: int, metric: str) -> List[float]:
        out = []
        for r in recs:
            ab = r["directions"]["AB"]["arms"][arm]["checkpoints"][ci]
            ba = r["directions"]["BA"]["arms"][arm]["checkpoints"][ci]
            if metric in ("analytical", "greedy"):
                out.append(0.5 * (float(ab[metric]) + float(ba[metric])))
            else:
                out.append(0.5 * (float(ab["returnToOriginal"][metric]) + float(ba["returnToOriginal"][metric])))
        return out

    def pair_diff_vs_e(arm: str, ci: int, metric: str) -> List[float]:
        out = []
        for r in recs:
            ab_a = r["directions"]["AB"]["arms"][arm]["checkpoints"][ci]
            ba_a = r["directions"]["BA"]["arms"][arm]["checkpoints"][ci]
            ab_e = r["directions"]["AB"]["arms"]["E"]["checkpoints"][ci]
            ba_e = r["directions"]["BA"]["arms"]["E"]["checkpoints"][ci]
            if metric in ("analytical", "greedy"):
                d_ab = float(ab_a[metric]) - float(ab_e[metric])
                d_ba = float(ba_a[metric]) - float(ba_e[metric])
            else:
                d_ab = float(ab_a["returnToOriginal"][metric]) - float(ab_e["returnToOriginal"][metric])
                d_ba = float(ba_a["returnToOriginal"][metric]) - float(ba_e["returnToOriginal"][metric])
            out.append(0.5 * (d_ab + d_ba))
        return out

    arm_summaries: Dict[str, Any] = {}
    csv_summary_rows = []
    for arm in arms:
        is_sw = arm != "C"
        pt5 = recs[0]["directions"]["AB"]["arms"][arm]["checkpoints"][i5k]
        entry: Dict[str, Any] = {
            "arm": arm,
            "isSwapped": is_sw,
            "isNewCandidate": arm in PROTOCOL_NEW_ORDER,
            "alphaS": recs[0]["directions"]["AB"]["arms"][arm]["alphaS"],
            "alphaR": recs[0]["directions"]["AB"]["arms"][arm]["alphaR"],
            "updateSender": recs[0]["directions"]["AB"]["arms"][arm]["updateSender"],
            "updateReceiver": recs[0]["directions"]["AB"]["arms"][arm]["updateReceiver"],
            "senderParamUpdatesAt5k": pt5["senderParamUpdatesCum"],
            "receiverParamUpdatesAt5k": pt5["receiverParamUpdatesCum"],
            "byCheckpoint": {
                "newSoft": [summarize(pair_vals(arm, ci, "analytical")) for ci in range(len(cps))],
                "newGreedy": [summarize(pair_vals(arm, ci, "greedy")) for ci in range(len(cps))],
            },
            "at5000": {
                "newSoft": summarize(pair_vals(arm, i5k, "analytical")),
                "newGreedy": summarize(pair_vals(arm, i5k, "greedy")),
                "newSoftMinusE": summarize(pair_diff_vs_e(arm, i5k, "analytical")),
            },
            "at15000": {
                "newSoft": summarize(pair_vals(arm, i15k, "analytical")),
                "newGreedy": summarize(pair_vals(arm, i15k, "greedy")),
                "newSoftMinusE": summarize(pair_diff_vs_e(arm, i15k, "analytical")),
            },
        }
        if is_sw:
            for m_key in ("meanRetention", "senderBack", "receiverBack", "worstSide", "meanRetentionGreedy", "senderBackGreedy", "receiverBackGreedy"):
                entry["byCheckpoint"][m_key] = [summarize(pair_vals(arm, ci, m_key)) for ci in range(len(cps))]
                entry["at5000"][m_key] = summarize(pair_vals(arm, i5k, m_key))
                entry["at15000"][m_key] = summarize(pair_vals(arm, i15k, m_key))
            entry["at5000"]["origMeanMinusE"] = summarize(pair_diff_vs_e(arm, i5k, "meanRetention"))
            entry["at5000"]["worstSideMinusE"] = summarize(pair_diff_vs_e(arm, i5k, "worstSide"))
            entry["at15000"]["origMeanMinusE"] = summarize(pair_diff_vs_e(arm, i15k, "meanRetention"))
            entry["at15000"]["worstSideMinusE"] = summarize(pair_diff_vs_e(arm, i15k, "worstSide"))
        arm_summaries[arm] = entry

        a5 = entry["at5000"]
        a15 = entry["at15000"]
        csv_summary_rows.append({
            "arm": arm,
            "alphaS": round(entry["alphaS"], 6),
            "alphaR": round(entry["alphaR"], 6),
            "updateSender": entry["updateSender"],
            "updateReceiver": entry["updateReceiver"],
            "new5k_mean": round(a5["newSoft"]["mean"], 6),
            "new5k_halfCi": round(a5["newSoft"]["halfCi95"], 6),
            "new5k_greedy": round(a5["newGreedy"]["mean"], 6),
            "new5k_minus_E": round(a5["newSoftMinusE"]["mean"], 6),
            "orig5k_mean": round(a5["meanRetention"]["mean"], 6) if is_sw else "",
            "orig5k_halfCi": round(a5["meanRetention"]["halfCi95"], 6) if is_sw else "",
            "orig5k_senderBack": round(a5["senderBack"]["mean"], 6) if is_sw else "",
            "orig5k_receiverBack": round(a5["receiverBack"]["mean"], 6) if is_sw else "",
            "orig5k_worstSide": round(a5["worstSide"]["mean"], 6) if is_sw else "",
            "orig5k_greedy": round(a5["meanRetentionGreedy"]["mean"], 6) if is_sw else "",
            "orig5k_minus_E": round(a5["origMeanMinusE"]["mean"], 6) if is_sw else "",
            "new15k_mean": round(a15["newSoft"]["mean"], 6),
            "orig15k_mean": round(a15["meanRetention"]["mean"], 6) if is_sw else "",
            "orig15k_worstSide": round(a15["worstSide"]["mean"], 6) if is_sw else "",
        })

    # Apply EXACT pre-registered frozen selection rule on the 9 new arms at ep=5,000!
    threshold_new_minus_e = -0.03
    eligible = []
    decision_log = []
    for idx_ord, arm in enumerate(PROTOCOL_NEW_ORDER):
        a5 = arm_summaries[arm]["at5000"]
        new_diff = a5["newSoftMinusE"]["mean"]
        orig_mean = a5["meanRetention"]["mean"]
        worst_side = a5["worstSide"]["mean"]
        is_elig = new_diff >= threshold_new_minus_e - 1e-12
        rec_item = {
            "arm": arm,
            "protocolOrder": idx_ord,
            "new5kMinusE": round(new_diff, 8),
            "orig5kMean": round(orig_mean, 8),
            "orig5kSenderBack": round(a5["senderBack"]["mean"], 8),
            "orig5kReceiverBack": round(a5["receiverBack"]["mean"], 8),
            "orig5kWorstSide": round(worst_side, 8),
            "meetsNewPartnerThreshold": is_elig,
            "status": "ELIGIBLE" if is_elig else "REJECTED_NEW_PARTNER_BELOW_E_MINUS_3PP",
        }
        decision_log.append(rec_item)
        if is_elig:
            eligible.append(rec_item)

    if eligible:
        # Sort by: highest orig5kMean, tie-break highest orig5kWorstSide, tie-break lowest protocolOrder
        eligible_sorted = sorted(
            eligible,
            key=lambda x: (-round(x["orig5kMean"], 9), -round(x["orig5kWorstSide"], 9), x["protocolOrder"]),
        )
        winner = eligible_sorted[0]
        selection_status = "SELECTED_ELIGIBLE"
    else:
        closest = sorted(decision_log, key=lambda x: (-x["new5kMinusE"], x["protocolOrder"]))
        winner = closest[0]
        selection_status = "SCREEN_THRESHOLD_UNMET"

    for item in decision_log:
        if item["arm"] == winner["arm"]:
            item["selected"] = True
            item["status"] = f"SELECTED ({selection_status})"
        else:
            item["selected"] = False
            if item["meetsNewPartnerThreshold"]:
                item["status"] = "ELIGIBLE_NOT_HIGHEST_ORIG_RETENTION"

    # Per-pair traceable CSV across all 13 arms at 5,000 ep
    pair_csv_rows = []
    for r in recs:
        row: Dict[str, Any] = {"pairIndex": r["pairIndex"], "seedA": r["seedA"], "seedB": r["seedB"]}
        for arm in arms:
            n5 = 0.5 * (
                r["directions"]["AB"]["arms"][arm]["checkpoints"][i5k]["analytical"]
                + r["directions"]["BA"]["arms"][arm]["checkpoints"][i5k]["analytical"]
            )
            row[f"{arm}_new5k"] = round(n5, 6)
            if arm != "C":
                o5 = 0.5 * (
                    r["directions"]["AB"]["arms"][arm]["checkpoints"][i5k]["returnToOriginal"]["meanRetention"]
                    + r["directions"]["BA"]["arms"][arm]["checkpoints"][i5k]["returnToOriginal"]["meanRetention"]
                )
                row[f"{arm}_orig5k"] = round(o5, 6)
        pair_csv_rows.append(row)

    def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
        path.write_text(buf.getvalue(), encoding="utf-8")

    write_csv(ROOT / "reports/q42_screening_13arm.csv", csv_summary_rows)
    write_csv(ROOT / "reports/q42_screening_pairs.csv", pair_csv_rows)

    out_doc = {
        "schemaVersion": "signallab.q42.v1",
        "sourceRun": "runs/016",
        "sourceResultsContentSha256": rv.canonical_results_content_sha256(raw),
        "protocolVersion": man["effectiveSpec"]["protocolVersion"],
        "nPairs": len(recs),
        "checkpoints": cps,
        "arms": arms,
        "selectionRule": {
            "endpointEpisode": 5000,
            "newPartnerMinDiffVsE": threshold_new_minus_e,
            "primaryObjective": "maximize mean(origPartnerMean = 0.5*(senderBack + receiverBack))",
            "tieBreaker1": "maximize mean(worstSide = min(senderBack, receiverBack))",
            "tieBreaker2": "protocol order P10..P70, SH_S, SH_R, UL_S, UL_R",
        },
        "selectionStatus": selection_status,
        "selectedCandidate": winner["arm"],
        "selectedSummary5k": arm_summaries[winner["arm"]]["at5000"],
        "decisionLog": decision_log,
        "byArm": arm_summaries,
    }
    (ROOT / "reports/q42_screening_selection.json").write_text(json.dumps(out_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("\n================ Q42 13-Arm Screening Results (runs/016, n=20 pairs, @5,000 ep) ================")
    print(f"{'Arm':6s} | {'New5k':8s} | {'New-E':8s} | {'Orig5k':8s} | {'S->R0':7s} | {'S0->R':7s} | {'Worst':7s} | {'Orig-E':8s} | {'New15k':7s}")
    print("-" * 92)
    for arm in arms:
        a5 = arm_summaries[arm]["at5000"]
        a15 = arm_summaries[arm]["at15000"]
        is_sw = arm != "C"
        orig_s = f"{a5['meanRetention']['mean']*100:6.2f}%" if is_sw else "   N/A "
        sb_s = f"{a5['senderBack']['mean']*100:6.2f}%" if is_sw else "  N/A "
        rb_s = f"{a5['receiverBack']['mean']*100:6.2f}%" if is_sw else "  N/A "
        ws_s = f"{a5['worstSide']['mean']*100:6.2f}%" if is_sw else "  N/A "
        oe_s = f"{a5['origMeanMinusE']['mean']*100:+7.2f}" if is_sw else "    N/A "
        mark = "  <== SELECTED" if arm == winner["arm"] else ""
        print(
            f"{arm:6s} | {a5['newSoft']['mean']*100:7.2f}% | {a5['newSoftMinusE']['mean']*100:+7.2f} | "
            f"{orig_s:8s} | {sb_s:7s} | {rb_s:7s} | {ws_s:7s} | {oe_s:8s} | {a15['newSoft']['mean']*100:6.2f}%{mark}"
        )
    print(f"\n[Q42 SELECTION] status={selection_status} | LOCKED CANDIDATE = {winner['arm']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
