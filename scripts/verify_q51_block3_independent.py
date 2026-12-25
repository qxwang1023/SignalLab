"""
SignalLab v0.7.0 Q51: Pre-Registered Standalone Independent Verifier for Block III (runs/026).

- Pure stdlib, read-only unless --out / --pairs-csv are passed.
- Handles BOTH pre-registered Block III modes cleanly:
  1) CHALLENGER_CONFIRMATION: tests locked challenger C* vs P50 (CI low N > -1pp, W > 0, risk <= P50)
     AND C* vs UL_S under exact Q50 gates, PLUS P50 vs UL_S replication.
  2) P50_REPLICATION_NO_QUALIFIER: runs pre-registered independent replication of P50 vs UL_S on Block III
     (reported strictly separately from Block I).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from verify_q50_block1_independent import analytic_acc, diff_lists, get_pt, mean_ci_lopo19, mean_ci_t19, softmax_mat


def verify_block3(run_dir: Path, cfg_path: Path) -> tuple[dict, list[dict]]:
    cfg_doc = json.loads(cfg_path.read_text(encoding="utf-8"))
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    store = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    spec = manifest["effectiveSpec"]
    assert store["planHash"] == manifest["planHash"]
    assert spec["baseSeedA"] == cfg_doc["baseSeedA"] and spec["baseSeedB"] == cfg_doc["baseSeedB"]
    assert spec["arms"] == cfg_doc["arms"]

    rows = sorted(store["records"].values(), key=lambda r: r["pairIndex"])
    assert [r["pairIndex"] for r in rows] == list(range(20))
    noise_p = float(spec["noiseP"])
    arms = list(spec["arms"])

    max_err = 0.0
    for r in rows:
        for d in ("AB", "BA"):
            do = r["directions"][d]
            rp = softmax_mat(do["frozenOrigSenderPartnerReceiverLogits"])
            sp = softmax_mat(do["frozenOrigReceiverPartnerSenderLogits"])
            for ep in spec["checkpoints"]:
                assert len({get_pt(r, d, a, ep)["rngState"] for a in arms}) == 1
            for a in arms:
                ao = do["arms"][a]
                if a == "UL_S":
                    assert ao["finalReceiverFingerprint"] == do["swappedInitReceiverFingerprint"]
                for ep_str, lg in ao.get("savedLogits", {}).items():
                    pt = get_pt(r, d, a, int(ep_str))
                    Sm, Rm = softmax_mat(lg["sender"]), softmax_mat(lg["receiver"])
                    err = max(
                        abs(analytic_acc(Sm, Rm, noise_p) - pt["analytical"]),
                        abs(analytic_acc(Sm, rp, noise_p) - pt["returnToOriginal"]["senderBack"]),
                        abs(analytic_acc(sp, Rm, noise_p) - pt["returnToOriginal"]["receiverBack"]),
                    )
                    max_err = max(max_err, err)
                    assert err <= 1e-12

    def series(arm: str, ep: int) -> dict:
        out = {k: [] for k in ("N", "M", "S", "R", "W")}
        any_le, pair_le, dirs_le = 0, 0, 0
        min_w = 1.0
        for r in rows:
            ab, ba = get_pt(r, "AB", arm, ep), get_pt(r, "BA", arm, ep)
            wab = min(ab["returnToOriginal"]["senderBack"], ab["returnToOriginal"]["receiverBack"])
            wba = min(ba["returnToOriginal"]["senderBack"], ba["returnToOriginal"]["receiverBack"])
            min_w = min(min_w, wab, wba)
            any_le += int(min(wab, wba) <= 0.125)
            pair_le += int(0.5 * (wab + wba) <= 0.125)
            dirs_le += int(wab <= 0.125) + int(wba <= 0.125)
            out["N"].append(0.5 * (ab["analytical"] + ba["analytical"]))
            out["M"].append(0.5 * (ab["returnToOriginal"]["meanRetention"] + ba["returnToOriginal"]["meanRetention"]))
            out["S"].append(0.5 * (ab["returnToOriginal"]["senderBack"] + ba["returnToOriginal"]["senderBack"]))
            out["R"].append(0.5 * (ab["returnToOriginal"]["receiverBack"] + ba["returnToOriginal"]["receiverBack"]))
            out["W"].append(0.5 * (wab + wba))
        out["anyDirWLeChance"] = any_le
        out["pairMeanWLeChance"] = pair_le
        out["totalDirsWLeChance"] = dirs_le
        out["globalWorstDirW"] = min_w
        return out

    raw5 = {a: series(a, 5000) for a in arms}
    raw15 = {a: series(a, 15000) for a in arms}
    by_arm_5k = {
        a: {
            **{k: mean_ci_t19(raw5[a][k]) for k in ("N", "M", "S", "R", "W")},
            "pairMeanWLeChanceOf20": raw5[a]["pairMeanWLeChance"],
            "anyDirWLeChanceOf20": raw5[a]["anyDirWLeChance"],
            "totalDirsWLeChanceOf40": raw5[a]["totalDirsWLeChance"],
            "globalWorstDirW": raw5[a]["globalWorstDirW"],
        }
        for a in arms
    }
    by_arm_15k = {a: {k: mean_ci_t19(raw15[a][k]) for k in ("N", "M", "W")} for a in arms}

    # Always compute P50 - UL_S independent replication on Block III
    p50_dn = diff_lists(raw5["P50"]["N"], raw5["UL_S"]["N"])
    p50_dw = diff_lists(raw5["P50"]["W"], raw5["UL_S"]["W"])
    p50_g1 = mean_ci_t19(p50_dn)
    p50_g2 = mean_ci_t19(p50_dw)
    p50_repl = {
        "gate1_N_P50_minus_UL_S": p50_g1,
        "gate1Passed": bool(p50_g1["ci95Low"] > -0.03),
        "gate2_W_P50_minus_UL_S": p50_g2,
        "gate2Passed": bool(p50_g2["ci95Low"] > 0.05),
        "bothGatesPassed": bool(p50_g1["ci95Low"] > -0.03 and p50_g2["ci95Low"] > 0.05),
        "riskPassed": bool(
            raw5["P50"]["pairMeanWLeChance"] <= 3 and raw5["P50"]["anyDirWLeChance"] < raw5["UL_S"]["anyDirWLeChance"]
        ),
        "P50_pairMeanWLeChanceOf20": raw5["P50"]["pairMeanWLeChance"],
        "P50_anyDirWLeChanceOf20": raw5["P50"]["anyDirWLeChance"],
        "UL_S_anyDirWLeChanceOf20": raw5["UL_S"]["anyDirWLeChance"],
    }

    challenger = cfg_doc.get("lockedChallenger")
    challenger_eval = None
    if challenger:
        cn = diff_lists(raw5[challenger]["N"], raw5["P50"]["N"])
        cw = diff_lists(raw5[challenger]["W"], raw5["P50"]["W"])
        cg1 = mean_ci_t19(cn)
        cg2 = mean_ci_t19(cw)
        c_g1_pass = bool(cg1["ci95Low"] > -0.01)
        c_g2_pass = bool(cg2["ci95Low"] > 0.0)
        c_risk_ok = bool(
            raw5[challenger]["anyDirWLeChance"] <= raw5["P50"]["anyDirWLeChance"]
            and raw5[challenger]["pairMeanWLeChance"] <= raw5["P50"]["pairMeanWLeChance"]
        )
        c_lopo = sum(
            int(
                mean_ci_lopo19([cn[j] for j in range(20) if j != drop])["ci95Low"] > -0.01
                and mean_ci_lopo19([cw[j] for j in range(20) if j != drop])["ci95Low"] > 0.0
            )
            for drop in range(20)
        )
        c_vs_uls_n = mean_ci_t19(diff_lists(raw5[challenger]["N"], raw5["UL_S"]["N"]))
        c_vs_uls_w = mean_ci_t19(diff_lists(raw5[challenger]["W"], raw5["UL_S"]["W"]))
        challenger_eval = {
            "challenger": challenger,
            "vsP50": {
                "N_diff": cg1,
                "W_diff": cg2,
                "M_diff": mean_ci_t19(diff_lists(raw5[challenger]["M"], raw5["P50"]["M"])),
                "gate1_N_gt_neg1pp": c_g1_pass,
                "gate2_W_gt_0pp": c_g2_pass,
                "riskNoIncrease": c_risk_ok,
                "allCriteriaPassed": bool(c_g1_pass and c_g2_pass and c_risk_ok),
                "lopoBothGatesPassOf20": c_lopo,
            },
            "vsUL_S_Q50Gates": {
                "N_diff": c_vs_uls_n,
                "W_diff": c_vs_uls_w,
                "bothQ50GatesPassed": bool(c_vs_uls_n["ci95Low"] > -0.03 and c_vs_uls_w["ci95Low"] > 0.05),
                "riskPassed": bool(
                    raw5[challenger]["pairMeanWLeChance"] <= 3
                    and raw5[challenger]["anyDirWLeChance"] < raw5["UL_S"]["anyDirWLeChance"]
                ),
            },
            "verdict": "CHALLENGER_CONFIRMED_OVER_P50" if (c_g1_pass and c_g2_pass and c_risk_ok) else "CHALLENGER_NOT_CONFIRMED_OVER_P50",
        }

    pair_rows = []
    for i, r in enumerate(rows):
        row = {"pairIndex": i, "seedA": r["seedA"], "seedB": r["seedB"]}
        for a in arms:
            row[f"{a}_N_5k"] = raw5[a]["N"][i]
            row[f"{a}_M_5k"] = raw5[a]["M"][i]
            row[f"{a}_W_5k"] = raw5[a]["W"][i]
        row["diff_P50_minus_UL_S_N"] = p50_dn[i]
        row["diff_P50_minus_UL_S_W"] = p50_dw[i]
        if challenger:
            row[f"diff_{challenger}_minus_P50_N"] = raw5[challenger]["N"][i] - raw5["P50"]["N"][i]
            row[f"diff_{challenger}_minus_P50_W"] = raw5[challenger]["W"][i] - raw5["P50"]["W"][i]
        pair_rows.append(row)

    report = {
        "schemaVersion": "q51-block3-confirm-v1",
        "sourceRun": "runs/026",
        "planHash": manifest["planHash"],
        "block3Mode": cfg_doc["block3Mode"],
        "lockedChallenger": challenger,
        "rawLogitsMaxAbsError": max_err,
        "byArmAt5000": by_arm_5k,
        "byArmAt15000": by_arm_15k,
        "p50VsUlSReplication": p50_repl,
        "challengerConfirmation": challenger_eval,
        "verdict": (
            challenger_eval["verdict"]
            if challenger_eval is not None
            else ("REPLICATION_P50_CONFIRMED" if p50_repl["bothGatesPassed"] else "REPLICATION_P50_UNCONFIRMED")
        ),
    }
    return report, pair_rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Q51 Independent Verifier for Block III (runs/026)")
    ap.add_argument("--run-dir", default=str(ROOT / "runs" / "026"))
    ap.add_argument("--config", default=str(ROOT / "configs" / "v070_block3_challenger_confirm.json"))
    ap.add_argument("--out", default="")
    ap.add_argument("--pairs-csv", default="")
    args = ap.parse_args()

    rep, pair_rows = verify_block3(Path(args.run_dir), Path(args.config))
    print(f"=== Q51 Block III Independent Verification ({rep['block3Mode']} -> {rep['verdict']}) ===")
    pr = rep["p50VsUlSReplication"]
    print(
        f"P50 - UL_S repl: N={pr['gate1_N_P50_minus_UL_S']['mean']*100:+.2f} [{pr['gate1_N_P50_minus_UL_S']['ci95Low']*100:+.2f},{pr['gate1_N_P50_minus_UL_S']['ci95High']*100:+.2f}]pp "
        f"| W={pr['gate2_W_P50_minus_UL_S']['mean']*100:+.2f} [{pr['gate2_W_P50_minus_UL_S']['ci95Low']*100:+.2f},{pr['gate2_W_P50_minus_UL_S']['ci95High']*100:+.2f}]pp "
        f"| both={pr['bothGatesPassed']} risk={pr['riskPassed']}"
    )
    if rep["challengerConfirmation"]:
        ce = rep["challengerConfirmation"]
        vp = ce["vsP50"]
        print(
            f"Challenger {ce['challenger']} - P50: N={vp['N_diff']['mean']*100:+.2f} [{vp['N_diff']['ci95Low']*100:+.2f},{vp['N_diff']['ci95High']*100:+.2f}]pp "
            f"| W={vp['W_diff']['mean']*100:+.2f} [{vp['W_diff']['ci95Low']*100:+.2f},{vp['W_diff']['ci95High']*100:+.2f}]pp "
            f"| riskOK={vp['riskNoIncrease']} -> {ce['verdict']}"
        )
    if args.out:
        op = Path(args.out)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[WRITE] {op}")
    if args.pairs_csv:
        cp = Path(args.pairs_csv)
        cp.parent.mkdir(parents=True, exist_ok=True)
        with open(cp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(pair_rows[0].keys()))
            w.writeheader()
            w.writerows(pair_rows)
        print(f"[WRITE] {cp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
