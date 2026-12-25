"""
SignalLab v0.7.0 Q51: Pre-Registered Block II Screening & Deterministic Challenger Lock.

- Frozen BEFORE any Block II data is generated.
- Reads runs/025 (n=20, 39001/40001, 11 arms), independently verifies raw logits,
  applies the exact frozen Q51 selection rule at ep=5,000, outputs full ranking + tie-break audit,
  and writes the locked `configs/v070_block3_challenger_confirm.json` BEFORE opening Block III!
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from verify_q50_block1_independent import analytic_acc, diff_lists, get_pt, mean_ci_t19, softmax_mat


def lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def analyze_block2(run_dir: Path, cfg_path: Path) -> tuple[dict, list[dict], dict]:
    cfg_doc = json.loads(cfg_path.read_text(encoding="utf-8"))
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    store = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    spec = manifest["effectiveSpec"]
    assert store["planHash"] == manifest["planHash"]
    rows = sorted(store["records"].values(), key=lambda r: r["pairIndex"])
    assert [r["pairIndex"] for r in rows] == list(range(20))

    noise_p = float(spec["noiseP"])
    arms = list(spec["arms"])
    # Verify raw logits & zero-drift
    max_err = 0.0
    for r in rows:
        for d in ("AB", "BA"):
            do = r["directions"][d]
            rp = softmax_mat(do["frozenOrigSenderPartnerReceiverLogits"])
            sp = softmax_mat(do["frozenOrigReceiverPartnerSenderLogits"])
            for a in arms:
                ao = do["arms"][a]
                if a == "UL_S":
                    assert ao["finalReceiverFingerprint"] == do["swappedInitReceiverFingerprint"]
                lg = ao["savedLogits"]["5000"]
                pt = get_pt(r, d, a, 5000)
                Sm, Rm = softmax_mat(lg["sender"]), softmax_mat(lg["receiver"])
                err = max(
                    abs(analytic_acc(Sm, Rm, noise_p) - pt["analytical"]),
                    abs(analytic_acc(Sm, rp, noise_p) - pt["returnToOriginal"]["senderBack"]),
                    abs(analytic_acc(sp, Rm, noise_p) - pt["returnToOriginal"]["receiverBack"]),
                )
                max_err = max(max_err, err)
                assert err <= 1e-12

    raw = {}
    for a in arms:
        n_l, m_l, s_l, r_l, w_l = [], [], [], [], []
        any_le, pair_le, dirs_le = 0, 0, 0
        min_dir_w = 1.0
        for r in rows:
            ab = get_pt(r, "AB", a, 5000)
            ba = get_pt(r, "BA", a, 5000)
            wab = min(ab["returnToOriginal"]["senderBack"], ab["returnToOriginal"]["receiverBack"])
            wba = min(ba["returnToOriginal"]["senderBack"], ba["returnToOriginal"]["receiverBack"])
            min_dir_w = min(min_dir_w, wab, wba)
            if min(wab, wba) <= 0.125:
                any_le += 1
            if 0.5 * (wab + wba) <= 0.125:
                pair_le += 1
            dirs_le += int(wab <= 0.125) + int(wba <= 0.125)
            n_l.append(0.5 * (ab["analytical"] + ba["analytical"]))
            m_l.append(0.5 * (ab["returnToOriginal"]["meanRetention"] + ba["returnToOriginal"]["meanRetention"]))
            s_l.append(0.5 * (ab["returnToOriginal"]["senderBack"] + ba["returnToOriginal"]["senderBack"]))
            r_l.append(0.5 * (ab["returnToOriginal"]["receiverBack"] + ba["returnToOriginal"]["receiverBack"]))
            w_l.append(0.5 * (wab + wba))
        raw[a] = {
            "N": n_l, "M": m_l, "S": s_l, "R": r_l, "W": w_l,
            "anyDirWLeChance": any_le, "pairMeanWLeChance": pair_le,
            "totalDirsWLeChance": dirs_le, "globalWorstDirW": min_dir_w,
        }

    p50_n_mean = st.mean(raw["P50"]["N"])
    p50_w_mean = st.mean(raw["P50"]["W"])
    p50_any_le = raw["P50"]["anyDirWLeChance"]

    rule = cfg_doc["selectionRuleAt5000"]
    reg_order = list(cfg_doc["candidateRegistrationOrder"])
    extra_floats = cfg_doc["extraStorageFloatsPerDirection"]
    excluded = set(cfg_doc["baselinesExcludedFromSelection"])

    summary_rows = []
    qualifiers = []
    for a in arms:
        n_st = mean_ci_t19(raw[a]["N"])
        w_st = mean_ci_t19(raw[a]["W"])
        m_st = mean_ci_t19(raw[a]["M"])
        s_st = mean_ci_t19(raw[a]["S"])
        r_st = mean_ci_t19(raw[a]["R"])
        dn_p50 = mean_ci_t19(diff_lists(raw[a]["N"], raw["P50"]["N"]))
        dw_p50 = mean_ci_t19(diff_lists(raw[a]["W"], raw["P50"]["W"]))
        is_cand = a not in excluded
        cond_n = bool(n_st["mean"] >= p50_n_mean + float(rule["minMeanNDeltaVsP50"]))
        cond_w = bool(w_st["mean"] >= p50_w_mean + float(rule["minMeanWDeltaVsP50"]))
        cond_risk = bool(raw[a]["anyDirWLeChance"] <= p50_any_le + int(rule["maxAnyDirWLeChanceDeltaVsP50"]))
        qualified = bool(is_cand and cond_n and cond_w and cond_risk)
        reg_idx = (reg_order.index(a) + 1) if a in reg_order else 999
        row_obj = {
            "arm": a,
            "isCandidate": is_cand,
            "regIdx": reg_idx,
            "extraStorageFloats": int(extra_floats[a]),
            "N_mean": n_st["mean"], "N_ci95": [n_st["ci95Low"], n_st["ci95High"]],
            "M_mean": m_st["mean"], "S_mean": s_st["mean"], "R_mean": r_st["mean"],
            "W_mean": w_st["mean"], "W_ci95": [w_st["ci95Low"], w_st["ci95High"]],
            "deltaN_vs_P50": dn_p50,
            "deltaW_vs_P50": dw_p50,
            "pairMeanWLeChanceOf20": raw[a]["pairMeanWLeChance"],
            "anyDirWLeChanceOf20": raw[a]["anyDirWLeChance"],
            "totalDirsWLeChanceOf40": raw[a]["totalDirsWLeChance"],
            "globalWorstDirW": raw[a]["globalWorstDirW"],
            "cond_N_ge_P50_minus_1pp": cond_n,
            "cond_W_ge_P50_plus_2pp": cond_w,
            "cond_anyDirRisk_le_P50": cond_risk,
            "qualified": qualified,
        }
        summary_rows.append(row_obj)
        if qualified:
            qualifiers.append(row_obj)

    # Sort qualifiers strictly by frozen tie-break order:
    # (1) meanW desc, (2) totalDirsWLeChance asc, (3) meanN desc, (4) extraStorageFloats asc, (5) regIdx asc
    qualifiers.sort(
        key=lambda x: (-x["W_mean"], x["totalDirsWLeChanceOf40"], -x["N_mean"], x["extraStorageFloats"], x["regIdx"])
    )
    ranking_all = sorted(
        summary_rows,
        key=lambda x: (-x["W_mean"], x["totalDirsWLeChanceOf40"], -x["N_mean"], x["extraStorageFloats"], x["regIdx"]),
    )

    locked_challenger = qualifiers[0]["arm"] if qualifiers else None
    block3_mode = "CHALLENGER_CONFIRMATION" if locked_challenger else "P50_REPLICATION_NO_QUALIFIER"
    block3_arms = ([locked_challenger, "P50", "UL_S", "E"] if locked_challenger else ["P50", "UL_S", "E"])

    block3_cfg = {
        "studyId": "v070_block3_challenger_confirm",
        "protocolVersion": "v0.7.0-pre-reg-1",
        "block3Mode": block3_mode,
        "lockedChallenger": locked_challenger,
        "lockedFromBlock2PlanHash": manifest["planHash"],
        "role": (
            f"Q51 independent unseen confirmation of locked challenger {locked_challenger} vs P50 & UL_S on block III"
            if locked_challenger
            else "Q51 pre-registered independent replication of P50 vs UL_S on block III (zero Block II candidates qualified)"
        ),
        "algoVersion": "py-ref-v1",
        "K": 8,
        "noiseP": 0.0,
        "numSeedPairs": 20,
        "baseSeedA": 41001,
        "baseSeedB": 42001,
        "seedStep": 10,
        "directions": ["AB", "BA"],
        "pretrainEpisodes": 15000,
        "readaptEpisodes": 15000,
        "primaryCheckpoint": 5000,
        "checkpoints": [0, 50, 200, 500, 1000, 2000, 3000, 5000, 15000],
        "saveLogitsAt": [5000, 15000],
        "arms": block3_arms,
        "challengerGatesVsP50": {
            "gate1_N_ciLowGt": -0.01,
            "gate2_W_ciLowGt": 0.0,
            "risk_anyDirLeP50": True,
            "risk_pairMeanLeP50": True,
        },
        "trainer": dict(cfg_doc["trainer"]),
    }

    report = {
        "schemaVersion": "q51-block2-screening-v1",
        "sourceRun": "runs/025",
        "planHash": manifest["planHash"],
        "rawLogitsMaxAbsError": max_err,
        "selectionRuleAt5000": rule,
        "p50BenchmarkAt5000": {"N_mean": p50_n_mean, "W_mean": p50_w_mean, "anyDirWLeChanceOf20": p50_any_le},
        "qualifyingCandidates": [q["arm"] for q in qualifiers],
        "lockedChallenger": locked_challenger,
        "block3Mode": block3_mode,
        "block3Arms": block3_arms,
        "fullRankingAt5000": ranking_all,
    }
    csv_rows = [
        {
            "rank": i + 1,
            "arm": x["arm"],
            "isCandidate": x["isCandidate"],
            "qualified": x["qualified"],
            "extraStorageFloats": x["extraStorageFloats"],
            "N_mean": x["N_mean"],
            "M_mean": x["M_mean"],
            "S_mean": x["S_mean"],
            "R_mean": x["R_mean"],
            "W_mean": x["W_mean"],
            "deltaN_vs_P50": x["deltaN_vs_P50"]["mean"],
            "deltaW_vs_P50": x["deltaW_vs_P50"]["mean"],
            "pairMeanWLeChanceOf20": x["pairMeanWLeChanceOf20"],
            "anyDirWLeChanceOf20": x["anyDirWLeChanceOf20"],
            "totalDirsWLeChanceOf40": x["totalDirsWLeChanceOf40"],
            "globalWorstDirW": x["globalWorstDirW"],
        }
        for i, x in enumerate(ranking_all)
    ]
    return report, csv_rows, block3_cfg


def main() -> int:
    ap = argparse.ArgumentParser(description="Q51 Block II Screening & Challenger Lock")
    ap.add_argument("--run-dir", default=str(ROOT / "runs" / "025"))
    ap.add_argument("--config", default=str(ROOT / "configs" / "v070_block2_bilateral_screen.json"))
    ap.add_argument("--out", default="")
    ap.add_argument("--csv", default="")
    ap.add_argument("--lock-block3-config", default="", help="Path to write locked Block III config before running Block III")
    args = ap.parse_args()

    rep, csv_rows, b3_cfg = analyze_block2(Path(args.run_dir), Path(args.config))
    print(f"=== Q51 Block II Screening ({rep['block3Mode']} | locked={rep['lockedChallenger']}) ===")
    for row in csv_rows:
        qtag = "QUAL" if row["qualified"] else ("BASE" if not row["isCandidate"] else "----")
        print(
            f"  #{row['rank']:2d} {row['arm']:8s} [{qtag}] N={row['N_mean']*100:5.2f}% ({row['deltaN_vs_P50']*100:+5.2f}) "
            f"W={row['W_mean']*100:5.2f}% ({row['deltaW_vs_P50']*100:+5.2f}) M={row['M_mean']*100:5.2f}% "
            f"anyDir<=12.5={row['anyDirWLeChanceOf20']:2d}/20 dirs<=12.5={row['totalDirsWLeChanceOf40']:2d}/40 extra={row['extraStorageFloats']}"
        )
    if args.lock_block3_config:
        p3 = Path(args.lock_block3_config)
        p3.write_text(json.dumps(b3_cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        rep["lockedBlock3ConfigLfSha256"] = lf_sha256(p3)
        print(f"[LOCK] Wrote Block III config -> {p3} (lfSha256={rep['lockedBlock3ConfigLfSha256']})")
    elif (ROOT / "configs" / "v070_block3_challenger_confirm.json").exists():
        rep["lockedBlock3ConfigLfSha256"] = lf_sha256(ROOT / "configs" / "v070_block3_challenger_confirm.json")
    if args.out:
        op = Path(args.out)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[WRITE] {op}")
    if args.csv:
        cp = Path(args.csv)
        cp.parent.mkdir(parents=True, exist_ok=True)
        with open(cp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)
        print(f"[WRITE] {cp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
