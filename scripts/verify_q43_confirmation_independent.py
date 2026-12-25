"""
Independent Non-Reporter Statistical Verification for Q43 Confirmation Study (runs/017).

Strictly pure Python standard library (`python -S` compatible, NEVER imports report.py or run_validation.py).
Recomputes all Q43 confirmatory dual gates, bilateral sender/receiver retention disclosures,
15,000-ep long-term outcomes, 0%-100% weighted scenarios, Leave-One-Pair-Out (LOPO) sensitivity,
worst-quantile & bottom-3 pairs, soft-vs-greedy divergence audit, and screening-vs-confirmation
conflict table directly from raw AB/BA directions in runs/017/results.json.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

ROOT = Path(__file__).resolve().parent.parent

T95 = {
    18: 2.10092204024096,
    19: 2.093024054408263,
}
VOLATILE_KEYS = frozenset({"elapsedSeconds", "createdAt", "updatedAt", "startedAt", "finishedAt"})


def strip_volatile(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: strip_volatile(v) for k, v in obj.items() if k not in VOLATILE_KEYS}
    if isinstance(obj, list):
        return [strip_volatile(x) for x in obj]
    return obj


def canonical_content_sha256(obj: Any) -> str:
    return hashlib.sha256(json.dumps(strip_volatile(obj), sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def summarize(vals: Sequence[float]) -> Dict[str, Any]:
    arr = [float(x) for x in vals]
    n = len(arr)
    mean = sum(arr) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in arr) / (n - 1)) if n > 1 else 0.0
    t_crit = T95[n - 1]
    half = t_crit * sd / math.sqrt(n)
    s_arr = sorted(arr)
    med = 0.5 * (s_arr[n // 2 - 1] + s_arr[n // 2]) if n % 2 == 0 else s_arr[n // 2]
    q10_pos = 0.10 * (n - 1)
    lo_i = int(math.floor(q10_pos))
    hi_i = int(math.ceil(q10_pos))
    q10 = s_arr[lo_i] + (s_arr[hi_i] - s_arr[lo_i]) * (q10_pos - lo_i)
    return {
        "n": n,
        "mean": round(mean, 8),
        "sd": round(sd, 8),
        "halfCi95": round(half, 8),
        "ci95Low": round(mean - half, 8),
        "ci95High": round(mean + half, 8),
        "median": round(med, 8),
        "q10": round(q10, 8),
        "min": round(s_arr[0], 8),
        "max": round(s_arr[-1], 8),
        "posCount": sum(1 for x in arr if x > 1e-12),
        "negCount": sum(1 for x in arr if x < -1e-12),
        "eqCount": sum(1 for x in arr if abs(x) <= 1e-12),
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Read-only independent non-reporter verification for Q43 confirmation study (writes only with explicit --out/--pairs-csv or --write-default)."
    )
    ap.add_argument("--run-dir", type=str, default=str(ROOT / "runs/017"))
    ap.add_argument("--config", type=str, default=str(ROOT / "configs/retention_confirm.json"))
    ap.add_argument("--out", type=str, default=None, help="Optional explicit output path for recomputed JSON (default: read-only verification against reports/q43_confirmation_results.json)")
    ap.add_argument("--pairs-csv", type=str, default=None, help="Optional explicit output path for recomputed CSV (default: read-only verification against reports/q43_confirmation_pairs.csv)")
    ap.add_argument("--write-default", action="store_true", help="Explicitly write to default reports/q43_confirmation_{results.json,pairs.csv} (for blank-slate cleanroom rebuilds)")
    ap.add_argument("--allow-custom-run", action="store_true", help="Allow non-archived custom confirmation runs outside configs/archived_runs_registry.json")
    args = ap.parse_args()

    cfg_p = Path(args.config).resolve()
    run_dir = Path(args.run_dir).resolve()
    out_json = Path(args.out).resolve() if args.out else (ROOT / "reports/q43_confirmation_results.json" if args.write_default else None)
    out_csv = Path(args.pairs_csv).resolve() if args.pairs_csv else (ROOT / "reports/q43_confirmation_pairs.csv" if args.write_default else None)
    assert cfg_p.exists(), f"Missing frozen confirmation config {cfg_p}"
    assert (run_dir / "results.json").exists() and (run_dir / "run_manifest.json").exists(), f"Missing {run_dir}"

    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    man = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    raw = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    assert raw.get("planHash") == man.get("planHash"), "017 results.json planHash contradicts run_manifest.json!"

    # Verify runs/017 strictly matches frozen configs/retention_confirm.json & is disjoint from runs/016!
    spec = man["effectiveSpec"]
    for fld in ("methodName", "protocolVersion", "K", "numSeedPairs", "baseSeedA", "baseSeedB", "seedStep", "pretrainEpisodes", "readaptEpisodes", "checkpoints", "decayFactor", "decayUntilEpisodes", "arms", "directions", "rngTagPrefix"):
        assert spec.get(fld) == cfg.get(fld), f"017 spec.{fld} mismatch vs frozen retention_confirm.json!"

    arms = list(cfg["arms"])
    cand_arms = [a for a in arms if a not in ("A", "B", "C", "E")]
    assert len(cand_arms) == 1, f"Confirmation config must lock exactly 1 candidate arm, got {cand_arms}"
    cand = cand_arms[0]
    assert cfg.get("lockedCandidate") == cand, "lockedCandidate field mismatch!"

    recs = sorted(raw["records"].values(), key=lambda r: r["pairIndex"])
    assert len(recs) == 20, f"Expected 20 pairs in runs/017, got {len(recs)}"
    cps = list(cfg["checkpoints"])
    i5k = cps.index(5000)
    i15k = cps.index(15000)
    K_val = int(cfg["K"])
    noise_p = float((cfg.get("trainer") or {}).get("noiseP", 0.0))

    # Verify archived registry canonical hash when planHash matches frozen archived 017 (unless --allow-custom-run)
    reg_p = ROOT / "configs/archived_runs_registry.json"
    if not args.allow_custom_run and reg_p.exists():
        reg = json.loads(reg_p.read_text(encoding="utf-8"))
        q43_slot = (reg.get("slots") or {}).get("q43_confirmation")
        if q43_slot and q43_slot.get("planHash") == man.get("planHash"):
            act_sha = canonical_content_sha256(raw)
            assert act_sha == q43_slot["canonicalContentSha256"], (
                f"runs/017 canonical content SHA mismatch vs frozen registry ({act_sha[:16]} != {q43_slot['canonicalContentSha256'][:16]})!"
            )

    # Verify seed values strictly match frozen confirmation config (baseSeedA/B + i*seedStep)
    for i, r in enumerate(recs):
        exp_a = int(cfg["baseSeedA"]) + i * int(cfg["seedStep"])
        exp_b = int(cfg["baseSeedB"]) + i * int(cfg["seedStep"])
        assert int(r["seedA"]) == exp_a and int(r["seedB"]) == exp_b, f"017 pair {i} seed mismatch: got ({r['seedA']},{r['seedB']}), expected ({exp_a},{exp_b})"

    # Cross-check disjointness from runs/016
    if (ROOT / "runs/016/results.json").exists():
        r16 = json.loads((ROOT / "runs/016/results.json").read_text(encoding="utf-8"))
        seeds16 = {(r["seedA"], r["seedB"]) for r in r16["records"].values()}
        seeds17 = {(r["seedA"], r["seedB"]) for r in recs}
        assert seeds16.isdisjoint(seeds17), "FATAL: runs/017 seeds overlap runs/016 screening set!"

    # Independent per-node mathematical consistency, bounds, 0-drift, returnToOriginal & RNG sync check (Q46/Q47)!
    for r in recs:
        pi = int(r["pairIndex"])
        for d in ("AB", "BA"):
            dd = r["directions"][d]
            exp_ds = (int(r["seedA"]) * 31 + int(r["seedB"])) if d == "AB" else (int(r["seedB"]) * 31 + int(r["seedA"]))
            assert int(dd["dirSeed"]) == exp_ds, f"017 pair {pi} {d} dirSeed mismatch!"
            aobj = dd["arms"][cand]
            if not aobj["updateReceiver"]:
                assert aobj["finalReceiverFingerprint"] == dd["swappedInitReceiverFingerprint"], f"017 pair {pi} {d} frozen receiver drifted!"
            if not aobj["updateSender"]:
                assert aobj["finalSenderFingerprint"] == dd["swappedInitSenderFingerprint"], f"017 pair {pi} {d} frozen sender drifted!"
            for ci, ep in enumerate(cps):
                rngs_at_ci = set()
                for arm in arms:
                    pt = dd["arms"][arm]["checkpoints"][ci]
                    assert int(pt["episodes"]) == ep, f"017 pair {pi} {d} {arm}[{ci}] ep mismatch"
                    a_val = float(pt["analytical"])
                    g_val = float(pt["greedy"])
                    s_ent = float(pt["senderEntropyNats"])
                    r_ent = float(pt["receiverEntropyNats"])
                    assert math.isfinite(a_val) and 0.0 <= a_val <= 1.0, f"017 pair {pi} {d} {arm} ep={ep} bad analytical={a_val}"
                    assert math.isfinite(g_val) and 0.0 <= g_val <= 1.0, f"017 pair {pi} {d} {arm} ep={ep} bad greedy={g_val}"
                    assert math.isfinite(s_ent) and 0.0 <= s_ent <= math.log(K_val) + 1e-5
                    assert math.isfinite(r_ent) and 0.0 <= r_ent <= math.log(8) + 1e-5
                    gs = [int(v) for v in pt["greedySenderMap"]]
                    gr = [int(v) for v in pt["greedyReceiverMap"]]
                    assert len(gs) == 8 and len(gr) == K_val
                    g_hits = sum(1 for t in range(8) if gr[gs[t]] == t)
                    if noise_p == 0.0:
                        assert abs(g_val - g_hits / 8.0) <= 1e-6, f"017 pair {pi} {d} {arm} ep={ep} greedy vs maps mismatch"
                    # Universal entropy-greedy mathematical bounds (catches 0.98549->0.001 even without registry!)
                    if g_hits > 0:
                        math_lo = (1.0 - noise_p) * (g_hits / 8.0) * math.exp(-(8.0 * s_ent + K_val * r_ent) / float(g_hits))
                        assert a_val >= math_lo - 1e-5, (
                            f"017 pair {pi} {d} {arm} ep={ep}: analytical={a_val:.6f} violates universal entropy-greedy lower bound {math_lo:.6f}!"
                        )
                    if noise_p == 0.0:
                        math_hi = min(1.0, (g_hits / 8.0) + s_ent + ((8.0 - g_hits) / 8.0) * (1.0 - math.exp(-K_val * r_ent)))
                        assert a_val <= math_hi + 1e-5, (
                            f"017 pair {pi} {d} {arm} ep={ep}: analytical={a_val:.6f} violates universal entropy-greedy upper bound {math_hi:.6f}!"
                        )
                    if arm != "C":
                        rto = pt["returnToOriginal"]
                        sb, rb = float(rto["senderBack"]), float(rto["receiverBack"])
                        mr, ws = float(rto["meanRetention"]), float(rto["worstSide"])
                        assert 0.0 <= sb <= 1.0 and 0.0 <= rb <= 1.0
                        assert abs(mr - 0.5 * (sb + rb)) <= 1e-6, f"017 pair {pi} {d} {arm} ep={ep} meanRetention mismatch"
                        assert abs(ws - min(sb, rb)) <= 1e-6, f"017 pair {pi} {d} {arm} ep={ep} worstSide mismatch"
                    rngs_at_ci.add(int(pt["rngState"]))
                assert len(rngs_at_ci) == 1, f"017 pair {pi} {d} ep={ep} cross-arm rngState mismatch: {rngs_at_ci}"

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

    def pair_diff(arm_hi: str, arm_lo: str, ci: int, metric: str) -> List[float]:
        out = []
        for r in recs:
            ab_h = r["directions"]["AB"]["arms"][arm_hi]["checkpoints"][ci]
            ba_h = r["directions"]["BA"]["arms"][arm_hi]["checkpoints"][ci]
            ab_l = r["directions"]["AB"]["arms"][arm_lo]["checkpoints"][ci]
            ba_l = r["directions"]["BA"]["arms"][arm_lo]["checkpoints"][ci]
            if metric in ("analytical", "greedy"):
                d_ab = float(ab_h[metric]) - float(ab_l[metric])
                d_ba = float(ba_h[metric]) - float(ba_l[metric])
            else:
                d_ab = float(ab_h["returnToOriginal"][metric]) - float(ab_l["returnToOriginal"][metric])
                d_ba = float(ba_h["returnToOriginal"][metric]) - float(ba_l["returnToOriginal"][metric])
            out.append(0.5 * (d_ab + d_ba))
        return out

    # Dual Confirmatory Gates at ep=5,000
    orig_gain_5k_vals = pair_diff(cand, "E", i5k, "meanRetention")
    new_diff_5k_vals = pair_diff(cand, "E", i5k, "analytical")
    sender_gain_5k_vals = pair_diff(cand, "E", i5k, "senderBack")
    receiver_gain_5k_vals = pair_diff(cand, "E", i5k, "receiverBack")
    worst_gain_5k_vals = pair_diff(cand, "E", i5k, "worstSide")

    gate1_stat = summarize(orig_gain_5k_vals)
    gate2_stat = summarize(new_diff_5k_vals)
    sender_gain_5k = summarize(sender_gain_5k_vals)
    receiver_gain_5k = summarize(receiver_gain_5k_vals)
    worst_gain_5k = summarize(worst_gain_5k_vals)

    gate1_pass = gate1_stat["ci95Low"] > 0.05
    gate2_pass = gate2_stat["ci95Low"] > -0.03
    both_gates_pass = gate1_pass and gate2_pass
    verdict = "CONFIRMED_DUAL_GATE_PASS" if both_gates_pass else "UNCONFIRMED_GATE_FAILED"

    # Bilateral vs single-side honesty check!
    bilateral_improved = (sender_gain_5k["ci95Low"] > 0.0) and (receiver_gain_5k["ci95Low"] > 0.0)
    if bilateral_improved:
        bilateral_status = "BILATERAL_BOTH_SIDES_IMPROVED"
    elif sender_gain_5k["ci95Low"] > 0.0 or receiver_gain_5k["ci95Low"] > 0.0:
        protected_side = "receiverBack (frozen receiver)" if receiver_gain_5k["mean"] > sender_gain_5k["mean"] else "senderBack (frozen sender)"
        bilateral_status = f"SINGLE_SIDE_PROTECTED_ONLY ({protected_side}; opposite side NOT improved — DO NOT claim bilateral improvement)"
    else:
        bilateral_status = "NEITHER_SIDE_IMPROVED"

    # Full by-arm stats at every checkpoint
    by_arm: Dict[str, Any] = {}
    for arm in arms:
        is_sw = arm != "C"
        entry: Dict[str, Any] = {
            "newSoft": [summarize(pair_vals(arm, ci, "analytical")) for ci in range(len(cps))],
            "newGreedy": [summarize(pair_vals(arm, ci, "greedy")) for ci in range(len(cps))],
        }
        if is_sw:
            for mk in ("meanRetention", "senderBack", "receiverBack", "worstSide", "meanRetentionGreedy", "senderBackGreedy", "receiverBackGreedy"):
                entry[mk] = [summarize(pair_vals(arm, ci, mk)) for ci in range(len(cps))]
        by_arm[arm] = entry

    # Contrasts at 5k and 15k (Cand vs E, B, A, C)
    contrasts: Dict[str, Any] = {}
    for ep_lbl, ci in (("5000", i5k), ("15000", i15k)):
        contrasts[ep_lbl] = {}
        for ref in ("E", "B", "A", "C"):
            c_obj: Dict[str, Any] = {
                "newSoft": summarize(pair_diff(cand, ref, ci, "analytical")),
                "newGreedy": summarize(pair_diff(cand, ref, ci, "greedy")),
            }
            if ref != "C":
                c_obj["origMean"] = summarize(pair_diff(cand, ref, ci, "meanRetention"))
                c_obj["senderBack"] = summarize(pair_diff(cand, ref, ci, "senderBack"))
                c_obj["receiverBack"] = summarize(pair_diff(cand, ref, ci, "receiverBack"))
                c_obj["worstSide"] = summarize(pair_diff(cand, ref, ci, "worstSide"))
                c_obj["origGreedy"] = summarize(pair_diff(cand, ref, ci, "meanRetentionGreedy"))
            contrasts[ep_lbl][f"{cand}_minus_{ref}"] = c_obj

    # Weighted fixed-policy scenarios (0%, 25%, 50%, 75%, 100% original-partner weight)
    weighted_scenarios: Dict[str, Any] = {}
    for ep_lbl, ci in (("5000", i5k), ("15000", i15k)):
        weighted_scenarios[ep_lbl] = {}
        for w_pct in (0, 25, 50, 75, 100):
            w = w_pct / 100.0
            sc_row: Dict[str, Any] = {}
            for arm in ("A", "B", "E", cand):
                vals_w = [
                    w * o + (1.0 - w) * n
                    for n, o in zip(pair_vals(arm, ci, "analytical"), pair_vals(arm, ci, "meanRetention"))
                ]
                sc_row[arm] = summarize(vals_w)
            diff_ce = [
                (w * o_c + (1.0 - w) * n_c) - (w * o_e + (1.0 - w) * n_e)
                for n_c, o_c, n_e, o_e in zip(
                    pair_vals(cand, ci, "analytical"), pair_vals(cand, ci, "meanRetention"),
                    pair_vals("E", ci, "analytical"), pair_vals("E", ci, "meanRetention"),
                )
            ]
            sc_row[f"{cand}_minus_E"] = summarize(diff_ce)
            weighted_scenarios[ep_lbl][f"origWeight_{w_pct}pct"] = sc_row

    # Leave-One-Pair-Out (LOPO) sensitivity on BOTH Gate 1 and Gate 2
    lopo_rows = []
    for drop_i in range(20):
        g1_sub = summarize([v for i, v in enumerate(orig_gain_5k_vals) if i != drop_i])
        g2_sub = summarize([v for i, v in enumerate(new_diff_5k_vals) if i != drop_i])
        lopo_rows.append({
            "droppedPairIndex": drop_i,
            "droppedSeeds": f"{recs[drop_i]['seedA']}/{recs[drop_i]['seedB']}",
            "gate1_origGain_ciLow": g1_sub["ci95Low"],
            "gate1_pass": g1_sub["ci95Low"] > 0.05,
            "gate2_newDiff_ciLow": g2_sub["ci95Low"],
            "gate2_pass": g2_sub["ci95Low"] > -0.03,
            "bothPass": (g1_sub["ci95Low"] > 0.05) and (g2_sub["ci95Low"] > -0.03),
        })

    # Worst-3 pairs (by Cand new5k and by Cand orig5k) & soft-vs-greedy divergence audit
    pair_rows_detail = []
    soft_greedy_divergences = []
    for idx, r in enumerate(recs):
        c_n5 = pair_vals(cand, i5k, "analytical")[idx]
        c_o5 = pair_vals(cand, i5k, "meanRetention")[idx]
        c_sb5 = pair_vals(cand, i5k, "senderBack")[idx]
        c_rb5 = pair_vals(cand, i5k, "receiverBack")[idx]
        c_ws5 = pair_vals(cand, i5k, "worstSide")[idx]
        e_n5 = pair_vals("E", i5k, "analytical")[idx]
        e_o5 = pair_vals("E", i5k, "meanRetention")[idx]
        b_n5 = pair_vals("B", i5k, "analytical")[idx]
        b_o5 = pair_vals("B", i5k, "meanRetention")[idx]
        pair_rows_detail.append({
            "pairIndex": r["pairIndex"],
            "seedA": r["seedA"],
            "seedB": r["seedB"],
            "A_new5k": round(pair_vals("A", i5k, "analytical")[idx], 6),
            "B_new5k": round(b_n5, 6),
            "C_new5k": round(pair_vals("C", i5k, "analytical")[idx], 6),
            "E_new5k": round(e_n5, 6),
            f"{cand}_new5k": round(c_n5, 6),
            f"{cand}_minus_E_new5k": round(c_n5 - e_n5, 6),
            "E_orig5k": round(e_o5, 6),
            f"{cand}_orig5k": round(c_o5, 6),
            f"{cand}_senderBack5k": round(c_sb5, 6),
            f"{cand}_receiverBack5k": round(c_rb5, 6),
            f"{cand}_worstSide5k": round(c_ws5, 6),
            f"{cand}_minus_E_orig5k": round(c_o5 - e_o5, 6),
            f"{cand}_new15k": round(pair_vals(cand, i15k, "analytical")[idx], 6),
            f"{cand}_orig15k": round(pair_vals(cand, i15k, "meanRetention")[idx], 6),
        })
        # Track any consecutive interval where soft drops >= 1pp while greedy rises >= 1pp (or vice versa)
        for d in ("AB", "BA"):
            for arm in ("B", "E", cand):
                traj = r["directions"][d]["arms"][arm]["checkpoints"]
                for ci in range(1, len(cps)):
                    ds = traj[ci]["analytical"] - traj[ci - 1]["analytical"]
                    dg = traj[ci]["greedy"] - traj[ci - 1]["greedy"]
                    if (ds < -0.01 and dg > 0.01) or (ds > 0.01 and dg < -0.01):
                        soft_greedy_divergences.append({
                            "pairIndex": r["pairIndex"],
                            "direction": d,
                            "arm": arm,
                            "interval": f"{cps[ci-1]}->{cps[ci]}",
                            "deltaSoft": round(ds, 6),
                            "deltaGreedy": round(dg, 6),
                        })

    worst3_new = sorted(pair_rows_detail, key=lambda x: x[f"{cand}_new5k"])[:3]
    worst3_orig = sorted(pair_rows_detail, key=lambda x: x[f"{cand}_orig5k"])[:3]

    # Compare screening (runs/016) vs confirmation (runs/017) explicitly for conflicts!
    screen_vs_confirm = None
    q42_p = ROOT / "reports/q42_screening_selection.json"
    if q42_p.exists():
        q42 = json.loads(q42_p.read_text(encoding="utf-8"))
        s_a5 = q42["byArm"][cand]["at5000"]
        s_a15 = q42["byArm"][cand]["at15000"]
        screen_vs_confirm = {
            "screen5k_newSoft": s_a5["newSoft"]["mean"],
            "confirm5k_newSoft": by_arm[cand]["newSoft"][i5k]["mean"],
            "delta_newSoft": round(by_arm[cand]["newSoft"][i5k]["mean"] - s_a5["newSoft"]["mean"], 6),
            "screen5k_newMinusE": s_a5["newSoftMinusE"]["mean"],
            "confirm5k_newMinusE": gate2_stat["mean"],
            "screen5k_origMean": s_a5["meanRetention"]["mean"],
            "confirm5k_origMean": by_arm[cand]["meanRetention"][i5k]["mean"],
            "delta_origMean": round(by_arm[cand]["meanRetention"][i5k]["mean"] - s_a5["meanRetention"]["mean"], 6),
            "screen5k_origMinusE": s_a5["origMeanMinusE"]["mean"],
            "confirm5k_origMinusE": gate1_stat["mean"],
            "screen15k_newSoft": s_a15["newSoft"]["mean"],
            "confirm15k_newSoft": by_arm[cand]["newSoft"][i15k]["mean"],
            "directionConsistent": (
                (s_a5["origMeanMinusE"]["mean"] > 0) == (gate1_stat["mean"] > 0)
                and (s_a5["newSoftMinusE"]["mean"] > -0.03) == (gate2_stat["mean"] > -0.03)
            ),
        }

    # Build CSV string (write ONLY if explicit --pairs-csv or --write-default was passed; strictly read-only by default!)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(pair_rows_detail[0].keys()), lineterminator="\n")
    w.writeheader()
    w.writerows(pair_rows_detail)
    csv_text = buf.getvalue()

    out_doc = {
        "schemaVersion": "signallab.q43.v1",
        "sourceRun": "runs/017",
        "sourceResultsContentSha256": canonical_content_sha256(raw),
        "protocolVersion": cfg["protocolVersion"],
        "nPairs": len(recs),
        "checkpoints": cps,
        "arms": arms,
        "lockedCandidate": cand,
        "dualGatesAt5000": {
            "gate1_origMeanGainVsE": {**gate1_stat, "thresholdCiLow": 0.05, "passed": gate1_pass},
            "gate2_newPartnerDiffVsE": {**gate2_stat, "thresholdCiLow": -0.03, "passed": gate2_pass},
            "bothGatesPassed": both_gates_pass,
            "verdict": verdict,
        },
        "bilateralDisclosureAt5000": {
            "candidate_senderBack": by_arm[cand]["senderBack"][i5k],
            "candidate_receiverBack": by_arm[cand]["receiverBack"][i5k],
            "candidate_meanRetention": by_arm[cand]["meanRetention"][i5k],
            "candidate_worstSide": by_arm[cand]["worstSide"][i5k],
            "senderBack_minus_E": sender_gain_5k,
            "receiverBack_minus_E": receiver_gain_5k,
            "worstSide_minus_E": worst_gain_5k,
            "bilateralImproved": bilateral_improved,
            "bilateralStatus": bilateral_status,
        },
        "byArm": by_arm,
        "contrasts": contrasts,
        "weightedScenarios": weighted_scenarios,
        "lopoSensitivity": {
            "all20PassBothGates": all(x["bothPass"] for x in lopo_rows),
            "minGate1CiLow": min(x["gate1_origGain_ciLow"] for x in lopo_rows),
            "minGate2CiLow": min(x["gate2_newDiff_ciLow"] for x in lopo_rows),
            "rows": lopo_rows,
        },
        "worst3ByNew5k": worst3_new,
        "worst3ByOrig5k": worst3_orig,
        "softVsGreedyDivergenceCount": len(soft_greedy_divergences),
        "softVsGreedyDivergenceExamples": soft_greedy_divergences[:15],
        "screeningVsConfirmation": screen_vs_confirm,
    }

    if out_csv is not None:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        out_csv.write_text(csv_text, encoding="utf-8")
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(out_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    else:
        # Read-only verification mode: cross-check existing reports/q43_confirmation_{results.json,pairs.csv} WITHOUT modifying disk!
        def_json = ROOT / "reports/q43_confirmation_results.json"
        def_csv = ROOT / "reports/q43_confirmation_pairs.csv"
        if def_json.exists():
            existing_doc = json.loads(def_json.read_text(encoding="utf-8"))
            assert existing_doc == out_doc, "Read-only mismatch: existing reports/q43_confirmation_results.json contradicts raw runs/017 recomputation!"
        if def_csv.exists():
            existing_csv = def_csv.read_text(encoding="utf-8").replace("\r\n", "\n")
            assert existing_csv == csv_text, "Read-only mismatch: existing reports/q43_confirmation_pairs.csv contradicts raw runs/017 recomputation!"

    print(f"\n================ Q43 INDEPENDENT CONFIRMATION (runs/017, n=20 fresh pairs, LOCKED={cand}) ================")
    print(f"  Verdict: {verdict}")
    print(f"  Gate 1 (OrigMean {cand}-E @5k, need CI_low > +5.00 pp): {gate1_stat['mean']*100:+.2f} +/- {gate1_stat['halfCi95']*100:.2f} pp, 95% CI [{gate1_stat['ci95Low']*100:+.2f}, {gate1_stat['ci95High']*100:+.2f}] ({gate1_stat['posCount']}/20+) -> {'PASS' if gate1_pass else 'FAIL'}")
    print(f"  Gate 2 (NewSoft  {cand}-E @5k, need CI_low > -3.00 pp): {gate2_stat['mean']*100:+.2f} +/- {gate2_stat['halfCi95']*100:.2f} pp, 95% CI [{gate2_stat['ci95Low']*100:+.2f}, {gate2_stat['ci95High']*100:+.2f}] ({gate2_stat['posCount']}/20+) -> {'PASS' if gate2_pass else 'FAIL'}")
    print(f"  Bilateral @5k ({cand}): senderBack={by_arm[cand]['senderBack'][i5k]['mean']*100:.2f}%, receiverBack={by_arm[cand]['receiverBack'][i5k]['mean']*100:.2f}%, mean={by_arm[cand]['meanRetention'][i5k]['mean']*100:.2f}%, worstSide={by_arm[cand]['worstSide'][i5k]['mean']*100:.2f}%")
    print(f"  Bilateral Status: {bilateral_status}")
    print(f"  15,000 ep ({cand} vs E): new={by_arm[cand]['newSoft'][i15k]['mean']*100:.2f}% vs {by_arm['E']['newSoft'][i15k]['mean']*100:.2f}% | orig={by_arm[cand]['meanRetention'][i15k]['mean']*100:.2f}% vs {by_arm['E']['meanRetention'][i15k]['mean']*100:.2f}%")
    print(f"  LOPO (all 20 pass both gates={out_doc['lopoSensitivity']['all20PassBothGates']}, minG1CiLow={out_doc['lopoSensitivity']['minGate1CiLow']*100:+.2f}pp, minG2CiLow={out_doc['lopoSensitivity']['minGate2CiLow']*100:+.2f}pp)")
    print(f"  Soft-vs-Greedy opposite-direction intervals found: {len(soft_greedy_divergences)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
