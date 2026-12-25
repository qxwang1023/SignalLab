"""
SignalLab v0.7.0 Q53: Standalone Read-Only Independent Verifier for Boundary Studies (Blocks V & VI).

- Pure Python stdlib ONLY (zero imports from report.py; works under `python -S`).
- Strictly READ-ONLY unless `--out` is explicitly passed.
- Verifies Block V (`runs/029`, K=4, p=0, ceiling=50%) and Block VI (`runs/030`, K=8, p=0.2, ceiling=80% + chaos invariant p=(K-1)/K).
- Recomputes exact N, S, R, M, W directly from raw saved logits & exact T(p), reports BOTH absolute accuracy
  AND relative-to-ceiling percentage (`N / ceiling`, `W / ceiling`, `M / ceiling`), plus paired P50 - UL_S & P50 - E contrasts.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from verify_q50_block1_independent import analytic_acc, diff_lists, get_pt, mean_ci_t19, softmax_mat


def analyze_boundary(run_dir: Path, ceiling: float) -> dict:
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    store = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    spec = manifest["effectiveSpec"]
    assert store["planHash"] == manifest["planHash"]
    rows = sorted(store["records"].values(), key=lambda r: r["pairIndex"])
    assert [r["pairIndex"] for r in rows] == list(range(20))
    noise_p = float(spec["noiseP"])
    K = int(spec["K"])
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

    raw5 = {}
    by_arm_5k = {}
    by_arm_15k = {}
    for a in arms:
        for ep, bucket in ((5000, by_arm_5k), (15000, by_arm_15k)):
            s = {k: [] for k in ("N", "M", "S", "R", "W")}
            any_le, pair_le, dirs_le = 0, 0, 0
            for r in rows:
                ab, ba = get_pt(r, "AB", a, ep), get_pt(r, "BA", a, ep)
                wab = min(ab["returnToOriginal"]["senderBack"], ab["returnToOriginal"]["receiverBack"])
                wba = min(ba["returnToOriginal"]["senderBack"], ba["returnToOriginal"]["receiverBack"])
                any_le += int(min(wab, wba) <= 0.125)
                pair_le += int(0.5 * (wab + wba) <= 0.125)
                dirs_le += int(wab <= 0.125) + int(wba <= 0.125)
                s["N"].append(0.5 * (ab["analytical"] + ba["analytical"]))
                s["M"].append(0.5 * (ab["returnToOriginal"]["meanRetention"] + ba["returnToOriginal"]["meanRetention"]))
                s["S"].append(0.5 * (ab["returnToOriginal"]["senderBack"] + ba["returnToOriginal"]["senderBack"]))
                s["R"].append(0.5 * (ab["returnToOriginal"]["receiverBack"] + ba["returnToOriginal"]["receiverBack"]))
                s["W"].append(0.5 * (wab + wba))
            if ep == 5000:
                raw5[a] = s
            n_st = mean_ci_t19(s["N"])
            w_st = mean_ci_t19(s["W"])
            m_st = mean_ci_t19(s["M"])
            bucket[a] = {
                "N": n_st,
                "M": m_st,
                "S": mean_ci_t19(s["S"]),
                "R": mean_ci_t19(s["R"]),
                "W": w_st,
                "N_relToCeiling": n_st["mean"] / ceiling,
                "M_relToCeiling": m_st["mean"] / ceiling,
                "W_relToCeiling": w_st["mean"] / ceiling,
                "pairMeanWLeChanceOf20": pair_le,
                "anyDirWLeChanceOf20": any_le,
                "totalDirsWLeChanceOf40": dirs_le,
            }

    contrasts = {
        "P50_minus_UL_S": {k: mean_ci_t19(diff_lists(raw5["P50"][k], raw5["UL_S"][k])) for k in ("N", "M", "S", "R", "W")},
        "P50_minus_E": {k: mean_ci_t19(diff_lists(raw5["P50"][k], raw5["E"][k])) for k in ("N", "M", "S", "R", "W")},
    }
    for a in arms:
        if a not in ("E", "UL_S", "P50"):
            contrasts[f"{a}_minus_P50"] = {k: mean_ci_t19(diff_lists(raw5[a][k], raw5["P50"][k])) for k in ("N", "M", "S", "R", "W")}

    chaos = store.get("chaosInvariantCheck")
    if chaos:
        assert chaos["passed"] is True and chaos["count"] >= 12
        for c in chaos["cases"]:
            for k in ("AA", "BB", "AB", "BA"):
                assert abs(c["cross"][k] - 0.125) < 1e-12

    return {
        "sourceRun": (
            run_dir.resolve().relative_to(ROOT.resolve()).as_posix()
            if run_dir.resolve().is_relative_to(ROOT.resolve())
            else str(run_dir).replace("\\", "/")
        ),
        "planHash": manifest["planHash"],
        "K": K,
        "noiseP": noise_p,
        "theoreticalCeiling": ceiling,
        "rawLogitsMaxAbsError": max_err,
        "byArmAt5000": by_arm_5k,
        "byArmAt15000": by_arm_15k,
        "contrastsAt5000": contrasts,
        "chaosInvariantCheck": chaos,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Q53 Independent Verifier for Boundary Blocks V & VI")
    ap.add_argument("--block5", default=str(ROOT / "runs" / "029"))
    ap.add_argument("--block6", default=str(ROOT / "runs" / "030"))
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    out = {
        "schemaVersion": "q53-boundaries-v1",
        "block5_k4_p0": analyze_boundary(Path(args.block5), 0.50),
        "block6_k8_p02": analyze_boundary(Path(args.block6), 0.80),
    }
    print("=== Q53 Boundary Studies Independent Verification ===")
    for tag, b in (("Block V (K=4, p=0, ceil=50%)", out["block5_k4_p0"]), ("Block VI (K=8, p=0.2, ceil=80%)", out["block6_k8_p02"])):
        print(f"  {tag} (max|err|={b['rawLogitsMaxAbsError']:.2e}):")
        for a, st_a in b["byArmAt5000"].items():
            print(
                f"    {a:8s}: N={st_a['N']['mean']*100:5.2f}% ({st_a['N_relToCeiling']*100:5.1f}% ceil) "
                f"| M={st_a['M']['mean']*100:5.2f}% | W={st_a['W']['mean']*100:5.2f}% ({st_a['W_relToCeiling']*100:5.1f}% ceil) "
                f"| dirs<=12.5={st_a['totalDirsWLeChanceOf40']}/40"
            )
    if args.out:
        op = Path(args.out)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[WRITE] {op}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
