"""
Independent Non-Reporter Statistical Recompute, Identity, Integrity & Ground-Truth Spot-Replay Audit
for Q34, Q35, and Extensions (Hardened for v0.6.0 / Q37-Q38).

Strictly does NOT import report.py or run_validation.py, and runs under `python -S`
(pure Python standard library only) to serve as an independent second-implementation
audit of:
  1. Required study slots (runs/011 + extensions g2Anneal/012, replication/013, k4Boundary/014, noiseP02/015)
     bound strictly to frozen configs/*.json specs & cross-study seed/RNG-stream disjointness + 012/011 Arm-G parity.
  2. Full per-node bounds & consistency on symbolUsage, activeSymbols, greedy vs greedySender/ReceiverMap,
     baselineLen, rngState, signed returnToOriginal losses, E.postShrinkBeforeLearning.returnToOriginal, and non-null oneShotMultiplier.
  3. reports/summary.json == parsed data/experiment_data.js, CSV parity, and primary +/- 2 pp practical threshold verdict.
  4. Gradient diagnostics (010, 011, 015): non-negative norms, valid cosines/SNRs, sourceResultsContentSha256 binding,
     010 tail-case agreement, and exact match with summary.json['gradientDiagnostics'].
  5. Independent from-seed deterministic pair-0 spot-replay of runs/010 (ep=0..200) and runs/011 (ep=0..200 + postShrink),
     catching plausible in-range numeric tampers purely from mathematical ground truth!
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import signallab_py as slp  # Pure stdlib deterministic engine only (NEVER report.py / run_validation.py)

# Independent exact two-sided 95% t critical values (alpha=0.05) for df=1..30
T95_TABLE = {
    1: 12.706204736432095,
    2: 4.302652729911275,
    3: 3.182446305284263,
    4: 2.7764451051977987,
    5: 2.5705818366147395,
    10: 2.2281388519649385,
    11: 2.200985160082949,
    15: 2.131449545559323,
    19: 2.093024054408263,
    20: 2.0859634472658364,
    29: 2.045229642132703,
}

VOLATILE_KEYS = frozenset({"elapsedSeconds", "createdAt", "updatedAt", "startedAt", "finishedAt"})

REQUIRED_MECHANISM_SLOTS = {
    "forgettingMechanisms": ("configs/forgetting_mechanisms.json", "runs/011"),
    "g2Anneal": ("configs/ext_g2_anneal.json", "runs/012"),
    "replication": ("configs/ext_replication.json", "runs/013"),
    "k4Boundary": ("configs/ext_k4_boundary.json", "runs/014"),
    "noiseP02": ("configs/ext_noise_p02.json", "runs/015"),
}


def strip_volatile(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: strip_volatile(v) for k, v in obj.items() if k not in VOLATILE_KEYS}
    if isinstance(obj, list):
        return [strip_volatile(x) for x in obj]
    return obj


def canonical_content_sha256(obj: Any) -> str:
    raw = json.dumps(strip_volatile(obj), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def indep_summarize(vals: List[float]) -> Dict[str, Any]:
    n = len(vals)
    assert n >= 2, f"Need n>=2, got {n}"
    mean = sum(vals) / n
    var = sum((x - mean) ** 2 for x in vals) / (n - 1)
    sd = math.sqrt(var)
    se = sd / math.sqrt(n)
    t_crit = T95_TABLE[n - 1]
    half = t_crit * se
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "se": se,
        "halfCi95": half,
        "ci95Low": mean - half,
        "ci95High": mean + half,
        "pos": sum(1 for x in vals if x > 1e-12),
        "neg": sum(1 for x in vals if x < -1e-12),
        "eq": sum(1 for x in vals if abs(x) <= 1e-12),
    }


def pearson_r(xs: List[float], ys: List[float]) -> float:
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    dx = sum((a - mx) ** 2 for a in xs)
    dy = sum((b - my) ** 2 for b in ys)
    return num / math.sqrt(dx * dy) if dx > 0 and dy > 0 else 0.0


def assert_close(label: str, actual: float, expected: float, tol: float = 1e-6) -> None:
    if not (is_num(actual) and is_num(expected)) or abs(float(actual) - float(expected)) > tol:
        raise AssertionError(f"Mismatch at {label}: actual={actual!r}, expected={expected!r} (tol={tol})")


def parse_exp_js(path: Path) -> Dict[str, Any]:
    txt = path.read_text(encoding="utf-8")
    marker = "window.SIGNALLAB_EXPERIMENTS ="
    idx = txt.find(marker)
    assert idx >= 0, f"{path} missing SIGNALLAB_EXPERIMENTS assignment"
    body = txt[idx + len(marker):].strip()
    if body.endswith(";"):
        body = body[:-1].strip()
    return json.loads(body)


def verify_slot_matches_frozen_config(
    run_dir: Path,
    cfg_path: Path,
    raw: Dict[str, Any],
    reported: Dict[str, Any],
    label: str,
) -> Dict[str, Any]:
    man_p = run_dir / "run_manifest.json"
    assert man_p.exists(), f"{label}: missing run_manifest.json in {run_dir}"
    man = json.loads(man_p.read_text(encoding="utf-8"))
    spec = man["effectiveSpec"]
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    for fld in (
        "methodName",
        "protocolVersion",
        "K",
        "numSeedPairs",
        "baseSeedA",
        "baseSeedB",
        "seedStep",
        "pretrainEpisodes",
        "readaptEpisodes",
        "checkpoints",
        "extraControlCheckpoints",
        "decayFactor",
        "decayUntilEpisodes",
        "delayEpisodes",
        "arms",
        "directions",
        "rngTagPrefix",
    ):
        assert spec.get(fld) == cfg.get(fld), f"{label}: spec.{fld}={spec.get(fld)!r} != frozen config {cfg.get(fld)!r}"

    for tk, tv in cfg["trainer"].items():
        assert_close(f"{label}.trainer.{tk}", float(spec["trainer"][tk]), float(tv), tol=1e-12)

    assert reported.get("K") == cfg["K"], f"{label}: reported K mismatch"
    assert_close(f"{label}.noiseP", float(reported.get("noiseP", -1)), float(cfg["trainer"]["noiseP"]), tol=1e-12)
    assert reported.get("arms") == cfg["arms"], f"{label}: reported arms mismatch"
    assert reported.get("checkpoints") == cfg["checkpoints"], f"{label}: reported checkpoints mismatch"
    assert reported.get("nPairs") == cfg["numSeedPairs"], f"{label}: reported nPairs mismatch"

    exp_osm = float(cfg["decayFactor"]) ** (int(cfg["decayUntilEpisodes"]) // int(cfg["trainer"]["batchSize"]))
    assert reported.get("oneShotMultiplier") is not None, f"{label}: oneShotMultiplier must not be null!"
    assert_close(f"{label}.oneShotMultiplier", float(reported["oneShotMultiplier"]), exp_osm, tol=1e-12)

    # Verify exact expected seeds in raw records
    recs = sorted(raw["records"].values(), key=lambda r: r["pairIndex"])
    assert len(recs) == cfg["numSeedPairs"], f"{label}: record count mismatch"
    for i, r in enumerate(recs):
        assert r["pairIndex"] == i
        assert r["seedA"] == cfg["baseSeedA"] + i * cfg["seedStep"], f"{label} pair {i} seedA mismatch"
        assert r["seedB"] == cfg["baseSeedB"] + i * cfg["seedStep"], f"{label} pair {i} seedB mismatch"
        assert r["K"] == cfg["K"]
        assert r["rngTagPrefix"] == cfg["rngTagPrefix"]

    return spec


def verify_node_integrity(
    pt: Dict[str, Any],
    label: str,
    *,
    K: int,
    noise_p: float,
    noise_T: Optional[List[List[float]]],
    batch_size: int,
    baseline_window: int,
    is_swapped: bool,
    start_rto: Optional[Dict[str, float]] = None,
) -> None:
    assert is_num(pt.get("analytical")) and -1e-12 <= float(pt["analytical"]) <= 1.0 + 1e-12, f"{label}: bad analytical"
    assert isinstance(pt.get("rngState"), int) and not isinstance(pt.get("rngState"), bool) and 0 <= pt["rngState"] <= 0xFFFFFFFF, f"{label}: bad rngState"
    exp_bl = min(baseline_window, int(pt["effectiveEpisodes"]) // batch_size)
    assert pt.get("baselineLen") == exp_bl, f"{label}: baselineLen={pt.get('baselineLen')} != {exp_bl}"

    usage = pt.get("symbolUsage")
    assert isinstance(usage, list) and len(usage) == K, f"{label}: symbolUsage len mismatch"
    for ui, u in enumerate(usage):
        assert is_num(u) and -1e-12 <= float(u) <= 1.0 + 1e-12, f"{label}: symbolUsage[{ui}]={u!r} out of [0,1]"
    assert abs(sum(float(u) for u in usage) - 1.0) <= 1e-4, f"{label}: symbolUsage sum != 1"
    act_s = pt.get("activeSymbols")
    assert isinstance(act_s, int) and not isinstance(act_s, bool)
    lo = sum(1 for u in usage if float(u) > 0.02 + 1e-6)
    hi = sum(1 for u in usage if float(u) >= 0.02 - 1e-6)
    assert lo <= act_s <= hi, f"{label}: activeSymbols={act_s} not in [{lo},{hi}]"

    gs = pt.get("greedySenderMap")
    gr = pt.get("greedyReceiverMap")
    assert isinstance(gs, list) and len(gs) == 8 and all(isinstance(v, int) and not isinstance(v, bool) and 0 <= v < K for v in gs), f"{label}: bad greedySenderMap"
    assert isinstance(gr, list) and len(gr) == K and all(isinstance(v, int) and not isinstance(v, bool) and 0 <= v < 8 for v in gr), f"{label}: bad greedyReceiverMap"
    if noise_T is None:
        recomp_g = sum(1 for t in range(8) if gr[gs[t]] == t) / 8.0
    else:
        recomp_g = sum(noise_T[gs[t]][m2] for t in range(8) for m2 in range(K) if gr[m2] == t) / 8.0
    assert_close(f"{label}.greedy", float(pt["greedy"]), recomp_g, tol=1e-6)

    for nn in ("logitL2Norm", "rewardGradNorm", "entropyGradNorm", "decayDeltaNorm", "policyStepNorm"):
        assert is_num(pt.get(nn)) and float(pt[nn]) >= 0.0, f"{label}: bad {nn}={pt.get(nn)!r}"

    if is_swapped:
        rto = pt.get("returnToOriginal")
        assert isinstance(rto, dict), f"{label}: missing returnToOriginal"
        sb = float(rto["senderBack"])
        rb = float(rto["receiverBack"])
        mr = float(rto["meanRetention"])
        assert 0.0 - 1e-9 <= sb <= 1.0 + 1e-9 and 0.0 - 1e-9 <= rb <= 1.0 + 1e-9
        assert_close(f"{label}.rto.mean", mr, 0.5 * (sb + rb), tol=1e-6)
        ref_s0 = start_rto["senderBack"] if start_rto is not None else sb
        ref_r0 = start_rto["receiverBack"] if start_rto is not None else rb
        ref_m0 = start_rto["meanRetention"] if start_rto is not None else mr
        assert_close(f"{label}.rto.senderLoss", float(rto["senderLoss"]), ref_s0 - sb, tol=2e-6)
        assert_close(f"{label}.rto.receiverLoss", float(rto["receiverLoss"]), ref_r0 - rb, tol=2e-6)
        assert_close(f"{label}.rto.lossFromStart", float(rto["lossFromStart"]), ref_m0 - mr, tol=2e-6)


def verify_mechanisms_run_against_summary(
    run_dir: Path,
    cfg_path: Path,
    reported: Dict[str, Any],
    *,
    label: str,
    csv_path: Path | None = None,
) -> Dict[str, Any]:
    run_path = run_dir / "results.json"
    assert run_path.exists(), f"{label}: missing {run_path}"
    raw = json.loads(run_path.read_text(encoding="utf-8"))
    spec = verify_slot_matches_frozen_config(run_dir, cfg_path, raw, reported, label)
    recs = sorted(raw["records"].values(), key=lambda r: r["pairIndex"])
    n_pairs = len(recs)
    arms = recs[0]["arms"]
    cps = recs[0]["checkpoints"]
    K = int(spec["K"])
    noise_p = float(spec["trainer"]["noiseP"])
    noise_T = slp.build_noise_matrix(K, noise_p) if noise_p > 0.0 else None
    bsz = int(spec["trainer"]["batchSize"])
    bw = int(spec["trainer"]["baselineWindow"])

    # Full node-level integrity across all pairs x directions x arms x checkpoints + postShrink + extraCheckpoints
    for r in recs:
        for d in ("AB", "BA"):
            dd = r["directions"][d]
            for arm in arms:
                is_sw = arm in ("A", "B", "E")
                aobj = dd["arms"][arm]
                start_rto = aobj["checkpoints"][0].get("returnToOriginal") if is_sw else None
                for ci, pt in enumerate(aobj["checkpoints"]):
                    verify_node_integrity(
                        pt, f"{label}.p{r['pairIndex']}.{d}.{arm}[{ci}]",
                        K=K, noise_p=noise_p, noise_T=noise_T, batch_size=bsz, baseline_window=bw,
                        is_swapped=is_sw, start_rto=start_rto,
                    )
                if arm in ("E", "F"):
                    ps = aobj.get("postShrinkBeforeLearning")
                    assert isinstance(ps, dict), f"{label}.p{r['pairIndex']}.{d}.{arm} missing postShrinkBeforeLearning"
                    verify_node_integrity(
                        ps, f"{label}.p{r['pairIndex']}.{d}.{arm}.postShrink",
                        K=K, noise_p=noise_p, noise_T=noise_T, batch_size=bsz, baseline_window=bw,
                        is_swapped=(arm == "E"), start_rto=start_rto,
                    )
                for ex in aobj.get("extraCheckpoints", []):
                    verify_node_integrity(
                        ex, f"{label}.p{r['pairIndex']}.{d}.{arm}.extra({ex.get('episodes')})",
                        K=K, noise_p=noise_p, noise_T=noise_T, batch_size=bsz, baseline_window=bw,
                        is_swapped=False,
                    )
            for ci in range(len(cps)):
                rng_set = {dd["arms"][a]["checkpoints"][ci]["rngState"] for a in arms}
                assert len(rng_set) == 1, f"{label}.p{r['pairIndex']}.{d}[{ci}] cross-arm rngState mismatch: {rng_set}"

    def arm_pair_vals(arm: str, ci: int) -> List[float]:
        return [
            0.5 * (
                r["directions"]["AB"]["arms"][arm]["checkpoints"][ci]["analytical"]
                + r["directions"]["BA"]["arms"][arm]["checkpoints"][ci]["analytical"]
            )
            for r in recs
        ]

    # 1. Every arm x every checkpoint
    for arm in arms:
        for ci, ep in enumerate(cps):
            st = indep_summarize(arm_pair_vals(arm, ci))
            rep = reported["byArm"][arm][ci]
            assert_close(f"{label}.byArm.{arm}[ep={ep}].mean", rep["mean"], st["mean"])
            assert_close(f"{label}.byArm.{arm}[ep={ep}].halfCi95", rep["halfCi95"], st["halfCi95"])

    # 2. All present contrasts
    contrast_defs = {
        "E_minus_B": ("E", "B"),
        "E_minus_A": ("E", "A"),
        "E_minus_C": ("E", "C"),
        "E_minus_F": ("E", "F"),
        "B_minus_A": ("B", "A"),
        "B_minus_C": ("B", "C"),
        "B_minus_D": ("B", "D"),
        "D_minus_C": ("D", "C"),
        "F_minus_C": ("F", "C"),
        "D_minus_G": ("D", "G"),
        "G2_minus_G": ("G2", "G"),
    }
    for cname, (hi, lo) in contrast_defs.items():
        if hi in arms and lo in arms:
            assert cname in reported["contrasts"], f"{label}: missing contrast {cname}"
            for ci, ep in enumerate(cps):
                diffs = [
                    0.5 * (
                        (r["directions"]["AB"]["arms"][hi]["checkpoints"][ci]["analytical"] - r["directions"]["AB"]["arms"][lo]["checkpoints"][ci]["analytical"])
                        + (r["directions"]["BA"]["arms"][hi]["checkpoints"][ci]["analytical"] - r["directions"]["BA"]["arms"][lo]["checkpoints"][ci]["analytical"])
                    )
                    for r in recs
                ]
                st = indep_summarize(diffs)
                rep = reported["contrasts"][cname][ci]
                assert_close(f"{label}.contrasts.{cname}[ep={ep}].mean", rep["mean"], st["mean"])
                assert_close(f"{label}.contrasts.{cname}[ep={ep}].halfCi95", rep["halfCi95"], st["halfCi95"])
                if "posCount" in rep:
                    assert rep["posCount"] == st["pos"] and rep["negCount"] == st["neg"] and rep["eqCount"] == st["eq"], (
                        f"{label}.contrasts.{cname}[ep={ep}] counts mismatch"
                    )

    if all(a in arms for a in ("A", "B", "C", "D")):
        for ci, ep in enumerate(cps):
            vals = [
                0.5 * (
                    ((r["directions"]["AB"]["arms"]["B"]["checkpoints"][ci]["analytical"] - r["directions"]["AB"]["arms"]["A"]["checkpoints"][ci]["analytical"])
                     - (r["directions"]["AB"]["arms"]["D"]["checkpoints"][ci]["analytical"] - r["directions"]["AB"]["arms"]["C"]["checkpoints"][ci]["analytical"]))
                    + ((r["directions"]["BA"]["arms"]["B"]["checkpoints"][ci]["analytical"] - r["directions"]["BA"]["arms"]["A"]["checkpoints"][ci]["analytical"])
                       - (r["directions"]["BA"]["arms"]["D"]["checkpoints"][ci]["analytical"] - r["directions"]["BA"]["arms"]["C"]["checkpoints"][ci]["analytical"]))
                )
                for r in recs
            ]
            st = indep_summarize(vals)
            rep = reported["contrasts"]["interaction_BD_AC"][ci]
            assert_close(f"{label}.interaction_BD_AC[ep={ep}].mean", rep["mean"], st["mean"])
            assert_close(f"{label}.interaction_BD_AC[ep={ep}].halfCi95", rep["halfCi95"], st["halfCi95"])

    # Primary endpoint E - B @ 5000 & practical +/-2 pp decision rule
    if "E" in arms and "B" in arms and 5000 in cps:
        i5k = cps.index(5000)
        eb5 = [
            0.5 * (
                (r["directions"]["AB"]["arms"]["E"]["checkpoints"][i5k]["analytical"] - r["directions"]["AB"]["arms"]["B"]["checkpoints"][i5k]["analytical"])
                + (r["directions"]["BA"]["arms"]["E"]["checkpoints"][i5k]["analytical"] - r["directions"]["BA"]["arms"]["B"]["checkpoints"][i5k]["analytical"])
            )
            for r in recs
        ]
        st_eb5 = indep_summarize(eb5)
        rep_eb5 = reported["primaryDiffEB5000"]
        assert_close(f"{label}.primaryDiffEB5000.mean", rep_eb5["mean"], st_eb5["mean"])
        assert_close(f"{label}.primaryDiffEB5000.ci95Low", rep_eb5["ci95Low"], st_eb5["ci95Low"])
        assert_close(f"{label}.primaryDiffEB5000.ci95High", rep_eb5["ci95High"], st_eb5["ci95High"])
        exp_verdict = (
            "CLEAR_IMPROVEMENT"
            if st_eb5["ci95Low"] > 0.02
            else (
                "CLEAR_REGRESSION"
                if st_eb5["ci95High"] < -0.02
                else (
                    "WITHIN_PRACTICAL_BOUND"
                    if (st_eb5["ci95Low"] >= -0.02 and st_eb5["ci95High"] <= 0.02)
                    else "UNCERTAIN"
                )
            )
        )
        assert reported["primaryPracticalVerdict"] == exp_verdict, (
            f"{label}: primaryPracticalVerdict expected {exp_verdict}, got {reported['primaryPracticalVerdict']}"
        )

    # Return-to-original-partner retention for swapped arms present
    sw_arms = [a for a in ("A", "B", "E") if a in arms]
    if sw_arms:
        for arm in sw_arms:
            for ci, ep in enumerate(cps):
                for fld in ("meanRetention", "senderBack", "receiverBack", "lossFromStart"):
                    vals = [
                        0.5 * (
                            r["directions"]["AB"]["arms"][arm]["checkpoints"][ci]["returnToOriginal"][fld]
                            + r["directions"]["BA"]["arms"][arm]["checkpoints"][ci]["returnToOriginal"][fld]
                        )
                        for r in recs
                    ]
                    st = indep_summarize(vals)
                    rep = reported["returnToOriginal"][arm][fld][ci]
                    assert_close(f"{label}.returnToOriginal.{arm}.{fld}[ep={ep}].mean", rep["mean"], st["mean"])

    # C_extra(3000) and G(5000) - C(3000)
    if "C" in arms and recs[0]["directions"]["AB"]["arms"]["C"].get("extraCheckpoints"):
        c3k = [
            0.5 * (
                [x for x in r["directions"]["AB"]["arms"]["C"]["extraCheckpoints"] if x["episodes"] == 3000][0]["analytical"]
                + [x for x in r["directions"]["BA"]["arms"]["C"]["extraCheckpoints"] if x["episodes"] == 3000][0]["analytical"]
            )
            for r in recs
        ]
        st_c3k = indep_summarize(c3k)
        assert_close(f"{label}.cExtra3000.mean", reported["cExtra3000"]["mean"], st_c3k["mean"])
        if "G" in arms and 5000 in cps:
            i5k = cps.index(5000)
            g5_c3 = [
                0.5 * (
                    (r["directions"]["AB"]["arms"]["G"]["checkpoints"][i5k]["analytical"]
                     - [x for x in r["directions"]["AB"]["arms"]["C"]["extraCheckpoints"] if x["episodes"] == 3000][0]["analytical"])
                    + (r["directions"]["BA"]["arms"]["G"]["checkpoints"][i5k]["analytical"]
                       - [x for x in r["directions"]["BA"]["arms"]["C"]["extraCheckpoints"] if x["episodes"] == 3000][0]["analytical"])
                )
                for r in recs
            ]
            st_gc = indep_summarize(g5_c3)
            assert_close(f"{label}.G5k_minus_C3k.mean", reported["G5k_minus_C3k"]["mean"], st_gc["mean"])

    # Correlation r(initialCross, B - D @ 1000)
    if "B" in arms and "D" in arms and 1000 in cps and "earlyReuseCorrelation" in reported:
        i1k = cps.index(1000)
        ic_pair = [0.5 * (r["pretrainCross"]["AB"] + r["pretrainCross"]["BA"]) for r in recs]
        bd_pair = [
            0.5 * (
                (r["directions"]["AB"]["arms"]["B"]["checkpoints"][i1k]["analytical"] - r["directions"]["AB"]["arms"]["D"]["checkpoints"][i1k]["analytical"])
                + (r["directions"]["BA"]["arms"]["B"]["checkpoints"][i1k]["analytical"] - r["directions"]["BA"]["arms"]["D"]["checkpoints"][i1k]["analytical"])
            )
            for r in recs
        ]
        assert_close(f"{label}.r_pair_BD_1k", reported["earlyReuseCorrelation"]["pairLevelR_BD_1k"], pearson_r(ic_pair, bd_pair), tol=1e-5)

    # Per-pair CSV cross-check (if provided)
    if csv_path is not None:
        assert csv_path.exists(), f"Missing CSV {csv_path}"
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == n_pairs, f"{csv_path}: expected {n_pairs} rows, got {len(rows)}"
        i5k = cps.index(5000)
        i15k = cps.index(15000)
        for row, r in zip(rows, recs):
            assert int(row["pairIndex"]) == r["pairIndex"]
            assert int(row["seedA"]) == r["seedA"] and int(row["seedB"]) == r["seedB"]
            for arm in arms:
                v5 = 0.5 * (r["directions"]["AB"]["arms"][arm]["checkpoints"][i5k]["analytical"] + r["directions"]["BA"]["arms"][arm]["checkpoints"][i5k]["analytical"])
                v15 = 0.5 * (r["directions"]["AB"]["arms"][arm]["checkpoints"][i15k]["analytical"] + r["directions"]["BA"]["arms"][arm]["checkpoints"][i15k]["analytical"])
                assert_close(f"CSV pair {r['pairIndex']} {arm}_5000", float(row[f"{arm}_5000"]), v5, tol=2e-6)
                assert_close(f"CSV pair {r['pairIndex']} {arm}_15000", float(row[f"{arm}_15000"]), v15, tol=2e-6)
            if "E" in arms and "B" in arms:
                eb5_r = 0.5 * (
                    (r["directions"]["AB"]["arms"]["E"]["checkpoints"][i5k]["analytical"] - r["directions"]["AB"]["arms"]["B"]["checkpoints"][i5k]["analytical"])
                    + (r["directions"]["BA"]["arms"]["E"]["checkpoints"][i5k]["analytical"] - r["directions"]["BA"]["arms"]["B"]["checkpoints"][i5k]["analytical"])
                )
                assert_close(f"CSV pair {r['pairIndex']} E_minus_B_5000", float(row["E_minus_B_5000"]), eb5_r, tol=2e-6)

    return raw


def verify_diag_entry(label: str, entry: Dict[str, Any]) -> None:
    assert isinstance(entry, dict) and isinstance(entry.get("nPairs"), int) and entry["nPairs"] >= 1, f"{label}: bad nPairs"
    for nf in ("exactRewardGradNorm", "sampledRewardGradNorm", "condNoiseRms", "shrinkDeltaNorm", "entropyGradNorm"):
        v = entry.get(nf)
        assert is_num(v) and float(v) >= 0.0, f"{label}.{nf} invalid: {v!r}"
    snr = entry.get("snr")
    assert snr is None or (is_num(snr) and float(snr) >= 0.0), f"{label}.snr invalid: {snr!r}"
    cos = entry.get("cosineSignalSampled")
    assert cos is None or (is_num(cos) and -1.0 - 1e-5 <= float(cos) <= 1.0 + 1e-5), f"{label}.cosine invalid: {cos!r}"
    for df in ("deltaJ_shrinkOnly", "deltaJ_rewardOnly", "deltaJ_entropyOnly", "deltaJ_gradCombined", "deltaJ_fullStep"):
        v = entry.get(df)
        assert v is None or (is_num(v) and abs(float(v)) <= 1.0 + 1e-5), f"{label}.{df} invalid: {v!r}"


def verify_diag_doc(doc: Dict[str, Any], raw_run: Dict[str, Any], *, kind: str, expected_arms: Sequence[str] = ()) -> None:
    exp_sha = canonical_content_sha256(raw_run)
    assert doc.get("sourceResultsContentSha256") == exp_sha, (
        f"diag({kind}) sourceResultsContentSha256 mismatch: {doc.get('sourceResultsContentSha256')!r} != {exp_sha!r}"
    )
    eps = doc.get("probeEpisodes")
    assert isinstance(eps, list) and len(eps) > 0
    if kind == "010":
        init_sc = doc["initialScratch40Dirs"]
        assert init_sc["count"] == 40
        assert is_num(init_sc["meanExactRewardGradNorm"]) and init_sc["meanExactRewardGradNorm"] > 0
        assert is_num(init_sc["meanCondNoiseRms"]) and init_sc["meanCondNoiseRms"] > 0
        for c in ("swapped_standard", "swapped_decay", "scratch_standard", "scratch_decay"):
            for ep in eps:
                verify_diag_entry(f"diag010.{c}.ep{ep}", doc["byConditionAndEpisode"][c][str(ep)])
    else:
        for a in expected_arms:
            assert a in doc["byArmAndEpisode"], f"diag({kind}) missing arm {a}"
        for a, ep_map in doc["byArmAndEpisode"].items():
            for ep in eps:
                verify_diag_entry(f"diag({kind}).{a}.ep{ep}", ep_map[str(ep)])
        assert "E" in doc["postShrinkPreLearning"]
        for a, entry in doc["postShrinkPreLearning"].items():
            verify_diag_entry(f"diag({kind}).postShrink.{a}", entry)


def independent_pair0_spot_replay(r10_raw: Dict[str, Any], r11_raw: Dict[str, Any]) -> None:
    """
    Deterministic from-seed ground-truth spot-replay (pair 0, ep=0..200) for runs/010 and runs/011:
    catches plausible in-range numeric tampers (e.g. changing 010 ep=50 to 0.55) independently of any hash registry!
    """
    # 1. runs/010 pair 0 AB ep=0, 50, 200 across swapped_standard & swapped_decay
    rec10 = sorted(r10_raw["records"].values(), key=lambda r: r["pairIndex"])[0]
    cfg10 = slp.merge_config({**json.loads((ROOT / "configs/forgetting_factorial.json").read_text(encoding="utf-8"))["trainer"], "K": 8, "algoVersion": "py-ref-v1"})
    ta = slp.create_pair_state(rec10["seedA"], "A", cfg10)
    tb = slp.create_pair_state(rec10["seedB"], "B", cfg10)
    slp.train_pair_to_episodes(ta, rec10["pretrainEpisodes"], cfg10)
    slp.train_pair_to_episodes(tb, rec10["pretrainEpisodes"], cfg10)
    dd10 = rec10["directions"]["AB"]
    assert slp.policy_fingerprint(ta["sender"], tb["receiver"]) == dd10["swappedInitFingerprint"]
    for cond, dec in (("swapped_standard", 1.0), ("swapped_decay", 0.96)):
        st = slp.create_readapt_state(ta["sender"], tb["receiver"], dd10["dirSeed"], "AB", rng_tag=dd10["sharedRngTag"])
        for ci, target_ep in enumerate((0, 50, 200)):
            while st["episodes"] < target_ep:
                slp.train_batch_instrumented(st, cfg10, decay_factor=dec, decay_until=(2000 if dec < 1.0 else 0))
            acc = slp.compute_analytical_accuracy(slp.softmax_matrix(st["sender"]["logits"]), slp.softmax_matrix(st["receiver"]["logits"]), 0.0)
            assert_close(f"spot_replay_010_p0_AB_{cond}_ep{target_ep}", acc, float(dd10[cond][ci]["analytical"]), tol=1e-12)

    # 2. runs/011 pair 0 AB ep=0, postShrink, 50, 200 on Arm E
    rec11 = sorted(r11_raw["records"].values(), key=lambda r: r["pairIndex"])[0]
    cfg11 = slp.merge_config({**json.loads((ROOT / "configs/forgetting_mechanisms.json").read_text(encoding="utf-8"))["trainer"], "K": 8, "algoVersion": "py-ref-v1"})
    ta11 = slp.create_pair_state(rec11["seedA"], "A", cfg11)
    tb11 = slp.create_pair_state(rec11["seedB"], "B", cfg11)
    slp.train_pair_to_episodes(ta11, rec11["pretrainEpisodes"], cfg11)
    slp.train_pair_to_episodes(tb11, rec11["pretrainEpisodes"], cfg11)
    dd11 = rec11["directions"]["AB"]
    assert slp.policy_fingerprint(ta11["sender"], tb11["receiver"]) == dd11["swappedInitFingerprint"]
    st11 = slp.create_readapt_state(ta11["sender"], tb11["receiver"], dd11["dirSeed"], "AB", rng_tag=dd11["sharedRngTag"])
    mult = 0.96 ** 80
    for mat in (st11["sender"]["logits"], st11["receiver"]["logits"]):
        for row in mat:
            for j in range(len(row)):
                row[j] *= mult
    assert slp.policy_fingerprint(st11["sender"], st11["receiver"]) == dd11["arms"]["E"]["postShrinkBeforeLearning"]["postShrinkFingerprint"]
    for ci, target_ep in ((1, 50), (2, 200)):
        while st11["episodes"] < target_ep:
            slp.train_batch_instrumented(st11, cfg11, decay_factor=1.0, decay_until=0)
        acc = slp.compute_analytical_accuracy(slp.softmax_matrix(st11["sender"]["logits"]), slp.softmax_matrix(st11["receiver"]["logits"]), 0.0)
        assert_close(f"spot_replay_011_p0_AB_E_ep{target_ep}", acc, float(dd11["arms"]["E"]["checkpoints"][ci]["analytical"]), tol=1e-12)


def main() -> int:
    summary = json.loads((ROOT / "reports/summary.json").read_text(encoding="utf-8"))
    exp_js = parse_exp_js(ROOT / "data/experiment_data.js")
    assert summary == exp_js, "reports/summary.json != parsed data/experiment_data.js!"

    # 1. Require ALL 5 study slots (main 011 + 4 extensions 012..015) and bind each to its frozen config spec!
    assert "forgettingMechanisms" in summary, "summary.json missing forgettingMechanisms"
    ext_map = summary.get("forgettingExtensions")
    assert isinstance(ext_map, dict), "summary.json missing forgettingExtensions"
    for req_ext in ("g2Anneal", "replication", "k4Boundary", "noiseP02"):
        assert req_ext in ext_map and isinstance(ext_map[req_ext], dict), f"Missing required extension '{req_ext}' in summary.json!"

    loaded_raw: Dict[str, Tuple[Path, Dict[str, Any]]] = {}
    for slot_key, (cfg_rel, default_run_rel) in REQUIRED_MECHANISM_SLOTS.items():
        rep_obj = summary["forgettingMechanisms"] if slot_key == "forgettingMechanisms" else ext_map[slot_key]
        src_rel = rep_obj.get("sourceRun")
        assert isinstance(src_rel, str) and src_rel.strip(), f"{slot_key}: missing sourceRun"
        run_dir = (ROOT / src_rel) if not Path(src_rel).is_absolute() else Path(src_rel)
        raw = verify_mechanisms_run_against_summary(
            run_dir,
            ROOT / cfg_rel,
            rep_obj,
            label=f"{slot_key}({src_rel})",
            csv_path=(ROOT / "reports/forgetting_mechanisms_pairs.csv") if slot_key == "forgettingMechanisms" else None,
        )
        loaded_raw[slot_key] = (run_dir, raw)

    # 2. Cross-study independence across {011, 013, 014, 015} + 012/011 Arm-G parity
    seen_dirs: Dict[Path, str] = {}
    seen_hashes: Dict[str, str] = {}
    seen_seeds: Dict[Tuple[int, int], str] = {}
    seen_rng: Dict[int, str] = {}
    for sk in ("forgettingMechanisms", "replication", "k4Boundary", "noiseP02"):
        rdir, raw = loaded_raw[sk]
        rp = rdir.resolve()
        assert rp not in seen_dirs, f"Cross-study path collision: {sk} == {seen_dirs[rp]}"
        seen_dirs[rp] = sk
        ch = canonical_content_sha256(raw)
        assert ch not in seen_hashes, f"Cross-study content duplicate: {sk} == {seen_hashes[ch]}"
        seen_hashes[ch] = sk
        for rec in raw["records"].values():
            sp = (int(rec["seedA"]), int(rec["seedB"]))
            assert sp not in seen_seeds, f"Cross-study seed collision {sp}: {sk} vs {seen_seeds[sp]}"
            seen_seeds[sp] = sk
            for dd in rec["directions"].values():
                rs = int(dd["sharedInitialRngState"])
                assert rs not in seen_rng, f"Cross-study RNG collision {rs}: {sk} vs {seen_rng[rs]}"
                seen_rng[rs] = sk

    # Verify 012 Arm G matches 011 Arm G bit-for-bit across all 20 pairs x AB/BA x 8 checkpoints
    m011_by_i = {r["pairIndex"]: r for r in loaded_raw["forgettingMechanisms"][1]["records"].values()}
    m012_by_i = {r["pairIndex"]: r for r in loaded_raw["g2Anneal"][1]["records"].values()}
    for pi in range(20):
        for d in ("AB", "BA"):
            g11_c = m011_by_i[pi]["directions"][d]["arms"]["G"]["checkpoints"]
            g12_c = m012_by_i[pi]["directions"][d]["arms"]["G"]["checkpoints"]
            for ci, (a, b) in enumerate(zip(g11_c, g12_c)):
                assert abs(a["analytical"] - b["analytical"]) < 1e-12 and a["rngState"] == b["rngState"], (
                    f"012 vs 011 Arm G divergence at pair {pi} {d} cp {ci}"
                )

    # 3. Verify Q35 gradient diagnostics (010, 011, 015) bounds, content-hash binding, 010 tails, & summary match
    g10_path = ROOT / "reports/run010_gradient_and_tails.json"
    g11_path = ROOT / "reports/run011_gradient_diagnostics.json"
    g15_path = ROOT / "reports/run015_gradient_diagnostics.json"
    assert g10_path.exists() and g11_path.exists() and g15_path.exists(), "Missing Q35 gradient diagnostic JSON files"
    g10 = json.loads(g10_path.read_text(encoding="utf-8"))
    g11 = json.loads(g11_path.read_text(encoding="utf-8"))
    g15 = json.loads(g15_path.read_text(encoding="utf-8"))
    r10 = json.loads((ROOT / "runs/010/results.json").read_text(encoding="utf-8"))

    verify_diag_doc(g10, r10, kind="010")
    verify_diag_doc(g11, loaded_raw["forgettingMechanisms"][1], kind="011", expected_arms=("A", "B", "C", "D", "E", "F"))
    verify_diag_doc(g15, loaded_raw["noiseP02"][1], kind="015", expected_arms=("A", "B", "C", "D", "E"))

    assert abs(g10["initialScratch40Dirs"]["meanExactRewardGradNorm"] - 0.000556) < 2e-6
    assert abs(g10["initialScratch40Dirs"]["meanCondNoiseRms"] - 0.087496) < 2e-6

    r10_by_idx = {r["pairIndex"]: r for r in r10["records"].values()}
    non_std_tails = [tc for tc in g10["tailCases7of8"] if tc["condition"] != "swapped_standard"]
    assert len(non_std_tails) == 3, f"Expected 3 non-swapped_standard 7/8 tail cases in 010, got {len(non_std_tails)}"
    for tc in non_std_tails:
        raw_pt = r10_by_idx[tc["pairIndex"]]["directions"][tc["direction"]][tc["condition"]][-1]
        assert_close(f"010 tail pair={tc['pairIndex']} {tc['direction']} {tc['condition']}", tc["analyticalAccuracy"], raw_pt["analytical"], tol=2e-6)
        assert tc["greedyAccuracy"] == raw_pt["greedy"]

    assert "gradientDiagnostics" in summary, "summary.json missing gradientDiagnostics"
    assert summary["gradientDiagnostics"]["run010"]["initialScratch40Dirs"] == g10["initialScratch40Dirs"]
    assert summary["gradientDiagnostics"]["run011"] == g11
    assert summary["gradientDiagnostics"]["run015"] == g15

    # 4. Ground-truth deterministic pair-0 spot-replay for runs/010 & runs/011
    independent_pair0_spot_replay(r10, loaded_raw["forgettingMechanisms"][1])

    print(
        "[INDEPENDENT VERIFY Q34/Q35 v0.6.0] PASS — all 5 study slots (011-015) config-bound & cross-study disjoint, "
        "012/011 Arm-G bit-exact, full node/loss/oneShotMultiplier/CSV integrity, 010/011/015 gradient bounds & hash-bound, "
        "pair-0 from-seed spot-replay (010 & 011) exact, summary==experiment_data.js"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
