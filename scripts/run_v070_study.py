"""
SignalLab v0.7.0 Study Runner (Q50 Block I, Q51 Blocks II & III, Q53 Blocks V & VI, plus Isolated Pilot).

Design & Integrity Guarantees:
- Single thread, CPU only, bounded per-invocation wall-clock (--minutes) & optional --max-pairs.
- Atomic writes (manifest + config_used + initial empty results.json written BEFORE pair 0).
- Full record validation BEFORE skipping any existing pair on --resume (checks coreLfSha256, runnerLfSha256,
  config/planHash, bounds [0,1], zero-drift fingerprints, universal entropy-greedy mathematical bounds, and
  direction RNG parity across arms).
- Respects root STOP_REQUESTED before & after every pair without ever deleting it.
- Saves FULL float64 precision at every checkpoint (no 6-decimal rounding!) PLUS exact raw S/R logits at
  configured `saveLogitsAt` checkpoints (default [5000, 15000]) and frozen pre-swap originals per direction,
  enabling standalone external verification directly from raw logits and T(p).
- Supports all v0.7.0 arms: A, E, UL_S, UL_R, SH_S, SH_R, P35, P45, P50, P55, P60, P70, AS_35_65, AS_65_35,
  ANCH_005, ANCH_015, plus ANCH_000 (for pilot beta=0 exact equivalence proof against P50).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import signallab_py as slp
import run_validation as rv
from study_archive import read_resume

STOP_FILE = ROOT / "STOP_REQUESTED"
ONE_SHOT_FULL_ALPHA = 0.96 ** 80  # exact 80-batch decay equivalent (~0.03816793334918432)
RUNNER_SCHEMA = "signallab-v070-study-v1"


def lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    os.replace(tmp, path)


def atomic_write_pretty_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def get_v070_arm_spec(arm: str, anchor_until: int = 5000) -> Dict[str, Any]:
    """Return exact frozen specification for every v0.7.0 arm."""
    specs: Dict[str, Dict[str, Any]] = {
        "A":        {"alphaS": 1.0, "alphaR": 1.0, "updS": True,  "updR": True,  "anchorBeta": 0.0,   "anchorUntil": 0,            "extraFloats": 0},
        "E":        {"alphaS": ONE_SHOT_FULL_ALPHA, "alphaR": ONE_SHOT_FULL_ALPHA, "updS": True, "updR": True, "anchorBeta": 0.0, "anchorUntil": 0, "extraFloats": 0},
        "UL_S":     {"alphaS": ONE_SHOT_FULL_ALPHA, "alphaR": 1.0, "updS": True,  "updR": False, "anchorBeta": 0.0,   "anchorUntil": 0,            "extraFloats": 0},
        "UL_R":     {"alphaS": 1.0, "alphaR": ONE_SHOT_FULL_ALPHA, "updS": False, "updR": True,  "anchorBeta": 0.0,   "anchorUntil": 0,            "extraFloats": 0},
        "SH_S":     {"alphaS": ONE_SHOT_FULL_ALPHA, "alphaR": 1.0, "updS": True,  "updR": True,  "anchorBeta": 0.0,   "anchorUntil": 0,            "extraFloats": 0},
        "SH_R":     {"alphaS": 1.0, "alphaR": ONE_SHOT_FULL_ALPHA, "updS": True,  "updR": True,  "anchorBeta": 0.0,   "anchorUntil": 0,            "extraFloats": 0},
        "P35":      {"alphaS": 0.35, "alphaR": 0.35, "updS": True, "updR": True, "anchorBeta": 0.0, "anchorUntil": 0, "extraFloats": 0},
        "P45":      {"alphaS": 0.45, "alphaR": 0.45, "updS": True, "updR": True, "anchorBeta": 0.0, "anchorUntil": 0, "extraFloats": 0},
        "P50":      {"alphaS": 0.50, "alphaR": 0.50, "updS": True, "updR": True, "anchorBeta": 0.0, "anchorUntil": 0, "extraFloats": 0},
        "P55":      {"alphaS": 0.55, "alphaR": 0.55, "updS": True, "updR": True, "anchorBeta": 0.0, "anchorUntil": 0, "extraFloats": 0},
        "P60":      {"alphaS": 0.60, "alphaR": 0.60, "updS": True, "updR": True, "anchorBeta": 0.0, "anchorUntil": 0, "extraFloats": 0},
        "P70":      {"alphaS": 0.70, "alphaR": 0.70, "updS": True, "updR": True, "anchorBeta": 0.0, "anchorUntil": 0, "extraFloats": 0},
        "AS_35_65": {"alphaS": 0.35, "alphaR": 0.65, "updS": True, "updR": True, "anchorBeta": 0.0, "anchorUntil": 0, "extraFloats": 0},
        "AS_65_35": {"alphaS": 0.65, "alphaR": 0.35, "updS": True, "updR": True, "anchorBeta": 0.0, "anchorUntil": 0, "extraFloats": 0},
        "ANCH_000": {"alphaS": 0.50, "alphaR": 0.50, "updS": True, "updR": True, "anchorBeta": 0.0,   "anchorUntil": anchor_until, "extraFloats": 128},
        "ANCH_005": {"alphaS": 0.50, "alphaR": 0.50, "updS": True, "updR": True, "anchorBeta": 0.005, "anchorUntil": anchor_until, "extraFloats": 128},
        "ANCH_015": {"alphaS": 0.50, "alphaR": 0.50, "updS": True, "updR": True, "anchorBeta": 0.015, "anchorUntil": anchor_until, "extraFloats": 128},
    }
    if arm not in specs:
        raise ValueError(f"Unsupported v0.7.0 arm: {arm!r}")
    return dict(specs[arm])


def build_manifest(cfg_doc: Dict[str, Any], arms: List[str]) -> Dict[str, Any]:
    effective = {
        "studyId": cfg_doc["studyId"],
        "protocolVersion": cfg_doc["protocolVersion"],
        "algoVersion": cfg_doc["algoVersion"],
        "K": int(cfg_doc["K"]),
        "noiseP": float(cfg_doc["noiseP"]),
        "numSeedPairs": int(cfg_doc["numSeedPairs"]),
        "baseSeedA": int(cfg_doc["baseSeedA"]),
        "baseSeedB": int(cfg_doc["baseSeedB"]),
        "seedStep": int(cfg_doc["seedStep"]),
        "directions": list(cfg_doc["directions"]),
        "pretrainEpisodes": int(cfg_doc["pretrainEpisodes"]),
        "readaptEpisodes": int(cfg_doc["readaptEpisodes"]),
        "primaryCheckpoint": int(cfg_doc["primaryCheckpoint"]),
        "checkpoints": [int(c) for c in cfg_doc["checkpoints"]],
        "saveLogitsAt": [int(c) for c in cfg_doc.get("saveLogitsAt", [5000, 15000])],
        "arms": list(arms),
        "trainer": dict(cfg_doc["trainer"]),
    }
    bsz = int(effective["trainer"]["batchSize"])
    if effective["pretrainEpisodes"] % bsz != 0 or effective["readaptEpisodes"] % bsz != 0:
        raise ValueError("pretrainEpisodes and readaptEpisodes must be divisible by batchSize")
    for cp in effective["checkpoints"]:
        if cp < 0 or cp > effective["readaptEpisodes"] or cp % bsz != 0:
            raise ValueError(f"Checkpoint {cp} incompatible with batchSize={bsz}, readaptEpisodes={effective['readaptEpisodes']}")
    if effective["seedStep"] <= 0:
        raise ValueError("seedStep must be positive")
    plan_hash = rv.canonical_hash(effective)
    return {
        "schemaVersion": RUNNER_SCHEMA,
        "createdAt": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "studyId": effective["studyId"],
        "algoVersion": effective["algoVersion"],
        "planHash": plan_hash,
        "coreLfSha256": lf_sha256(ROOT / "scripts" / "signallab_py.py"),
        "runnerLfSha256": lf_sha256(Path(__file__).resolve()),
        "effectiveSpec": effective,
    }


def validate_v070_point(pt: Dict[str, Any], K: int, noise_p: float, ctx: str) -> None:
    for fld in ("analytical", "greedy"):
        v = float(pt[fld])
        if not math.isfinite(v) or v < -1e-12 or v > 1.0 + 1e-12:
            raise rv.RunValidationError(f"{ctx}.{fld} out of [0,1]: {v}")
    # Universal entropy-greedy mathematical bound (pure math, catches tampered analytical scores!)
    g_cnt = round(float(pt["greedyNoiseless"]) * 8.0)
    h_s = float(pt["entropyS"])
    h_r = float(pt["entropyR"])
    if g_cnt > 0:
        lb = (1.0 - noise_p) * (g_cnt / 8.0) * math.exp(-(8.0 * h_s + K * h_r) / float(g_cnt))
        if float(pt["analytical"]) < lb - 1e-6:
            raise rv.RunValidationError(f"{ctx}: analytical={pt['analytical']} violates entropy-greedy lower bound {lb}")
    ret = pt["returnToOriginal"]
    s_b = float(ret["senderBack"])
    r_b = float(ret["receiverBack"])
    m_b = float(ret["meanRetention"])
    w_b = float(ret["worstSide"])
    for nm, val in (("senderBack", s_b), ("receiverBack", r_b), ("meanRetention", m_b), ("worstSide", w_b)):
        if not math.isfinite(val) or val < -1e-12 or val > 1.0 + 1e-12:
            raise rv.RunValidationError(f"{ctx}.returnToOriginal.{nm} out of [0,1]: {val}")
    if abs(m_b - 0.5 * (s_b + r_b)) > 1e-9:
        raise rv.RunValidationError(f"{ctx}.meanRetention mismatch: {m_b} vs {0.5*(s_b+r_b)}")
    if abs(w_b - min(s_b, r_b)) > 1e-9:
        raise rv.RunValidationError(f"{ctx}.worstSide mismatch: {w_b} vs {min(s_b,r_b)}")


def validate_v070_run_dir(
    run_dir: Path,
    expected_manifest: Optional[Dict[str, Any]] = None,
    *,
    require_complete: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    mp = run_dir / "run_manifest.json"
    rp = run_dir / "results.json"
    if not mp.exists():
        raise rv.RunValidationError(f"Missing run_manifest.json in {run_dir}")
    if not rp.exists():
        raise rv.RunValidationError(f"Missing results.json alongside run_manifest.json in {run_dir}")
    try:
        manifest = json.loads(mp.read_text(encoding="utf-8"))
        store = json.loads(rp.read_text(encoding="utf-8"))
    except Exception as exc:
        raise rv.RunValidationError(f"Malformed JSON in {run_dir}: {exc}") from exc

    if manifest.get("schemaVersion") != RUNNER_SCHEMA:
        raise rv.RunValidationError(f"Unexpected schemaVersion {manifest.get('schemaVersion')!r}")
    if expected_manifest is not None:
        if manifest.get("planHash") != expected_manifest["planHash"]:
            raise rv.RunValidationError("Config/planHash mismatch on --resume!")
        if manifest.get("coreLfSha256") != expected_manifest["coreLfSha256"]:
            raise rv.RunValidationError("Training core signallab_py.py hash changed on --resume!")
        if manifest.get("runnerLfSha256") != expected_manifest["runnerLfSha256"]:
            raise rv.RunValidationError("Runner script hash changed on --resume!")
    spec = manifest["effectiveSpec"]
    K = int(spec["K"])
    noise_p = float(spec["noiseP"])
    arms = list(spec["arms"])
    cps = [int(c) for c in spec["checkpoints"]]
    save_logits_at = set(int(c) for c in spec["saveLogitsAt"])
    recs = store.get("records")
    if not isinstance(recs, dict):
        raise rv.RunValidationError("results.json missing records dict")
    if store.get("planHash") != manifest["planHash"]:
        raise rv.RunValidationError("results.json planHash disagrees with run_manifest.json")

    seen_pairs = set()
    for key, rec in recs.items():
        idx = int(rec["pairIndex"])
        exp_sa = int(spec["baseSeedA"]) + idx * int(spec["seedStep"])
        exp_sb = int(spec["baseSeedB"]) + idx * int(spec["seedStep"])
        if rec.get("seedA") != exp_sa or rec.get("seedB") != exp_sb:
            raise rv.RunValidationError(f"{key}: seed mismatch ({rec.get('seedA')}/{rec.get('seedB')} != {exp_sa}/{exp_sb})")
        if idx in seen_pairs:
            raise rv.RunValidationError(f"Duplicate pairIndex {idx}")
        seen_pairs.add(idx)
        for d in spec["directions"]:
            d_obj = rec["directions"][d]
            exp_dir_seed = (exp_sa * 31 + exp_sb) if d == "AB" else (exp_sb * 31 + exp_sa)
            if d_obj.get("dirSeed") != exp_dir_seed:
                raise rv.RunValidationError(f"{key}.{d}: dirSeed mismatch")
            # Cross-arm RNG alignment at every checkpoint
            rng_by_ep: Dict[int, set] = {ep: set() for ep in cps}
            for arm in arms:
                a_obj = d_obj["arms"][arm]
                a_spec = get_v070_arm_spec(arm)
                if not a_spec["updR"] and a_obj["finalReceiverFingerprint"] != d_obj["swappedInitReceiverFingerprint"]:
                    raise rv.RunValidationError(f"{key}.{d}.{arm}: frozen receiver drifted!")
                if not a_spec["updS"] and a_obj["finalSenderFingerprint"] != d_obj["swappedInitSenderFingerprint"]:
                    raise rv.RunValidationError(f"{key}.{d}.{arm}: frozen sender drifted!")
                pts = a_obj["checkpoints"]
                if [int(p["episodes"]) for p in pts] != cps:
                    raise rv.RunValidationError(f"{key}.{d}.{arm}: checkpoint episode list mismatch")
                for p in pts:
                    ep = int(p["episodes"])
                    validate_v070_point(p, K, noise_p, f"{key}.{d}.{arm}.ep{ep}")
                    rng_by_ep[ep].add(p["rngState"])
                    # If logits are stored at this ep, independently verify exact analytical accuracy!
                    if ep in save_logits_at:
                        s_log = a_obj["savedLogits"][str(ep)]["sender"]
                        r_log = a_obj["savedLogits"][str(ep)]["receiver"]
                        S_m = slp.softmax_matrix(s_log)
                        R_m = slp.softmax_matrix(r_log)
                        re_n = slp.compute_analytical_accuracy(S_m, R_m, noise_p)
                        if abs(re_n - float(p["analytical"])) > 1e-12:
                            raise rv.RunValidationError(f"{key}.{d}.{arm}.ep{ep}: saved logits disagree with analytical ({re_n} vs {p['analytical']})")
                if "postIntervention" in a_obj and a_obj["postIntervention"] is not None:
                    validate_v070_point(a_obj["postIntervention"], K, noise_p, f"{key}.{d}.{arm}.0+")
            for ep, states in rng_by_ep.items():
                if len(states) != 1:
                    raise rv.RunValidationError(f"{key}.{d}.ep{ep}: cross-arm RNG states diverged ({states})")

    if require_complete and len(seen_pairs) != int(spec["numSeedPairs"]):
        raise rv.RunValidationError(f"Incomplete run: {len(seen_pairs)}/{spec['numSeedPairs']} pairs")
    return manifest, store


def eval_point_full_precision(
    pair_state: Dict[str, Any],
    orig_s_init: Dict[str, Any],
    orig_r_init: Dict[str, Any],
    orig_s_partner_r: Dict[str, Any],
    orig_r_partner_s: Dict[str, Any],
    orig_s_acc0: float,
    orig_r_acc0: float,
    cfg: Dict[str, Any],
    ep_now: int,
    s_upd_cum: int,
    r_upd_cum: int,
) -> Dict[str, Any]:
    K = int(cfg["K"])
    noise_p = float(cfg["noiseP"])
    S_cur = slp.softmax_matrix(pair_state["sender"]["logits"])
    R_cur = slp.softmax_matrix(pair_state["receiver"]["logits"])
    S_o0 = slp.softmax_matrix(orig_s_init["logits"])
    R_o0 = slp.softmax_matrix(orig_r_init["logits"])
    R_partner = slp.softmax_matrix(orig_s_partner_r["logits"])
    S_partner = slp.softmax_matrix(orig_r_partner_s["logits"])

    analytic = slp.compute_analytical_accuracy(S_cur, R_cur, noise_p)
    greedy = slp.compute_greedy_accuracy(S_cur, R_cur, noise_p)
    greedy_noiseless = slp.compute_greedy_accuracy(S_cur, R_cur, 0.0)
    ent = slp.compute_policy_entropy_stats(S_cur, R_cur)

    sb = slp.compute_analytical_accuracy(S_cur, R_partner, noise_p)
    rb = slp.compute_analytical_accuracy(S_partner, R_cur, noise_p)
    sbg = slp.compute_greedy_accuracy(S_cur, R_partner, noise_p)
    rbg = slp.compute_greedy_accuracy(S_partner, R_cur, noise_p)
    m_ret = 0.5 * (sb + rb)
    w_ret = min(sb, rb)
    base_mean = 0.5 * (orig_s_acc0 + orig_r_acc0)

    s_map = [slp.argmax(S_cur[t]) for t in range(slp.NUM_OBJECTS)]
    r_map = [slp.argmax(R_cur[m]) for m in range(K)]
    s_same = sum(1 for t in range(slp.NUM_OBJECTS) if s_map[t] == slp.argmax(S_o0[t]))
    r_same = sum(1 for m in range(K) if r_map[m] == slp.argmax(R_o0[m]))

    return {
        "episodes": ep_now,
        "annealClockEp": pair_state["episodes"],
        "analytical": analytic,
        "greedy": greedy,
        "greedyNoiseless": greedy_noiseless,
        "entropyS": ent["senderEntropyNats"],
        "entropyR": ent["receiverEntropyNats"],
        "logitsNorm": slp.matrix_l2_norm(pair_state["sender"]["logits"], pair_state["receiver"]["logits"]),
        "greedySenderMap": s_map,
        "greedyReceiverMap": r_map,
        "rngState": pair_state["trainRng"].get_state(),
        "senderUpdatesCum": s_upd_cum,
        "receiverUpdatesCum": r_upd_cum,
        "returnToOriginal": {
            "senderBack": sb,
            "receiverBack": rb,
            "meanRetention": m_ret,
            "worstSide": w_ret,
            "senderLoss": orig_s_acc0 - sb,
            "receiverLoss": orig_r_acc0 - rb,
            "lossFromStart": base_mean - m_ret,
            "senderBackGreedy": sbg,
            "receiverBackGreedy": rbg,
            "meanRetentionGreedy": 0.5 * (sbg + rbg),
            "worstSideGreedy": min(sbg, rbg),
            "senderArgmaxPreserved": s_same / float(slp.NUM_OBJECTS),
            "receiverArgmaxPreserved": r_same / float(K),
        },
    }


def run_arm_direction(
    arm: str,
    s_init: Dict[str, Any],
    r_init: Dict[str, Any],
    r_partner: Dict[str, Any],
    s_partner: Dict[str, Any],
    s_acc0: float,
    r_acc0: float,
    dir_seed: int,
    direction: str,
    cfg: Dict[str, Any],
    target_ep: int,
    checkpoints: List[int],
    save_logits_at: set[int],
) -> Dict[str, Any]:
    spec = get_v070_arm_spec(arm)
    pair = slp.create_readapt_state(s_init, r_init, dir_seed, direction, rng_tag=f"v070-{direction}")
    init_s_fp = slp.single_policy_fingerprint(pair["sender"])
    init_r_fp = slp.single_policy_fingerprint(pair["receiver"])
    batch_size = int(cfg["batchSize"])

    cps = sorted(checkpoints)
    recorded: List[Dict[str, Any]] = []
    saved_logits: Dict[str, Any] = {}
    next_idx = 0
    ep_now = 0
    s_upd_cum = 0
    r_upd_cum = 0

    def record_if_due() -> None:
        nonlocal next_idx
        while next_idx < len(cps) and ep_now >= cps[next_idx]:
            if not spec["updR"]:
                assert slp.single_policy_fingerprint(pair["receiver"]) == init_r_fp
            if not spec["updS"]:
                assert slp.single_policy_fingerprint(pair["sender"]) == init_s_fp
            pt = eval_point_full_precision(
                pair, s_init, r_init, r_partner, s_partner, s_acc0, r_acc0, cfg, ep_now, s_upd_cum, r_upd_cum
            )
            recorded.append(pt)
            if ep_now in save_logits_at:
                saved_logits[str(ep_now)] = {
                    "sender": slp.clone_matrix(pair["sender"]["logits"]),
                    "receiver": slp.clone_matrix(pair["receiver"]["logits"]),
                }
            next_idx += 1

    # Record ep=0- BEFORE intervention
    record_if_due()

    # Apply one-shot intervention (ep=0+)
    alpha_s = float(spec["alphaS"])
    alpha_r = float(spec["alphaR"])
    if alpha_s != 1.0:
        for row in pair["sender"]["logits"]:
            for j in range(len(row)):
                row[j] *= alpha_s
    if alpha_r != 1.0:
        for row in pair["receiver"]["logits"]:
            for j in range(len(row)):
                row[j] *= alpha_r

    # Local self-anchor matrix stored ONLY after own post-shrink init (strictly local!)
    anchor_beta = float(spec["anchorBeta"])
    anchor_until = int(spec["anchorUntil"])
    anchor_s0 = slp.clone_matrix(pair["sender"]["logits"]) if anchor_beta > 0.0 else None
    anchor_r0 = slp.clone_matrix(pair["receiver"]["logits"]) if anchor_beta > 0.0 else None

    post_int_pt = eval_point_full_precision(
        pair, s_init, r_init, r_partner, s_partner, s_acc0, r_acc0, cfg, 0, 0, 0
    )

    while ep_now < target_ep:
        res = slp.train_batch_selective_instrumented(
            pair,
            cfg,
            decay_factor=1.0,
            decay_until=0,
            update_sender=spec["updS"],
            update_receiver=spec["updR"],
        )
        ep_now += batch_size
        s_upd_cum += int(res["senderParamsUpdated"])
        r_upd_cum += int(res["receiverParamsUpdated"])

        # Apply frozen local self-anchor pull strictly AFTER batch update when ep_now <= anchor_until
        if anchor_beta > 0.0 and ep_now <= anchor_until:
            one_m = 1.0 - anchor_beta
            if spec["updS"] and anchor_s0 is not None:
                s_log = pair["sender"]["logits"]
                for i in range(len(s_log)):
                    row = s_log[i]
                    a_row = anchor_s0[i]
                    for j in range(len(row)):
                        row[j] = one_m * row[j] + anchor_beta * a_row[j]
            if spec["updR"] and anchor_r0 is not None:
                r_log = pair["receiver"]["logits"]
                for i in range(len(r_log)):
                    row = r_log[i]
                    a_row = anchor_r0[i]
                    for j in range(len(row)):
                        row[j] = one_m * row[j] + anchor_beta * a_row[j]

        record_if_due()

    final_s_fp = slp.single_policy_fingerprint(pair["sender"])
    final_r_fp = slp.single_policy_fingerprint(pair["receiver"])
    if not spec["updR"]:
        assert final_r_fp == init_r_fp
    if not spec["updS"]:
        assert final_s_fp == init_s_fp

    return {
        "arm": arm,
        "alphaS": alpha_s,
        "alphaR": alpha_r,
        "updateSender": spec["updS"],
        "updateReceiver": spec["updR"],
        "anchorBeta": anchor_beta,
        "anchorUntil": anchor_until,
        "extraStorageFloats": spec["extraFloats"],
        "finalSenderFingerprint": final_s_fp,
        "finalReceiverFingerprint": final_r_fp,
        "postIntervention": post_int_pt,
        "checkpoints": recorded,
        "savedLogits": saved_logits,
    }


def run_chaos_checks(cfg_doc: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    cc = cfg_doc.get("chaosInvariantCheck")
    if not cc:
        return None
    results = []
    for K in cc["KList"]:
        p_chaos = (K - 1.0) / float(K)
        cfg = slp.merge_config({**cfg_doc["trainer"], "K": int(K), "noiseP": p_chaos, "algoVersion": cfg_doc["algoVersion"]})
        for i in range(int(cc["numSeedPairs"])):
            sA = int(cc["baseSeedA"]) + i * int(cc["seedStep"])
            sB = int(cc["baseSeedB"]) + i * int(cc["seedStep"])
            tA = slp.create_pair_state(sA, "A", cfg)
            tB = slp.create_pair_state(sB, "B", cfg)
            slp.train_pair_to_episodes(tA, int(cc["episodes"]), cfg)
            slp.train_pair_to_episodes(tB, int(cc["episodes"]), cfg)
            cross = slp.compute_cross_team_matrix(tA, tB, p_chaos)
            for key in ("AA", "BB", "AB", "BA"):
                assert abs(cross[key] - 0.125) < 1e-12, f"Chaos invariant failed K={K} {key}={cross[key]}"
            results.append({"K": K, "noiseP": p_chaos, "pairIndex": i, "seedA": sA, "seedB": sB, "cross": cross})
    return {"passed": True, "count": len(results), "cases": results}


def main() -> int:
    ap = argparse.ArgumentParser(description="SignalLab v0.7.0 Study Runner")
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--minutes", type=float, default=2.8)
    ap.add_argument("--max-pairs", type=int, default=0, help="Optional cap on newly run pairs this invocation (0=no cap)")
    ap.add_argument("--arms-override", default="", help="Optional comma-separated arms list (for locked Block V/VI or pilot)")
    args = ap.parse_args()

    cfg_path = Path(args.config)
    cfg_doc = json.loads(cfg_path.read_text(encoding="utf-8"))
    if args.arms_override.strip():
        arms = [a.strip() for a in args.arms_override.split(",") if a.strip()]
    elif "arms" in cfg_doc:
        arms = list(cfg_doc["arms"])
    else:
        arms = list(cfg_doc["baseArms"])

    manifest = build_manifest(cfg_doc, arms)
    run_dir = Path(args.run_dir)
    mp = run_dir / "run_manifest.json"
    rp = run_dir / "results.json"

    if run_dir.exists() and any(run_dir.iterdir()):
        if not args.resume:
            print(f"[ERROR] Run dir '{run_dir}' is non-empty; pass --resume or use a fresh directory.", file=sys.stderr)
            return 2
        try:
            store = read_resume(run_dir, manifest["planHash"], __file__)
            validate_v070_run_dir(run_dir, require_complete=False)
        except Exception as exc:
            print(f"[ERROR] Validation failed before --resume: {exc}", file=sys.stderr)
            return 2
    else:
        run_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_pretty_json(run_dir / "config_used.json", cfg_doc)
        atomic_write_pretty_json(mp, manifest)
        store = {
            "schemaVersion": RUNNER_SCHEMA,
            "studyId": manifest["studyId"],
            "algoVersion": manifest["algoVersion"],
            "planHash": manifest["planHash"],
            "createdAt": manifest["createdAt"],
            "updatedAt": manifest["createdAt"],
            "effectiveSpec": manifest["effectiveSpec"],
            "records": {},
        }
        atomic_write_json(rp, store)

    spec = manifest["effectiveSpec"]
    K = int(spec["K"])
    noise_p = float(spec["noiseP"])
    cfg = slp.merge_config({**spec["trainer"], "K": K, "noiseP": noise_p, "algoVersion": spec["algoVersion"]})
    cps = list(spec["checkpoints"])
    save_logits_at = set(spec["saveLogitsAt"])
    plan_short = manifest["planHash"][:12]

    deadline = time.monotonic() + max(0.2, args.minutes) * 60.0
    newly_run = 0
    skipped = 0

    for idx in range(int(spec["numSeedPairs"])):
        seed_a = int(spec["baseSeedA"]) + idx * int(spec["seedStep"])
        seed_b = int(spec["baseSeedB"]) + idx * int(spec["seedStep"])
        key = f"{spec['studyId']}|{spec['algoVersion']}|{plan_short}|K{K}|pair{idx:02d}|s{seed_a}_{seed_b}"
        if args.resume and key in store["records"]:
            skipped += 1
            continue
        if STOP_FILE.exists():
            print(f"[STOP] STOP_REQUESTED present. newly_run={newly_run}, skipped={skipped}, total={len(store['records'])}")
            return 0
        if args.max_pairs > 0 and newly_run >= args.max_pairs:
            print(f"[BATCH] Reached --max-pairs={args.max_pairs}. newly_run={newly_run}, skipped={skipped}, total={len(store['records'])}")
            return 0
        if time.monotonic() >= deadline:
            print(f"[STOP] Time budget reached ({args.minutes} min). newly_run={newly_run}, skipped={skipped}, total={len(store['records'])}")
            return 0

        t0 = time.perf_counter()
        team_a = slp.create_pair_state(seed_a, "A", cfg)
        team_b = slp.create_pair_state(seed_b, "B", cfg)
        slp.train_pair_to_episodes(team_a, int(spec["pretrainEpisodes"]), cfg)
        slp.train_pair_to_episodes(team_b, int(spec["pretrainEpisodes"]), cfg)
        pre_cross = slp.compute_cross_team_matrix(team_a, team_b, noise_p)

        S_A_mat = slp.softmax_matrix(team_a["sender"]["logits"])
        R_A_mat = slp.softmax_matrix(team_a["receiver"]["logits"])
        S_B_mat = slp.softmax_matrix(team_b["sender"]["logits"])
        R_B_mat = slp.softmax_matrix(team_b["receiver"]["logits"])
        pre_diag_a = slp.compute_protocol_diagnostics(S_A_mat, R_A_mat, noise_p)
        pre_diag_b = slp.compute_protocol_diagnostics(S_B_mat, R_B_mat, noise_p)

        dir_results: Dict[str, Any] = {}
        for d in spec["directions"]:
            if d == "AB":
                s_init, r_init = team_a["sender"], team_b["receiver"]
                r_partner, s_partner = team_a["receiver"], team_b["sender"]
                s_acc0, r_acc0 = pre_cross["AA"], pre_cross["BB"]
                dir_seed = seed_a * 31 + seed_b
            elif d == "BA":
                s_init, r_init = team_b["sender"], team_a["receiver"]
                r_partner, s_partner = team_b["receiver"], team_a["sender"]
                s_acc0, r_acc0 = pre_cross["BB"], pre_cross["AA"]
                dir_seed = seed_b * 31 + seed_a
            else:
                raise ValueError(f"Unsupported direction {d!r}")

            init_s_fp = slp.single_policy_fingerprint(s_init)
            init_r_fp = slp.single_policy_fingerprint(r_init)
            arm_res: Dict[str, Any] = {}
            for arm in arms:
                arm_res[arm] = run_arm_direction(
                    arm, s_init, r_init, r_partner, s_partner, s_acc0, r_acc0,
                    dir_seed, d, cfg, int(spec["readaptEpisodes"]), cps, save_logits_at,
                )
            dir_results[d] = {
                "dirSeed": dir_seed,
                "swappedInitSenderFingerprint": init_s_fp,
                "swappedInitReceiverFingerprint": init_r_fp,
                "frozenOrigSenderPartnerReceiverLogits": slp.clone_matrix(r_partner["logits"]),
                "frozenOrigReceiverPartnerSenderLogits": slp.clone_matrix(s_partner["logits"]),
                "swappedInitSenderLogits": slp.clone_matrix(s_init["logits"]),
                "swappedInitReceiverLogits": slp.clone_matrix(r_init["logits"]),
                "arms": arm_res,
            }

        # Verify originals bit-exact untouched
        assert slp.compute_cross_team_matrix(team_a, team_b, noise_p) == pre_cross
        elapsed = time.perf_counter() - t0
        store["records"][key] = {
            "studyId": spec["studyId"],
            "algoVersion": spec["algoVersion"],
            "K": K,
            "noiseP": noise_p,
            "pairIndex": idx,
            "seedA": seed_a,
            "seedB": seed_b,
            "arms": arms,
            "checkpoints": cps,
            "pretrainCross": pre_cross,
            "pretrainDiagnostics": {"A": pre_diag_a, "B": pre_diag_b},
            "directions": dir_results,
            "elapsedSeconds": round(elapsed, 4),
        }
        store["updatedAt"] = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
        atomic_write_json(rp, store)
        newly_run += 1

        # Quick compact log line @ primary checkpoint
        i5k = cps.index(int(spec["primaryCheckpoint"]))
        bits = []
        for a in [x for x in ("P50", "UL_S", "P70", "E") if x in arms]:
            n5 = 0.5 * sum(dir_results[d]["arms"][a]["checkpoints"][i5k]["analytical"] for d in spec["directions"])
            w5 = 0.5 * sum(dir_results[d]["arms"][a]["checkpoints"][i5k]["returnToOriginal"]["worstSide"] for d in spec["directions"])
            bits.append(f"{a}:{n5*100:.1f}/{w5*100:.1f}")
        print(f"[{spec['studyId']}] pair={idx:02d} ({seed_a}/{seed_b}) @5k N/W: {' | '.join(bits)} ({elapsed:.2f}s)")

        if STOP_FILE.exists():
            print(f"[STOP] STOP_REQUESTED detected after pair {idx}. newly_run={newly_run}, skipped={skipped}, total={len(store['records'])}")
            return 0

    # Optional chaos invariant check once all pairs complete
    if len(store["records"]) == int(spec["numSeedPairs"]) and cfg_doc.get("chaosInvariantCheck") and not store.get("chaosInvariantCheck"):
        store["chaosInvariantCheck"] = run_chaos_checks(cfg_doc)
        store["updatedAt"] = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
        atomic_write_json(rp, store)
        print(f"[{spec['studyId']}] Chaos invariant check PASS ({store['chaosInvariantCheck']['count']} cases == exact 12.50%)")

    # Self-validate final store
    validate_v070_run_dir(run_dir, require_complete=(len(store["records"]) == int(spec["numSeedPairs"])))
    print(f"[DONE] {spec['studyId']} run_dir={run_dir} | newly_run={newly_run}, skipped={skipped}, total={len(store['records'])}/{spec['numSeedPairs']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
