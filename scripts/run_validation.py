"""
SignalLab Unified Run, Resume, and Report Validation Module (v0.4.1 — Q21/Q22/Q23).

Single authoritative source of truth for:
- Normalized effective specifications & deterministic planHash calculation
- Expected condition/seed-pair plan generation & duplicate-sample detection
- Manifest, config_used, results top-level, record-key, and per-record structural validation
- Explicit read-only legacy validation for historical runs (runs/001..007)
- Mathematical consistency checks on redundant derived fields (main & forgetting)
- Portable LF-normalized SHA-256 alongside raw byte SHA-256
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import signallab_py as slp

RUN_MANIFEST_SCHEMA = "signallab.run.v2"
CONSISTENCY_TOL = 1e-9
ALLOWED_MODES = ("smoke", "ablation", "main", "population", "noise", "forgetting", "forgetting_factorial")
ALLOWED_DIRECTIONS = ("AB", "BA")
FACTORIAL_CONDITIONS = ("swapped_standard", "swapped_decay", "scratch_standard", "scratch_decay")


class RunValidationError(ValueError):
    """Raised when run identity, plan, records, or derived metrics fail validation."""


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def canonical_hash(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def lf_sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes().replace(b"\r\n", b"\n"))


def mode_to_experiment_type(mode: str) -> str:
    if mode in ("smoke", "main"):
        return "pair_swap"
    if mode == "ablation":
        return "ablation"
    if mode == "population":
        return "population"
    if mode == "noise":
        return "noise"
    if mode == "forgetting":
        return "forgetting"
    if mode == "forgetting_factorial":
        return "forgetting_factorial"
    raise RunValidationError(f"Unsupported mode: {mode!r}")


def normalize_trainer_spec(raw: Dict[str, Any], algo_version: str) -> Dict[str, Any]:
    if not isinstance(raw, dict):
        raise RunValidationError(f"trainer spec must be a JSON object; got {type(raw).__name__}")
    merged = slp.merge_config({**raw, "K": raw.get("K", 8), "algoVersion": algo_version})
    out = dict(merged)
    out.pop("K", None)
    return out


def validate_checkpoints_list(cps: Sequence[int], target_ep: int, label: str, allow_empty: bool = False) -> List[int]:
    arr = [int(x) for x in cps]
    if not arr:
        if allow_empty:
            return []
        raise RunValidationError(f"{label} must not be empty.")
    for i, v in enumerate(arr):
        if v < 0 or v > target_ep:
            raise RunValidationError(f"{label}[{i}]={v} out of range [0, {target_ep}].")
        if i > 0 and v <= arr[i - 1]:
            raise RunValidationError(f"{label} must be strictly ascending: {arr}")
    return arr


def validate_directions_list(raw_dirs: Sequence[str], require_both: bool = True) -> List[str]:
    if not isinstance(raw_dirs, list) or len(raw_dirs) == 0:
        raise RunValidationError(f"directions must be a non-empty list; got {raw_dirs!r}")
    dirs = [str(d) for d in raw_dirs]
    for d in dirs:
        if d not in ALLOWED_DIRECTIONS:
            raise RunValidationError(
                f"Invalid direction {d!r}; allowed directions are {ALLOWED_DIRECTIONS}. "
                f"Arbitrary non-AB strings are never treated as BA."
            )
    if len(set(dirs)) != len(dirs):
        raise RunValidationError(f"Duplicate directions in {dirs!r}")
    if require_both and set(dirs) != {"AB", "BA"}:
        raise RunValidationError(f"Paired forgetting directions must include both 'AB' and 'BA'; got {dirs!r}")
    return dirs


def build_run_manifest(mode: str, cfg_doc: Dict[str, Any], algo_version: str) -> Dict[str, Any]:
    if mode not in ALLOWED_MODES:
        raise RunValidationError(f"Unsupported mode: {mode!r}")
    if algo_version not in slp.SUPPORTED_ALGO_VERSIONS:
        raise RunValidationError(f"Unsupported algoVersion: {algo_version!r}")

    if mode in ("smoke", "main"):
        k_list = [int(k) for k in cfg_doc["KList"]]
        for k in k_list:
            if k not in (2, 4, 8):
                raise RunValidationError(f"Unsupported K={k} in KList")
        if len(set(k_list)) != len(k_list):
            raise RunValidationError(f"Duplicate K values in KList: {k_list}")
        n_pairs = int(cfg_doc["numSeedPairs"])
        if n_pairs <= 0:
            raise RunValidationError(f"numSeedPairs must be > 0; got {n_pairs}")
        seed_step = int(cfg_doc.get("seedStep", 10))
        if n_pairs > 1 and seed_step == 0:
            raise RunValidationError(
                f"Invalid seedStep=0 with numSeedPairs={n_pairs}: would duplicate identical seed pairs "
                f"within the same condition and inflate independent sample count n."
            )
        ep_team = int(cfg_doc["episodesPerTeam"])
        ra_ep = int(cfg_doc.get("readaptEpisodes", 0))
        train_cps = validate_checkpoints_list(cfg_doc.get("trainCheckpoints", []), ep_team, "trainCheckpoints", allow_empty=True)
        ra_cps = validate_checkpoints_list(cfg_doc.get("readaptCheckpoints", []), ra_ep, "readaptCheckpoints", allow_empty=(ra_ep == 0))
        effective_spec = {
            "methodName": str(cfg_doc["methodName"]),
            "KList": k_list,
            "numSeedPairs": n_pairs,
            "baseSeedA": int(cfg_doc.get("baseSeedA", 1001)),
            "baseSeedB": int(cfg_doc.get("baseSeedB", 2001)),
            "seedStep": seed_step,
            "episodesPerTeam": ep_team,
            "trainCheckpoints": train_cps,
            "readaptEpisodes": ra_ep,
            "readaptCheckpoints": ra_cps,
            "mcEvalEpisodes": int(cfg_doc.get("mcEvalEpisodes", 2000)),
            "trainer": normalize_trainer_spec(cfg_doc["trainer"], algo_version),
        }
        expected_count = len(k_list) * n_pairs
    elif mode == "ablation":
        k_list = [int(k) for k in cfg_doc["KList"]]
        if len(set(k_list)) != len(k_list):
            raise RunValidationError(f"Duplicate K values in KList: {k_list}")
        n_pairs = int(cfg_doc["numSeedPairs"])
        if n_pairs <= 0:
            raise RunValidationError(f"numSeedPairs must be > 0; got {n_pairs}")
        seed_step = int(cfg_doc.get("seedStep", 10))
        if n_pairs > 1 and seed_step == 0:
            raise RunValidationError(f"Invalid seedStep=0 with numSeedPairs={n_pairs}: duplicate seeds within condition.")
        ep_team = int(cfg_doc["episodesPerTeam"])
        train_cps = validate_checkpoints_list(cfg_doc.get("trainCheckpoints", []), ep_team, "trainCheckpoints", allow_empty=True)
        variants = [
            {
                "name": str(v["name"]),
                "trainer": normalize_trainer_spec(v["trainer"], algo_version),
            }
            for v in cfg_doc["variants"]
        ]
        v_names = [v["name"] for v in variants]
        if len(set(v_names)) != len(v_names):
            raise RunValidationError(f"Duplicate ablation variant names: {v_names}")
        effective_spec = {
            "KList": k_list,
            "numSeedPairs": n_pairs,
            "baseSeedA": int(cfg_doc.get("baseSeedA", 3001)),
            "baseSeedB": int(cfg_doc.get("baseSeedB", 4001)),
            "seedStep": seed_step,
            "episodesPerTeam": ep_team,
            "trainCheckpoints": train_cps,
            "mcEvalEpisodes": int(cfg_doc.get("mcEvalEpisodes", 1000)),
            "variants": variants,
        }
        expected_count = len(variants) * len(k_list) * n_pairs
    elif mode == "population":
        k_list = [int(k) for k in cfg_doc["KList"]]
        modes = [str(m) for m in cfg_doc.get("modes", ["fixed", "rotating"])]
        if len(set(modes)) != len(modes):
            raise RunValidationError(f"Duplicate population modes: {modes}")
        n_groups = int(cfg_doc["numGroups"])
        if n_groups <= 0:
            raise RunValidationError(f"numGroups must be > 0; got {n_groups}")
        effective_spec = {
            "methodName": str(cfg_doc.get("methodName", "population")),
            "KList": k_list,
            "modes": modes,
            "N": int(cfg_doc.get("N", 3)),
            "degree": int(cfg_doc.get("degree", 2)),
            "episodesPerAgent": int(cfg_doc["episodesPerAgent"]),
            "numGroups": n_groups,
            "baseSeed": int(cfg_doc.get("baseSeed", 5001)),
            "trainer": normalize_trainer_spec(cfg_doc["trainer"], algo_version),
        }
        expected_count = len(k_list) * len(modes) * n_groups
    elif mode == "noise":
        k_list = [int(k) for k in cfg_doc["KList"]]
        n_pairs = int(cfg_doc["numSeedPairs"])
        if n_pairs <= 0:
            raise RunValidationError(f"numSeedPairs must be > 0; got {n_pairs}")
        seed_step = int(cfg_doc.get("seedStep", 10))
        if n_pairs > 1 and seed_step == 0:
            raise RunValidationError(f"Invalid seedStep=0 with numSeedPairs={n_pairs}: duplicate seeds within condition.")
        effective_spec = {
            "methodName": str(cfg_doc.get("methodName", "noise")),
            "KList": k_list,
            "noiseLevels": [float(x) for x in cfg_doc["noiseLevels"]],
            "episodesPerTeam": int(cfg_doc["episodesPerTeam"]),
            "numSeedPairs": n_pairs,
            "baseSeedA": int(cfg_doc.get("baseSeedA", 7001)),
            "baseSeedB": int(cfg_doc.get("baseSeedB", 8001)),
            "seedStep": seed_step,
            "trainer": normalize_trainer_spec(cfg_doc["trainer"], algo_version),
        }
        expected_count = len(k_list) * n_pairs
    elif mode in ("forgetting", "forgetting_factorial"):
        n_pairs = int(cfg_doc["numSeedPairs"])
        if n_pairs <= 0:
            raise RunValidationError(f"numSeedPairs must be > 0; got {n_pairs}")
        seed_step = int(cfg_doc.get("seedStep", 10))
        if n_pairs > 1 and seed_step == 0:
            raise RunValidationError(f"Invalid seedStep=0 with numSeedPairs={n_pairs}: duplicate seeds within condition.")
        ra_ep = int(cfg_doc["readaptEpisodes"])
        cps = validate_checkpoints_list(cfg_doc["checkpoints"], ra_ep, "checkpoints", allow_empty=False)
        dirs = validate_directions_list(cfg_doc.get("directions", ["AB", "BA"]), require_both=True)
        effective_spec = {
            "methodName": str(cfg_doc.get("methodName", mode)),
            "K": int(cfg_doc.get("K", 8)),
            "numSeedPairs": n_pairs,
            "baseSeedA": int(cfg_doc["baseSeedA"]),
            "baseSeedB": int(cfg_doc["baseSeedB"]),
            "seedStep": seed_step,
            "pretrainEpisodes": int(cfg_doc["pretrainEpisodes"]),
            "readaptEpisodes": ra_ep,
            "checkpoints": cps,
            "decayFactor": float(cfg_doc["decayFactor"]),
            "decayUntilEpisodes": int(cfg_doc["decayUntilEpisodes"]),
            "directions": dirs,
            "trainer": normalize_trainer_spec(cfg_doc["trainer"], algo_version),
        }
        expected_count = n_pairs
    else:
        raise RunValidationError(f"Unhandled mode: {mode!r}")

    identity_core = {
        "mode": mode,
        "engine": "python",
        "algoVersion": algo_version,
        "seedDerivationRule": slp.SEED_DERIVATION_RULE,
        "effectiveSpec": effective_spec,
    }
    plan_hash = canonical_hash(identity_core)
    prov = slp.get_engine_provenance(algo_version)
    core_path = Path(slp.__file__).resolve()
    prov["coreLfSha256"] = lf_sha256_file(core_path)
    return {
        "schemaVersion": RUN_MANIFEST_SCHEMA,
        "createdAt": now_iso(),
        "mode": mode,
        "engine": "python",
        "algoVersion": algo_version,
        "seedDerivationRule": slp.SEED_DERIVATION_RULE,
        "provenance": prov,
        "planHash": plan_hash,
        "expectedRecordCount": expected_count,
        "effectiveSpec": effective_spec,
    }


def recompute_manifest_plan_hash(manifest: Dict[str, Any]) -> str:
    identity_core = {
        "mode": manifest.get("mode"),
        "engine": manifest.get("engine"),
        "algoVersion": manifest.get("algoVersion"),
        "seedDerivationRule": manifest.get("seedDerivationRule"),
        "effectiveSpec": manifest.get("effectiveSpec"),
    }
    return canonical_hash(identity_core)


def diff_dicts(old: Any, new: Any, prefix: str = "") -> List[str]:
    diffs: List[str] = []
    if type(old) is not type(new):
        diffs.append(f"{prefix or '<root>'}: {old!r} != {new!r}")
        return diffs
    if isinstance(old, dict):
        keys = sorted(set(old.keys()) | set(new.keys()))
        for k in keys:
            p = f"{prefix}.{k}" if prefix else k
            if k not in old:
                diffs.append(f"{p}: <missing> -> {new[k]!r}")
            elif k not in new:
                diffs.append(f"{p}: {old[k]!r} -> <missing>")
            else:
                diffs.extend(diff_dicts(old[k], new[k], p))
    elif old != new:
        diffs.append(f"{prefix or '<root>'}: {old!r} -> {new!r}")
    return diffs


def generate_expected_plan(manifest: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """
    Deterministically expand a manifest into every expected (key -> expected slot metadata).
    Also rejects any condition that would produce duplicate seed pairs.
    """
    mode = manifest["mode"]
    algo = manifest["algoVersion"]
    ph = manifest["planHash"][:12]
    spec = manifest["effectiveSpec"]
    slots: Dict[str, Dict[str, Any]] = {}
    seen_seeds_by_cond: Dict[Tuple[Any, ...], set] = {}

    def register(key: str, cond_key: Tuple[Any, ...], seed_tuple: Tuple[int, int], slot: Dict[str, Any]) -> None:
        s_set = seen_seeds_by_cond.setdefault(cond_key, set())
        if seed_tuple in s_set:
            raise RunValidationError(
                f"Duplicate seed pair {seed_tuple} within condition {cond_key} (record key {key!r})."
            )
        s_set.add(seed_tuple)
        if key in slots:
            raise RunValidationError(f"Duplicate expected record key {key!r}")
        slots[key] = slot

    if mode in ("smoke", "main"):
        m_name = spec["methodName"]
        for K in spec["KList"]:
            for idx in range(spec["numSeedPairs"]):
                sA = spec["baseSeedA"] + idx * spec["seedStep"]
                sB = spec["baseSeedB"] + idx * spec["seedStep"]
                key = f"{mode}|{m_name}|{algo}|{ph}|K{K}|pair{idx}|s{sA}_{sB}"
                register(
                    key,
                    (K, m_name),
                    (sA, sB),
                    {
                        "experiment": "pair_swap",
                        "K": K,
                        "method": m_name,
                        "pairIndex": idx,
                        "seedA": sA,
                        "seedB": sB,
                        "episodesPerTeam": spec["episodesPerTeam"],
                        "mcEvalEpisodes": spec["mcEvalEpisodes"],
                        "trainCheckpoints": spec["trainCheckpoints"],
                        "readaptEpisodes": spec["readaptEpisodes"],
                        "readaptCheckpoints": spec["readaptCheckpoints"],
                    },
                )
    elif mode == "ablation":
        for var in spec["variants"]:
            v_name = var["name"]
            for K in spec["KList"]:
                for idx in range(spec["numSeedPairs"]):
                    sA = spec["baseSeedA"] + idx * spec["seedStep"]
                    sB = spec["baseSeedB"] + idx * spec["seedStep"]
                    key = f"ablation|{v_name}|{algo}|{ph}|K{K}|pair{idx}|s{sA}_{sB}"
                    register(
                        key,
                        (K, v_name),
                        (sA, sB),
                        {
                            "experiment": "ablation",
                            "K": K,
                            "method": v_name,
                            "pairIndex": idx,
                            "seedA": sA,
                            "seedB": sB,
                            "episodesPerTeam": spec["episodesPerTeam"],
                            "mcEvalEpisodes": spec["mcEvalEpisodes"],
                            "trainCheckpoints": spec["trainCheckpoints"],
                        },
                    )
    elif mode == "population":
        for K in spec["KList"]:
            for p_mode in spec["modes"]:
                for g in range(spec["numGroups"]):
                    s1 = spec["baseSeed"] + g * 100 + 1
                    s2 = spec["baseSeed"] + g * 100 + 2
                    key = f"population|{p_mode}|{algo}|{ph}|K{K}|group{g}|s{s1}_{s2}"
                    register(
                        key,
                        (K, p_mode),
                        (s1, s2),
                        {
                            "experiment": "population",
                            "K": K,
                            "method": spec["methodName"],
                            "mode": p_mode,
                            "groupIndex": g,
                            "seedPop1": s1,
                            "seedPop2": s2,
                            "episodesPerAgent": spec["episodesPerAgent"],
                            "N": spec["N"],
                        },
                    )
    elif mode == "noise":
        for K in spec["KList"]:
            chaos_p = (K - 1) / K
            levels = sorted(set(list(spec["noiseLevels"]) + [chaos_p]))
            for idx in range(spec["numSeedPairs"]):
                sA = spec["baseSeedA"] + idx * spec["seedStep"]
                sB = spec["baseSeedB"] + idx * spec["seedStep"]
                key = f"noise|{algo}|{ph}|K{K}|pair{idx}|s{sA}_{sB}"
                register(
                    key,
                    (K, spec["methodName"]),
                    (sA, sB),
                    {
                        "experiment": "noise",
                        "K": K,
                        "method": spec["methodName"],
                        "pairIndex": idx,
                        "seedA": sA,
                        "seedB": sB,
                        "episodesPerTeam": spec["episodesPerTeam"],
                        "levels": levels,
                    },
                )
    elif mode in ("forgetting", "forgetting_factorial"):
        K = spec["K"]
        m_name = spec["methodName"]
        for idx in range(spec["numSeedPairs"]):
            sA = spec["baseSeedA"] + idx * spec["seedStep"]
            sB = spec["baseSeedB"] + idx * spec["seedStep"]
            key = f"{mode}|{m_name}|{algo}|{ph}|K{K}|pair{idx}|s{sA}_{sB}"
            register(
                key,
                (K, m_name),
                (sA, sB),
                {
                    "experiment": mode,
                    "K": K,
                    "method": m_name,
                    "pairIndex": idx,
                    "seedA": sA,
                    "seedB": sB,
                    "pretrainEpisodes": spec["pretrainEpisodes"],
                    "readaptEpisodes": spec["readaptEpisodes"],
                    "checkpoints": spec["checkpoints"],
                    "decayFactor": spec["decayFactor"],
                    "decayUntilEpisodes": spec["decayUntilEpisodes"],
                    "directions": spec["directions"],
                },
            )
    else:
        raise RunValidationError(f"Unsupported mode in manifest: {mode!r}")

    return slots


def _assert_close(rec_id: str, field: str, actual: Any, expected: float, tol: float = CONSISTENCY_TOL) -> None:
    if not isinstance(actual, (int, float)) or not math.isfinite(float(actual)):
        raise RunValidationError(f"Record {rec_id}: field '{field}' must be finite number, got {actual!r}")
    if abs(float(actual) - expected) > tol:
        raise RunValidationError(
            f"Record {rec_id}: inconsistent redundant field '{field}': "
            f"stored={float(actual):.12g}, recomputed={expected:.12g} (diff={abs(float(actual)-expected):.3e} > tol={tol:.1e})"
        )


def validate_pair_swap_math(rec_id: str, rec: Dict[str, Any]) -> None:
    cross = rec.get("cross")
    if not isinstance(cross, dict):
        raise RunValidationError(f"Record {rec_id}: missing 'cross' object")
    for k in ("AA", "BB", "AB", "BA"):
        v = cross.get(k)
        if not isinstance(v, (int, float)) or not math.isfinite(float(v)) or v < -1e-12 or v > 1.0 + 1e-12:
            raise RunValidationError(f"Record {rec_id}: invalid cross.{k}={v!r}")
    exp_own = 0.5 * (float(cross["AA"]) + float(cross["BB"]))
    exp_cross = 0.5 * (float(cross["AB"]) + float(cross["BA"]))
    exp_drop = exp_own - exp_cross
    _assert_close(rec_id, "cross.ownMean", cross.get("ownMean"), exp_own)
    _assert_close(rec_id, "cross.crossMean", cross.get("crossMean"), exp_cross)
    _assert_close(rec_id, "cross.swapDrop", cross.get("swapDrop"), exp_drop)


def validate_forgetting_record_and_recompute(
    rec_id: str,
    rec: Dict[str, Any],
    expected_cps: Optional[List[int]] = None,
    expected_dirs: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Validate a Q19 forgetting record strictly from raw AB/BA directions,
    recompute pairMean/diff5000/diff15000, and fail if ANY stored redundant field
    diverges beyond CONSISTENCY_TOL.
    """
    cps = rec.get("checkpoints")
    if not isinstance(cps, list) or len(cps) == 0:
        raise RunValidationError(f"Record {rec_id}: missing or empty checkpoints")
    cps_int = validate_checkpoints_list(cps, int(rec.get("readaptEpisodes", cps[-1])), f"Record {rec_id}.checkpoints")
    if expected_cps is not None and cps_int != expected_cps:
        raise RunValidationError(f"Record {rec_id}: field 'checkpoints' expected {expected_cps}, got {cps_int}")
    if 5000 not in cps_int or 15000 not in cps_int:
        raise RunValidationError(f"Record {rec_id}: checkpoints must include 5000 and 15000; got {cps_int}")

    req_dirs = expected_dirs if expected_dirs is not None else ["AB", "BA"]
    validate_directions_list(req_dirs, require_both=True)
    directions = rec.get("directions")
    if not isinstance(directions, dict):
        raise RunValidationError(f"Record {rec_id}: missing 'directions' dict")
    actual_dir_keys = sorted(directions.keys())
    if set(actual_dir_keys) != set(req_dirs):
        raise RunValidationError(
            f"Record {rec_id}: field 'directions' keys expected {sorted(req_dirs)}, got {actual_dir_keys}. "
            f"Missing or unknown direction keys are rejected."
        )

    raw_std: Dict[str, List[float]] = {}
    raw_dec: Dict[str, List[float]] = {}
    for d in req_dirs:
        d_obj = directions[d]
        if not isinstance(d_obj, dict):
            raise RunValidationError(f"Record {rec_id}: directions.{d} must be an object")
        for cond_name, target_map in (("standard", raw_std), ("decay", raw_dec)):
            arr = d_obj.get(cond_name)
            if not isinstance(arr, list) or len(arr) != len(cps_int):
                raise RunValidationError(
                    f"Record {rec_id}: directions.{d}.{cond_name} length expected {len(cps_int)}, got {len(arr) if isinstance(arr, list) else type(arr).__name__}"
                )
            vals = []
            for ci, ep in enumerate(cps_int):
                pt = arr[ci]
                if not isinstance(pt, dict) or pt.get("episodes") != ep:
                    raise RunValidationError(
                        f"Record {rec_id}: directions.{d}.{cond_name}[{ci}].episodes expected {ep}, got {pt.get('episodes') if isinstance(pt, dict) else pt!r}"
                    )
                val = pt.get("analytical")
                if not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                    raise RunValidationError(f"Record {rec_id}: invalid analytical at directions.{d}.{cond_name}[{ci}]={val!r}")
                vals.append(float(val))
            target_map[d] = vals

    # Validate scratch curve
    sc = rec.get("scratch")
    if not isinstance(sc, list) or len(sc) != len(cps_int):
        raise RunValidationError(f"Record {rec_id}: scratch curve length mismatch")
    sc_vals: List[float] = []
    for ci, ep in enumerate(cps_int):
        if not isinstance(sc[ci], dict) or sc[ci].get("episodes") != ep:
            raise RunValidationError(f"Record {rec_id}: scratch[{ci}].episodes expected {ep}, got {sc[ci]}")
        sc_vals.append(float(sc[ci]["analytical"]))

    # Validate pretrainCross redundant fields too
    pre_cross = rec.get("pretrainCross")
    if isinstance(pre_cross, dict):
        validate_pair_swap_math(f"{rec_id}.pretrainCross", {"cross": pre_cross})

    # Recompute authoritative per-checkpoint pairMean and diffs strictly from raw AB/BA
    recomp_std = [sum(raw_std[d][ci] for d in req_dirs) / len(req_dirs) for ci in range(len(cps_int))]
    recomp_dec = [sum(raw_dec[d][ci] for d in req_dirs) / len(req_dirs) for ci in range(len(cps_int))]
    recomp_diff = [recomp_dec[ci] - recomp_std[ci] for ci in range(len(cps_int))]

    # Cross-check stored redundant pairMean, diff5000, diff15000
    stored_pm = rec.get("pairMean")
    if isinstance(stored_pm, dict):
        for cname, recomp_arr in (("standard", recomp_std), ("decay", recomp_dec)):
            s_arr = stored_pm.get(cname)
            if not isinstance(s_arr, list) or len(s_arr) != len(cps_int):
                raise RunValidationError(f"Record {rec_id}: stored pairMean.{cname} length mismatch")
            for ci, ep in enumerate(cps_int):
                if s_arr[ci].get("episodes") != ep:
                    raise RunValidationError(f"Record {rec_id}: pairMean.{cname}[{ci}].episodes expected {ep}, got {s_arr[ci].get('episodes')}")
                _assert_close(rec_id, f"pairMean.{cname}[{ci}].analytical(ep={ep})", s_arr[ci].get("analytical"), recomp_arr[ci])

    i5k = cps_int.index(5000)
    i15k = cps_int.index(15000)
    if "diff5000" in rec:
        _assert_close(rec_id, "diff5000", rec["diff5000"], recomp_diff[i5k])
    if "diff15000" in rec:
        _assert_close(rec_id, "diff15000", rec["diff15000"], recomp_diff[i15k])

    return {
        "checkpoints": cps_int,
        "abStd": raw_std["AB"],
        "abDec": raw_dec["AB"],
        "baStd": raw_std["BA"],
        "baDec": raw_dec["BA"],
        "pairStd": recomp_std,
        "pairDec": recomp_dec,
        "pairDiff": recomp_diff,
        "scratch": sc_vals,
        "diff5000": recomp_diff[i5k],
        "diff15000": recomp_diff[i15k],
    }


def validate_factorial_record_and_recompute(
    rec_id: str,
    rec: Dict[str, Any],
    expected_cps: Optional[List[int]] = None,
    expected_dirs: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Validate a Q27 2x2 factorial forgetting record strictly from raw AB/BA 4-condition arrays,
    recompute interaction diffs per direction then average within pair, and verify redundant stored fields.
    """
    cps = rec.get("checkpoints")
    if not isinstance(cps, list) or len(cps) == 0:
        raise RunValidationError(f"Record {rec_id}: missing checkpoints")
    cps_int = validate_checkpoints_list(cps, int(rec.get("readaptEpisodes", cps[-1])), f"Record {rec_id}.checkpoints")
    if expected_cps is not None and cps_int != expected_cps:
        raise RunValidationError(f"Record {rec_id}: checkpoints expected {expected_cps}, got {cps_int}")
    if 5000 not in cps_int or 15000 not in cps_int:
        raise RunValidationError(f"Record {rec_id}: checkpoints must include 5000 and 15000")

    req_dirs = expected_dirs if expected_dirs is not None else ["AB", "BA"]
    validate_directions_list(req_dirs, require_both=True)
    directions = rec.get("directions")
    if not isinstance(directions, dict) or set(directions.keys()) != set(req_dirs):
        raise RunValidationError(f"Record {rec_id}: directions expected {sorted(req_dirs)}, got {sorted(directions.keys()) if isinstance(directions, dict) else type(directions).__name__}")

    if isinstance(rec.get("pretrainCross"), dict):
        validate_pair_swap_math(f"{rec_id}.pretrainCross", {"cross": rec["pretrainCross"]})

    raw: Dict[str, Dict[str, List[float]]] = {c: {} for c in FACTORIAL_CONDITIONS}
    for d in req_dirs:
        d_obj = directions[d]
        if not isinstance(d_obj, dict):
            raise RunValidationError(f"Record {rec_id}: directions.{d} must be an object")
        for req_meta in ("sharedInitialRngState", "swappedInitFingerprint", "scratchInitFingerprint"):
            if req_meta not in d_obj or d_obj[req_meta] in (None, ""):
                raise RunValidationError(f"Record {rec_id}: directions.{d} missing required provenance field '{req_meta}'")
        if d_obj["swappedInitFingerprint"] == d_obj["scratchInitFingerprint"]:
            raise RunValidationError(f"Record {rec_id}: directions.{d} swappedInitFingerprint equals scratchInitFingerprint")
        for cond in FACTORIAL_CONDITIONS:
            arr = d_obj.get(cond)
            if not isinstance(arr, list) or len(arr) != len(cps_int):
                raise RunValidationError(f"Record {rec_id}: directions.{d}.{cond} length mismatch")
            vals = []
            for ci, ep in enumerate(cps_int):
                pt = arr[ci]
                if not isinstance(pt, dict) or pt.get("episodes") != ep:
                    raise RunValidationError(f"Record {rec_id}: directions.{d}.{cond}[{ci}].episodes expected {ep}")
                val = pt.get("analytical")
                if not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                    raise RunValidationError(f"Record {rec_id}: invalid analytical at directions.{d}.{cond}[{ci}]")
                vals.append(float(val))
            raw[cond][d] = vals

    # Per-direction effects, then average within pair
    pair_cond = {
        c: [sum(raw[c][d][ci] for d in req_dirs) / len(req_dirs) for ci in range(len(cps_int))]
        for c in FACTORIAL_CONDITIONS
    }
    swapped_effect_by_dir = {
        d: [raw["swapped_decay"][d][ci] - raw["swapped_standard"][d][ci] for ci in range(len(cps_int))]
        for d in req_dirs
    }
    scratch_effect_by_dir = {
        d: [raw["scratch_decay"][d][ci] - raw["scratch_standard"][d][ci] for ci in range(len(cps_int))]
        for d in req_dirs
    }
    inter_by_dir = {
        d: [swapped_effect_by_dir[d][ci] - scratch_effect_by_dir[d][ci] for ci in range(len(cps_int))]
        for d in req_dirs
    }
    pair_swapped_eff = [sum(swapped_effect_by_dir[d][ci] for d in req_dirs) / len(req_dirs) for ci in range(len(cps_int))]
    pair_scratch_eff = [sum(scratch_effect_by_dir[d][ci] for d in req_dirs) / len(req_dirs) for ci in range(len(cps_int))]
    pair_interaction = [sum(inter_by_dir[d][ci] for d in req_dirs) / len(req_dirs) for ci in range(len(cps_int))]

    i5k = cps_int.index(5000)
    i15k = cps_int.index(15000)
    if "interaction5000" in rec:
        _assert_close(rec_id, "interaction5000", rec["interaction5000"], pair_interaction[i5k])
    if "interaction15000" in rec:
        _assert_close(rec_id, "interaction15000", rec["interaction15000"], pair_interaction[i15k])

    return {
        "checkpoints": cps_int,
        "raw": raw,
        "pairCond": pair_cond,
        "swappedEffect": pair_swapped_eff,
        "scratchEffect": pair_scratch_eff,
        "interaction": pair_interaction,
        "interactionByDir": inter_by_dir,
        "interaction5000": pair_interaction[i5k],
        "interaction15000": pair_interaction[i15k],
    }


def _check_field(rec_key: str, field: str, actual: Any, expected: Any) -> None:
    if actual != expected:
        raise RunValidationError(
            f"Record '{rec_key}': field '{field}' mismatch: expected {expected!r}, got {actual!r}"
        )


def validate_manifested_run(
    run_dir: Path,
    *,
    expected_experiment: str,
    require_complete: bool,
    expected_manifest: Optional[Dict[str, Any]] = None,
    allow_multiple_methods: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    manifest_path = run_dir / "run_manifest.json"
    cfg_path = run_dir / "config_used.json"
    res_path = run_dir / "results.json"

    if not manifest_path.exists():
        raise RunValidationError(f"Missing run_manifest.json in '{run_dir}'")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # 1. Recompute planHash from manifest fields and verify self-consistency
    recomp_ph = recompute_manifest_plan_hash(manifest)
    if manifest.get("planHash") != recomp_ph:
        raise RunValidationError(
            f"Run '{run_dir}': run_manifest.json planHash tampered or corrupt: "
            f"stored={manifest.get('planHash')!r}, recomputed={recomp_ph!r}"
        )

    man_exp = mode_to_experiment_type(manifest["mode"])
    if man_exp != expected_experiment:
        raise RunValidationError(
            f"Run '{run_dir}': manifest mode '{manifest['mode']}' produces '{man_exp}', expected '{expected_experiment}'"
        )

    # 2. Compare against caller's expected_manifest if provided (--resume)
    if expected_manifest is not None and manifest.get("planHash") != expected_manifest["planHash"]:
        diffs = []
        for f in ("mode", "engine", "algoVersion", "seedDerivationRule"):
            if manifest.get(f) != expected_manifest.get(f):
                diffs.append(f"{f}: {manifest.get(f)!r} -> {expected_manifest.get(f)!r}")
        diffs.extend(diff_dicts(manifest.get("effectiveSpec", {}), expected_manifest["effectiveSpec"], "effectiveSpec"))
        raise RunValidationError(
            f"Run identity conflict in '{run_dir}' (existing planHash={manifest.get('planHash', '')[:16]} vs new={expected_manifest['planHash'][:16]}):\n  - "
            + "\n  - ".join(diffs[:12])
        )

    # 3. Verify config_used.json agrees with manifest (prevents silent drift between config_used and manifest!)
    if cfg_path.exists():
        cfg_doc = json.loads(cfg_path.read_text(encoding="utf-8"))
        if "_planHash" in cfg_doc and cfg_doc["_planHash"] != manifest["planHash"]:
            raise RunValidationError(
                f"Run '{run_dir}': config_used.json _planHash mismatch: expected {manifest['planHash']!r}, got {cfg_doc['_planHash']!r}"
            )
        rebuilt_from_cfg = build_run_manifest(manifest["mode"], cfg_doc, manifest["algoVersion"])
        if rebuilt_from_cfg["planHash"] != manifest["planHash"]:
            diffs = diff_dicts(manifest["effectiveSpec"], rebuilt_from_cfg["effectiveSpec"], "config_used")
            raise RunValidationError(
                f"Run '{run_dir}': config_used.json contradicts run_manifest.json:\n  - " + "\n  - ".join(diffs[:12])
            )

    # 4. Expand deterministic expected plan (also rejects duplicate seeds / seedStep=0)
    expected_slots = generate_expected_plan(manifest)
    if manifest.get("expectedRecordCount") != len(expected_slots):
        raise RunValidationError(
            f"Run '{run_dir}': manifest expectedRecordCount={manifest.get('expectedRecordCount')} != expanded plan size {len(expected_slots)}"
        )

    # 5. Load and validate results.json (may not exist yet on resume right after manifest creation)
    if not res_path.exists():
        if require_complete:
            raise RunValidationError(f"Missing results.json in '{run_dir}'")
        return manifest, {"records": {}}, {}

    data = json.loads(res_path.read_text(encoding="utf-8"))
    for top_field in ("mode", "engine", "algoVersion", "planHash"):
        if data.get(top_field) != manifest.get(top_field):
            raise RunValidationError(
                f"Run '{run_dir}': results.json top-level '{top_field}' mismatch: "
                f"expected {manifest.get(top_field)!r}, got {data.get(top_field)!r}"
            )

    records = data.get("records")
    if not isinstance(records, dict):
        raise RunValidationError(f"Run '{run_dir}': results.json 'records' must be a dict")
    if require_complete and len(records) == 0:
        raise RunValidationError(f"Run '{run_dir}': results.json has 0 records")

    # 6. Validate EVERY single stored record against expected_slots and check mathematical consistency
    seen_seeds_by_cond: Dict[Tuple[Any, ...], set] = {}
    methods_seen = set()

    for key, rec in records.items():
        if key not in expected_slots:
            raise RunValidationError(
                f"Run '{run_dir}': unexpected/foreign record key {key!r} not in expected plan ({len(expected_slots)} valid keys)."
            )
        slot = expected_slots[key]
        if not isinstance(rec, dict):
            raise RunValidationError(f"Run '{run_dir}': record {key!r} must be a JSON object")

        _check_field(key, "experiment", rec.get("experiment"), slot["experiment"])
        _check_field(key, "algoVersion", rec.get("algoVersion"), manifest["algoVersion"])
        _check_field(key, "K", rec.get("K"), slot["K"])
        _check_field(key, "method", rec.get("method"), slot["method"])
        methods_seen.add(rec["method"])

        exp_type = slot["experiment"]
        if exp_type in ("pair_swap", "ablation"):
            _check_field(key, "pairIndex", rec.get("pairIndex"), slot["pairIndex"])
            _check_field(key, "seedA", rec.get("seedA"), slot["seedA"])
            _check_field(key, "seedB", rec.get("seedB"), slot["seedB"])
            _check_field(key, "episodesPerTeam", rec.get("episodesPerTeam"), slot["episodesPerTeam"])
            seed_tuple = (rec["seedA"], rec["seedB"])
            cond_key = (rec["K"], rec["method"])
            # Check MC eval episodes if present
            if "mc" in rec and isinstance(rec["mc"], dict):
                for p_lbl in ("AA", "BB", "AB", "BA"):
                    if p_lbl in rec["mc"] and isinstance(rec["mc"][p_lbl], dict):
                        _check_field(key, f"mc.{p_lbl}.total", rec["mc"][p_lbl].get("total"), slot["mcEvalEpisodes"])
            # Check trainCheckpoints if present
            if slot.get("trainCheckpoints") and isinstance(rec.get("trainCurves"), dict):
                a_eps = [pt.get("episodes") for pt in rec["trainCurves"].get("A", [])]
                if a_eps != slot["trainCheckpoints"]:
                    raise RunValidationError(f"Record '{key}': trainCurves.A checkpoints expected {slot['trainCheckpoints']}, got {a_eps}")
            # Check readapt checkpoints if expected
            if slot.get("readaptEpisodes", 0) > 0:
                ra = rec.get("readapt")
                if not isinstance(ra, dict) or ra.get("checkpoints") != slot["readaptCheckpoints"]:
                    raise RunValidationError(f"Record '{key}': readapt.checkpoints expected {slot['readaptCheckpoints']}")
            validate_pair_swap_math(key, rec)

        elif exp_type == "population":
            _check_field(key, "mode", rec.get("mode"), slot["mode"])
            _check_field(key, "groupIndex", rec.get("groupIndex"), slot["groupIndex"])
            _check_field(key, "seedPop1", rec.get("seedPop1"), slot["seedPop1"])
            _check_field(key, "seedPop2", rec.get("seedPop2"), slot["seedPop2"])
            _check_field(key, "episodesPerAgent", rec.get("episodesPerAgent"), slot["episodesPerAgent"])
            _check_field(key, "N", rec.get("N"), slot["N"])
            seed_tuple = (rec["seedPop1"], rec["seedPop2"])
            cond_key = (rec["K"], rec["mode"])

        elif exp_type == "noise":
            _check_field(key, "pairIndex", rec.get("pairIndex"), slot["pairIndex"])
            _check_field(key, "seedA", rec.get("seedA"), slot["seedA"])
            _check_field(key, "seedB", rec.get("seedB"), slot["seedB"])
            _check_field(key, "episodesPerTeam", rec.get("episodesPerTeam"), slot["episodesPerTeam"])
            lvs = rec.get("levels")
            if not isinstance(lvs, list) or len(lvs) != len(slot["levels"]):
                raise RunValidationError(f"Record '{key}': levels length expected {len(slot['levels'])}")
            for li, exp_p in enumerate(slot["levels"]):
                if abs(float(lvs[li].get("noiseP", -1.0)) - exp_p) > 1e-9:
                    raise RunValidationError(f"Record '{key}': levels[{li}].noiseP expected {exp_p}, got {lvs[li].get('noiseP')}")
            seed_tuple = (rec["seedA"], rec["seedB"])
            cond_key = (rec["K"], rec["method"])

        elif exp_type == "forgetting":
            _check_field(key, "pairIndex", rec.get("pairIndex"), slot["pairIndex"])
            _check_field(key, "seedA", rec.get("seedA"), slot["seedA"])
            _check_field(key, "seedB", rec.get("seedB"), slot["seedB"])
            _check_field(key, "pretrainEpisodes", rec.get("pretrainEpisodes"), slot["pretrainEpisodes"])
            _check_field(key, "readaptEpisodes", rec.get("readaptEpisodes"), slot["readaptEpisodes"])
            _assert_close(key, "decayFactor", rec.get("decayFactor"), slot["decayFactor"])
            _check_field(key, "decayUntilEpisodes", rec.get("decayUntilEpisodes"), slot["decayUntilEpisodes"])
            validate_forgetting_record_and_recompute(
                key, rec, expected_cps=slot["checkpoints"], expected_dirs=slot["directions"]
            )
            seed_tuple = (rec["seedA"], rec["seedB"])
            cond_key = (rec["K"], rec["method"])

        elif exp_type == "forgetting_factorial":
            _check_field(key, "pairIndex", rec.get("pairIndex"), slot["pairIndex"])
            _check_field(key, "seedA", rec.get("seedA"), slot["seedA"])
            _check_field(key, "seedB", rec.get("seedB"), slot["seedB"])
            _check_field(key, "pretrainEpisodes", rec.get("pretrainEpisodes"), slot["pretrainEpisodes"])
            _check_field(key, "readaptEpisodes", rec.get("readaptEpisodes"), slot["readaptEpisodes"])
            _assert_close(key, "decayFactor", rec.get("decayFactor"), slot["decayFactor"])
            _check_field(key, "decayUntilEpisodes", rec.get("decayUntilEpisodes"), slot["decayUntilEpisodes"])
            validate_factorial_record_and_recompute(
                key, rec, expected_cps=slot["checkpoints"], expected_dirs=slot["directions"]
            )
            seed_tuple = (rec["seedA"], rec["seedB"])
            cond_key = (rec["K"], rec["method"])
        else:
            raise RunValidationError(f"Unhandled experiment type: {exp_type!r}")

        s_set = seen_seeds_by_cond.setdefault(cond_key, set())
        if seed_tuple in s_set:
            raise RunValidationError(f"Run '{run_dir}': duplicate seed pair {seed_tuple} in condition {cond_key} at record '{key}'")
        s_set.add(seed_tuple)

    if not allow_multiple_methods and len(methods_seen) > 1:
        raise RunValidationError(f"Run '{run_dir}' mixes multiple methods: {sorted(methods_seen)}")

    if require_complete and len(records) != len(expected_slots):
        missing = sorted(set(expected_slots.keys()) - set(records.keys()))
        raise RunValidationError(
            f"Run '{run_dir}' is incomplete: found {len(records)}/{len(expected_slots)} expected records "
            f"(first missing: {missing[0]!r})"
        )

    prov = {
        "runDir": str(run_dir),
        "recordCount": len(records),
        "algoVersion": manifest["algoVersion"],
        "planHash": manifest["planHash"],
        "resultsSha256": sha256_file(res_path),
        "resultsLfSha256": lf_sha256_file(res_path),
        "validationPath": "manifest_v2",
    }
    return manifest, data, prov


def validate_legacy_readonly_run(
    run_dir: Path,
    run_label: str,
    *,
    expected_experiment: str,
    allow_multiple_methods: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Explicit read-only validation path for historical runs/001..007 that predate run_manifest.json.
    Still checks experiment type, algoVersion homogeneity, record uniqueness, per-condition
    seed-pair uniqueness, completeness against config_used.json, and redundant math consistency.
    """
    res_path = run_dir / "results.json"
    if not res_path.exists():
        raise RunValidationError(f"Missing results.json in legacy run directory: {run_label}")
    data = json.loads(res_path.read_text(encoding="utf-8"))
    records = data.get("records")
    if not isinstance(records, dict) or len(records) == 0:
        raise RunValidationError(f"Legacy run '{run_label}' has empty or invalid records.")

    rec_items = list(records.items())
    top_algo = data.get("algoVersion") or data.get("codeVersion") or "legacy"
    algos = set()
    methods = set()
    seen_ids = set()
    seen_seeds_by_cond: Dict[Tuple[Any, ...], set] = {}

    for key, r in rec_items:
        if r.get("experiment") != expected_experiment:
            raise RunValidationError(
                f"Legacy run '{run_label}' record '{key}': experiment={r.get('experiment')!r}, expected {expected_experiment!r}"
            )
        algos.add(str(r.get("algoVersion") or top_algo))
        methods.add(str(r.get("method", "default")))

        if expected_experiment == "pair_swap":
            uid = (r["K"], r["pairIndex"])
            cond = (r["K"], str(r.get("method", "default")))
            seeds = (r["seedA"], r["seedB"])
            validate_pair_swap_math(key, r)
        elif expected_experiment == "ablation":
            uid = (r["K"], r["method"], r["pairIndex"])
            cond = (r["K"], r["method"])
            seeds = (r["seedA"], r["seedB"])
            validate_pair_swap_math(key, r)
        elif expected_experiment == "population":
            uid = (r["K"], r["mode"], r["groupIndex"])
            cond = (r["K"], r["mode"])
            seeds = (r["seedPop1"], r["seedPop2"])
        elif expected_experiment == "noise":
            uid = (r["K"], r["pairIndex"])
            cond = (r["K"], str(r.get("method", "noise")))
            seeds = (r["seedA"], r["seedB"])
        elif expected_experiment == "forgetting":
            uid = (r["K"], r["pairIndex"])
            cond = (r["K"], str(r.get("method", "forgetting")))
            seeds = (r["seedA"], r["seedB"])
            validate_forgetting_record_and_recompute(key, r)
        else:
            raise RunValidationError(f"Unsupported legacy experiment type: {expected_experiment!r}")

        if uid in seen_ids:
            raise RunValidationError(f"Legacy run '{run_label}' duplicate record identity {uid} at '{key}'")
        seen_ids.add(uid)
        s_set = seen_seeds_by_cond.setdefault(cond, set())
        if seeds in s_set:
            raise RunValidationError(f"Legacy run '{run_label}' duplicate seed pair {seeds} in condition {cond} at '{key}'")
        s_set.add(seeds)

    if len(algos) > 1:
        raise RunValidationError(f"Legacy run '{run_label}' mixes algoVersions: {sorted(algos)}")
    if not allow_multiple_methods and len(methods) > 1:
        raise RunValidationError(f"Legacy run '{run_label}' mixes multiple methods: {sorted(methods)}")

    cfg_path = run_dir / "config_used.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        expected_count = None
        if expected_experiment in ("pair_swap", "noise") and "KList" in cfg and "numSeedPairs" in cfg:
            expected_count = len(cfg["KList"]) * int(cfg["numSeedPairs"])
            if int(cfg["numSeedPairs"]) > 1 and int(cfg.get("seedStep", 10)) == 0:
                raise RunValidationError(f"Legacy run '{run_label}': config_used has invalid seedStep=0")
        elif expected_experiment == "ablation" and "variants" in cfg and "KList" in cfg and "numSeedPairs" in cfg:
            expected_count = len(cfg["variants"]) * len(cfg["KList"]) * int(cfg["numSeedPairs"])
        elif expected_experiment == "population" and "KList" in cfg and "numGroups" in cfg:
            expected_count = len(cfg["KList"]) * len(cfg.get("modes", ["fixed", "rotating"])) * int(cfg["numGroups"])
        elif expected_experiment == "forgetting" and "numSeedPairs" in cfg:
            expected_count = int(cfg["numSeedPairs"])
        if expected_count is not None and len(rec_items) != expected_count:
            raise RunValidationError(
                f"Legacy run '{run_label}' is incomplete: found {len(rec_items)}, expected {expected_count}"
            )

    prov = {
        "runDir": run_label,
        "recordCount": len(rec_items),
        "algoVersion": sorted(algos)[0],
        "planHash": data.get("planHash"),
        "resultsSha256": sha256_file(res_path),
        "resultsLfSha256": lf_sha256_file(res_path),
        "validationPath": "legacy_readonly",
    }
    return data, prov


def validate_run_for_report(
    run_dir: Path,
    run_label: str,
    *,
    expected_experiment: str,
    allow_multiple_methods: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Unified report validation entrypoint: manifested v2 runs vs explicit read-only legacy runs."""
    if not run_dir.exists() or not run_dir.is_dir():
        raise RunValidationError(f"Required run directory not found: '{run_label}'")
    if (run_dir / "run_manifest.json").exists():
        _, data, prov = validate_manifested_run(
            run_dir,
            expected_experiment=expected_experiment,
            require_complete=True,
            expected_manifest=None,
            allow_multiple_methods=allow_multiple_methods,
        )
        prov["runDir"] = run_label
        return data, prov
    return validate_legacy_readonly_run(
        run_dir,
        run_label,
        expected_experiment=expected_experiment,
        allow_multiple_methods=allow_multiple_methods,
    )
