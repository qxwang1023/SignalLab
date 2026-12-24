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
ALLOWED_MODES = ("smoke", "ablation", "main", "population", "noise", "forgetting", "forgetting_factorial", "forgetting_mechanisms")
ALLOWED_DIRECTIONS = ("AB", "BA")
FACTORIAL_CONDITIONS = ("swapped_standard", "swapped_decay", "scratch_standard", "scratch_decay")
MECHANISM_ALL_ARMS = ("A", "B", "C", "D", "E", "F", "G", "G2")
MECHANISM_SWAPPED_ARMS = ("A", "B", "E")
MECHANISM_SCRATCH_ARMS = ("C", "D", "F", "G", "G2")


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
    if mode == "forgetting_mechanisms":
        return "forgetting_mechanisms"
    raise RunValidationError(f"Unsupported mode: {mode!r}")


def normalize_trainer_spec(raw: Dict[str, Any], algo_version: str) -> Dict[str, Any]:
    if not isinstance(raw, dict):
        raise RunValidationError(f"trainer spec must be a JSON object; got {type(raw).__name__}")
    merged = slp.merge_config({**raw, "K": raw.get("K", 8), "algoVersion": algo_version})
    out = dict(merged)
    out.pop("K", None)
    return out


def _is_real_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _check_prob(rec_id: str, field: str, val: Any, upper: float = 1.0) -> float:
    if not _is_real_number(val):
        raise RunValidationError(f"Record {rec_id}: field '{field}' must be finite number, got {val!r}")
    f = float(val)
    if f < -1e-12 or f > upper + 1e-12:
        raise RunValidationError(f"Record {rec_id}: field '{field}'={f} out of bounds [0, {upper}]")
    return f


def _check_greedy(rec_id: str, field: str, val: Any, K: int, noise_p: float = 0.0) -> float:
    upper = min(K, slp.NUM_OBJECTS) / slp.NUM_OBJECTS
    f = _check_prob(rec_id, field, val, upper=upper)
    if noise_p == 0.0:
        scaled = f * slp.NUM_OBJECTS
        if abs(scaled - round(scaled)) > 1e-9:
            raise RunValidationError(
                f"Record {rec_id}: field '{field}'={f} is not a valid discrete multiple of 1/{slp.NUM_OBJECTS} (noiseP=0)"
            )
    return f


def _check_entropy_nats(rec_id: str, field: str, val: Any, max_nats: float) -> float:
    if not _is_real_number(val):
        raise RunValidationError(f"Record {rec_id}: field '{field}' must be finite number, got {val!r}")
    f = float(val)
    if f < -1e-6 or f > max_nats + 1e-5:
        raise RunValidationError(
            f"Record {rec_id}: field '{field}'={f} out of entropy bounds [0, {max_nats:.6f}]"
        )
    return f


def _check_nonneg_float(rec_id: str, field: str, val: Any) -> float:
    if not _is_real_number(val):
        raise RunValidationError(f"Record {rec_id}: field '{field}' must be finite number, got {val!r}")
    f = float(val)
    if f < 0.0:
        raise RunValidationError(f"Record {rec_id}: field '{field}'={f} must be non-negative (>= 0)")
    return f


def _check_sha256_hex(rec_id: str, field: str, val: Any) -> str:
    if not isinstance(val, str) or len(val) != 64 or any(c not in "0123456789abcdef" for c in val):
        raise RunValidationError(f"Record {rec_id}: field '{field}' must be 64-char lowercase hex SHA-256, got {val!r}")
    return val


def validate_batch_divisibility(
    batch_size: int,
    *,
    label_prefix: str,
    episodes_targets: Sequence[Tuple[str, int]] = (),
    checkpoint_lists: Sequence[Tuple[str, Sequence[int]]] = (),
) -> None:
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
        raise RunValidationError(f"{label_prefix}: batchSize must be positive int, got {batch_size!r}")
    bad_items: List[str] = []
    for name, ep in episodes_targets:
        if ep < 0 or (ep > 0 and ep % batch_size != 0):
            bad_items.append(f"{name}={ep}")
    for name, cps in checkpoint_lists:
        unreachable = [cp for cp in cps if cp % batch_size != 0]
        if unreachable:
            bad_items.append(f"{name} unreachable={unreachable}")
    if bad_items:
        raise RunValidationError(
            f"{label_prefix}: schedule incompatible with whole-batch step batchSize={batch_size} "
            f"({'; '.join(bad_items)}). Adjust batchSize or choose exact multiples of {batch_size}."
        )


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
        norm_trainer = normalize_trainer_spec(cfg_doc["trainer"], algo_version)
        validate_batch_divisibility(
            int(norm_trainer["batchSize"]),
            label_prefix=f"mode={mode}",
            episodes_targets=[("episodesPerTeam", ep_team), ("readaptEpisodes", ra_ep)],
            checkpoint_lists=[("trainCheckpoints", train_cps), ("readaptCheckpoints", ra_cps)],
        )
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
            "trainer": norm_trainer,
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
        for v in variants:
            validate_batch_divisibility(
                int(v["trainer"]["batchSize"]),
                label_prefix=f"mode=ablation variant={v['name']}",
                episodes_targets=[("episodesPerTeam", ep_team)],
                checkpoint_lists=[("trainCheckpoints", train_cps)],
            )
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
        norm_trainer = normalize_trainer_spec(cfg_doc["trainer"], algo_version)
        ep_agent = int(cfg_doc["episodesPerAgent"])
        deg_cfg = int(cfg_doc.get("degree", 2))
        bsz = int(norm_trainer["batchSize"])
        for pm in modes:
            step_ep = (deg_cfg if pm == "rotating" else 1) * bsz
            validate_batch_divisibility(
                step_ep,
                label_prefix=f"mode=population({pm}, deg*batchSize={step_ep})",
                episodes_targets=[("episodesPerAgent", ep_agent)],
            )
        effective_spec = {
            "methodName": str(cfg_doc.get("methodName", "population")),
            "KList": k_list,
            "modes": modes,
            "N": int(cfg_doc.get("N", 3)),
            "degree": deg_cfg,
            "episodesPerAgent": ep_agent,
            "numGroups": n_groups,
            "baseSeed": int(cfg_doc.get("baseSeed", 5001)),
            "trainer": norm_trainer,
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
        norm_trainer = normalize_trainer_spec(cfg_doc["trainer"], algo_version)
        ep_team = int(cfg_doc["episodesPerTeam"])
        validate_batch_divisibility(
            int(norm_trainer["batchSize"]),
            label_prefix="mode=noise",
            episodes_targets=[("episodesPerTeam", ep_team)],
        )
        effective_spec = {
            "methodName": str(cfg_doc.get("methodName", "noise")),
            "KList": k_list,
            "noiseLevels": [float(x) for x in cfg_doc["noiseLevels"]],
            "episodesPerTeam": ep_team,
            "numSeedPairs": n_pairs,
            "baseSeedA": int(cfg_doc.get("baseSeedA", 7001)),
            "baseSeedB": int(cfg_doc.get("baseSeedB", 8001)),
            "seedStep": seed_step,
            "trainer": norm_trainer,
        }
        expected_count = len(k_list) * n_pairs
    elif mode in ("forgetting", "forgetting_factorial"):
        n_pairs = int(cfg_doc["numSeedPairs"])
        if n_pairs <= 0:
            raise RunValidationError(f"numSeedPairs must be > 0; got {n_pairs}")
        seed_step = int(cfg_doc.get("seedStep", 10))
        if n_pairs > 1 and seed_step == 0:
            raise RunValidationError(f"Invalid seedStep=0 with numSeedPairs={n_pairs}: duplicate seeds within condition.")
        pre_ep = int(cfg_doc["pretrainEpisodes"])
        ra_ep = int(cfg_doc["readaptEpisodes"])
        dec_until = int(cfg_doc["decayUntilEpisodes"])
        cps = validate_checkpoints_list(cfg_doc["checkpoints"], ra_ep, "checkpoints", allow_empty=False)
        dirs = validate_directions_list(cfg_doc.get("directions", ["AB", "BA"]), require_both=True)
        norm_trainer = normalize_trainer_spec(cfg_doc["trainer"], algo_version)
        validate_batch_divisibility(
            int(norm_trainer["batchSize"]),
            label_prefix=f"mode={mode}",
            episodes_targets=[
                ("pretrainEpisodes", pre_ep),
                ("readaptEpisodes", ra_ep),
                ("decayUntilEpisodes", dec_until),
            ],
            checkpoint_lists=[("checkpoints", cps)],
        )
        effective_spec = {
            "methodName": str(cfg_doc.get("methodName", mode)),
            "K": int(cfg_doc.get("K", 8)),
            "numSeedPairs": n_pairs,
            "baseSeedA": int(cfg_doc["baseSeedA"]),
            "baseSeedB": int(cfg_doc["baseSeedB"]),
            "seedStep": seed_step,
            "pretrainEpisodes": pre_ep,
            "readaptEpisodes": ra_ep,
            "checkpoints": cps,
            "decayFactor": float(cfg_doc["decayFactor"]),
            "decayUntilEpisodes": dec_until,
            "directions": dirs,
            "trainer": norm_trainer,
        }
        expected_count = n_pairs
    elif mode == "forgetting_mechanisms":
        n_pairs = int(cfg_doc["numSeedPairs"])
        if n_pairs <= 0:
            raise RunValidationError(f"numSeedPairs must be > 0; got {n_pairs}")
        seed_step = int(cfg_doc.get("seedStep", 10))
        if n_pairs > 1 and seed_step == 0:
            raise RunValidationError(f"Invalid seedStep=0 with numSeedPairs={n_pairs}: duplicate seeds within condition.")
        K_val = int(cfg_doc.get("K", 8))
        if K_val not in (2, 4, 8):
            raise RunValidationError(f"Unsupported K={K_val}")
        pre_ep = int(cfg_doc["pretrainEpisodes"])
        ra_ep = int(cfg_doc["readaptEpisodes"])
        dec_until = int(cfg_doc["decayUntilEpisodes"])
        delay_ep = int(cfg_doc.get("delayEpisodes", dec_until))
        cps = validate_checkpoints_list(cfg_doc["checkpoints"], ra_ep, "checkpoints", allow_empty=False)
        extra_c_cps = validate_checkpoints_list(cfg_doc.get("extraControlCheckpoints", []), ra_ep, "extraControlCheckpoints", allow_empty=True)
        dirs = validate_directions_list(cfg_doc.get("directions", ["AB", "BA"]), require_both=True)
        arms_raw = cfg_doc.get("arms", ["A", "B", "C", "D", "E", "F", "G"])
        if not isinstance(arms_raw, list) or len(arms_raw) == 0:
            raise RunValidationError("forgetting_mechanisms requires non-empty arms list")
        arms = [str(a) for a in arms_raw]
        if len(set(arms)) != len(arms) or any(a not in MECHANISM_ALL_ARMS for a in arms):
            raise RunValidationError(f"Invalid or duplicate arms {arms!r}; allowed {MECHANISM_ALL_ARMS}")
        norm_trainer = normalize_trainer_spec(cfg_doc["trainer"], algo_version)
        validate_batch_divisibility(
            int(norm_trainer["batchSize"]),
            label_prefix="mode=forgetting_mechanisms",
            episodes_targets=[
                ("pretrainEpisodes", pre_ep),
                ("readaptEpisodes", ra_ep),
                ("decayUntilEpisodes", dec_until),
                ("delayEpisodes", delay_ep),
            ],
            checkpoint_lists=[("checkpoints", cps), ("extraControlCheckpoints", extra_c_cps)],
        )
        effective_spec = {
            "methodName": str(cfg_doc.get("methodName", mode)),
            "protocolVersion": str(cfg_doc.get("protocolVersion", "v0.5.0-q34")),
            "K": K_val,
            "numSeedPairs": n_pairs,
            "baseSeedA": int(cfg_doc["baseSeedA"]),
            "baseSeedB": int(cfg_doc["baseSeedB"]),
            "seedStep": seed_step,
            "pretrainEpisodes": pre_ep,
            "readaptEpisodes": ra_ep,
            "checkpoints": cps,
            "extraControlCheckpoints": extra_c_cps,
            "decayFactor": float(cfg_doc["decayFactor"]),
            "decayUntilEpisodes": dec_until,
            "delayEpisodes": delay_ep,
            "arms": arms,
            "directions": dirs,
            "rngTagPrefix": str(cfg_doc.get("rngTagPrefix", "mech")),
            "trainer": norm_trainer,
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
                        "trainer": spec["trainer"],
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
                            "trainer": var["trainer"],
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
                    "trainer": spec["trainer"],
                },
            )
    elif mode == "forgetting_mechanisms":
        K = spec["K"]
        m_name = spec["methodName"]
        for idx in range(spec["numSeedPairs"]):
            sA = spec["baseSeedA"] + idx * spec["seedStep"]
            sB = spec["baseSeedB"] + idx * spec["seedStep"]
            key = f"forgetting_mechanisms|{m_name}|{algo}|{ph}|K{K}|pair{idx}|s{sA}_{sB}"
            register(
                key,
                (K, m_name),
                (sA, sB),
                {
                    "experiment": "forgetting_mechanisms",
                    "K": K,
                    "method": m_name,
                    "pairIndex": idx,
                    "seedA": sA,
                    "seedB": sB,
                    "pretrainEpisodes": spec["pretrainEpisodes"],
                    "readaptEpisodes": spec["readaptEpisodes"],
                    "checkpoints": spec["checkpoints"],
                    "extraControlCheckpoints": spec["extraControlCheckpoints"],
                    "decayFactor": spec["decayFactor"],
                    "decayUntilEpisodes": spec["decayUntilEpisodes"],
                    "delayEpisodes": spec["delayEpisodes"],
                    "arms": spec["arms"],
                    "directions": spec["directions"],
                    "rngTagPrefix": spec["rngTagPrefix"],
                    "trainer": spec["trainer"],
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


def validate_record_config(
    rec_id: str,
    rec: Dict[str, Any],
    expected_K: int,
    expected_trainer: Dict[str, Any],
    *,
    expected_algo: Optional[str] = None,
) -> None:
    cfg = rec.get("config")
    if not isinstance(cfg, dict):
        raise RunValidationError(f"Record '{rec_id}': missing required 'config' object")
    if cfg.get("K") != expected_K:
        raise RunValidationError(f"Record '{rec_id}': field 'config.K' mismatch: expected {expected_K!r}, got {cfg.get('K')!r}")
    if expected_algo is not None and cfg.get("algoVersion") != expected_algo:
        raise RunValidationError(
            f"Record '{rec_id}': field 'config.algoVersion' mismatch: expected {expected_algo!r}, got {cfg.get('algoVersion')!r}"
        )
    for k, exp_v in expected_trainer.items():
        if k == "algoVersion" and expected_algo is None:
            continue
        if k not in cfg:
            raise RunValidationError(f"Record '{rec_id}': missing field 'config.{k}' (expected {exp_v!r})")
        act_v = cfg[k]
        if isinstance(exp_v, (int, float)) and not isinstance(exp_v, bool):
            if not _is_real_number(act_v) or abs(float(act_v) - float(exp_v)) > CONSISTENCY_TOL:
                raise RunValidationError(
                    f"Record '{rec_id}': field 'config.{k}' mismatch: expected {exp_v!r}, got {act_v!r}"
                )
        elif act_v != exp_v:
            raise RunValidationError(
                f"Record '{rec_id}': field 'config.{k}' mismatch: expected {exp_v!r}, got {act_v!r}"
            )


def validate_mc_block(rec_id: str, rec: Dict[str, Any], expected_total: int) -> None:
    mc = rec.get("mc")
    if not isinstance(mc, dict):
        raise RunValidationError(f"Record '{rec_id}': missing required 'mc' block")
    for p_lbl in ("AA", "BB", "AB", "BA"):
        entry = mc.get(p_lbl)
        if not isinstance(entry, dict):
            raise RunValidationError(f"Record '{rec_id}': missing required 'mc.{p_lbl}' entry")
        tot = entry.get("total")
        if not isinstance(tot, int) or isinstance(tot, bool) or tot != expected_total or tot <= 0:
            raise RunValidationError(
                f"Record '{rec_id}': field 'mc.{p_lbl}.total' expected {expected_total}, got {tot!r}"
            )
        hits = entry.get("hits")
        if not isinstance(hits, int) or isinstance(hits, bool) or hits < 0 or hits > tot:
            raise RunValidationError(
                f"Record '{rec_id}': field 'mc.{p_lbl}.hits' must be int in [0, {tot}], got {hits!r}"
            )
        exp_rate = hits / tot
        _assert_close(rec_id, f"mc.{p_lbl}.sampledAccuracy", entry.get("sampledAccuracy"), exp_rate)
        if "se" in entry:
            exp_se = math.sqrt(exp_rate * (1.0 - exp_rate) / tot)
            _assert_close(rec_id, f"mc.{p_lbl}.se", entry.get("se"), exp_se)


def validate_pair_trajectories(
    rec_id: str,
    rec: Dict[str, Any],
    K: int,
    expected_train_cps: Sequence[int],
    expected_ra_ep: int,
    expected_ra_cps: Sequence[int],
    noise_p: float = 0.0,
) -> None:
    if expected_train_cps:
        tc = rec.get("trainCurve")
        if not isinstance(tc, list) or len(tc) != len(expected_train_cps):
            raise RunValidationError(
                f"Record '{rec_id}': field 'trainCurve' length expected {len(expected_train_cps)}, "
                f"got {len(tc) if isinstance(tc, list) else type(tc).__name__}"
            )
        actual_eps = [pt.get("episodes") if isinstance(pt, dict) else None for pt in tc]
        if actual_eps != list(expected_train_cps):
            raise RunValidationError(
                f"Record '{rec_id}': field 'trainCurve' episodes expected {list(expected_train_cps)}, got {actual_eps}"
            )
        for ci, pt in enumerate(tc):
            a_val = _check_prob(rec_id, f"trainCurve[{ci}].A_analytical", pt.get("A_analytical"))
            b_val = _check_prob(rec_id, f"trainCurve[{ci}].B_analytical", pt.get("B_analytical"))
            if "ownMean" in pt:
                _assert_close(rec_id, f"trainCurve[{ci}].ownMean", pt.get("ownMean"), 0.5 * (a_val + b_val))

    if expected_ra_ep > 0:
        ra = rec.get("readapt")
        if not isinstance(ra, dict):
            raise RunValidationError(f"Record '{rec_id}': missing required 'readapt' block")
        if ra.get("checkpoints") != list(expected_ra_cps):
            raise RunValidationError(
                f"Record '{rec_id}': field 'readapt.checkpoints' expected {list(expected_ra_cps)}, got {ra.get('checkpoints')!r}"
            )
        for branch in ("AB", "BA", "scratch"):
            arr = ra.get(branch)
            if not isinstance(arr, list) or len(arr) != len(expected_ra_cps):
                raise RunValidationError(
                    f"Record '{rec_id}': field 'readapt.{branch}' missing or length mismatch "
                    f"(expected {len(expected_ra_cps)}, got {len(arr) if isinstance(arr, list) else type(arr).__name__})"
                )
            b_eps = [pt.get("episodes") if isinstance(pt, dict) else None for pt in arr]
            if b_eps != list(expected_ra_cps):
                raise RunValidationError(
                    f"Record '{rec_id}': field 'readapt.{branch}' actual episodes {b_eps} != planned {list(expected_ra_cps)}"
                )
            for ci, pt in enumerate(arr):
                _check_prob(rec_id, f"readapt.{branch}[{ci}].analytical", pt.get("analytical"))
                if "greedy" in pt:
                    _check_greedy(rec_id, f"readapt.{branch}[{ci}].greedy", pt.get("greedy"), K, noise_p)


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
        # Verify direction seed & shared initial RNG provenance when pair seeds are present
        if "seedA" in rec and "seedB" in rec:
            exp_dir_seed = (rec["seedA"] * 31 + rec["seedB"]) if d == "AB" else (rec["seedB"] * 31 + rec["seedA"])
            if "dirSeed" in d_obj and d_obj["dirSeed"] != exp_dir_seed:
                raise RunValidationError(f"Record {rec_id}: directions.{d}.dirSeed expected {exp_dir_seed}, got {d_obj['dirSeed']!r}")
            exp_tag = f"readapt-{d}"
            if "sharedRngTag" in d_obj and d_obj["sharedRngTag"] != exp_tag:
                raise RunValidationError(f"Record {rec_id}: directions.{d}.sharedRngTag expected {exp_tag!r}, got {d_obj['sharedRngTag']!r}")
            if "sharedInitialRngState" in d_obj:
                exp_rng = slp.PRNG(slp.derive_seed(exp_dir_seed, exp_tag)).get_state()
                if d_obj["sharedInitialRngState"] != exp_rng:
                    raise RunValidationError(
                        f"Record {rec_id}: directions.{d}.sharedInitialRngState expected {exp_rng}, got {d_obj['sharedInitialRngState']!r}"
                    )
        K_val = int(rec.get("K", 8))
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
                val = _check_prob(rec_id, f"directions.{d}.{cond_name}[{ci}].analytical", pt.get("analytical"))
                if "greedy" in pt:
                    _check_greedy(rec_id, f"directions.{d}.{cond_name}[{ci}].greedy", pt.get("greedy"), K_val, 0.0)
                vals.append(val)
            target_map[d] = vals
        # Same-origin clones at ep=0 must match identically
        if abs(raw_std[d][0] - raw_dec[d][0]) > CONSISTENCY_TOL:
            raise RunValidationError(
                f"Record {rec_id}: directions.{d} ep=0 analytical mismatch between standard ({raw_std[d][0]}) and decay ({raw_dec[d][0]})"
            )

    # Validate scratch curve
    sc = rec.get("scratch")
    if not isinstance(sc, list) or len(sc) != len(cps_int):
        raise RunValidationError(f"Record {rec_id}: scratch curve length mismatch")
    sc_vals: List[float] = []
    K_val = int(rec.get("K", 8))
    for ci, ep in enumerate(cps_int):
        if not isinstance(sc[ci], dict) or sc[ci].get("episodes") != ep:
            raise RunValidationError(f"Record {rec_id}: scratch[{ci}].episodes expected {ep}, got {sc[ci]}")
        sc_vals.append(_check_prob(rec_id, f"scratch[{ci}].analytical", sc[ci].get("analytical")))
        if "greedy" in sc[ci]:
            _check_greedy(rec_id, f"scratch[{ci}].greedy", sc[ci].get("greedy"), K_val, 0.0)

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
    trainer_spec: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Validate a Q27 2x2 factorial forgetting record node-by-node across all directions x 4 conditions x checkpoints:
    - Bounds & types: analytical in [0, 1], discrete greedy in {0..min(K,8)}/8, entropies in [0, ln K]/[0, ln 8],
      non-negative norms, exact batchesInInterval, ep=0 zero-update constraints, decay-off zero constraints.
    - All required mechanism fields must be present on EVERY node (missing field fails loudly instead of hiding table).
    - Provenance checks: exact dirSeed, sharedRngTag, recomputed sharedInitialRngState, scratchInitSeed,
      64-hex SHA-256 fingerprint format, exact recomputed scratchInitFingerprint from seed, and ep=0 clone equality.
      (Note: deep verification of swappedInitFingerprint requires full pretrain replay, e.g. recheck_010 / replay script.)
    - Single statistical source recomputation of pairCond/swappedEffect/scratchEffect/interaction and 1e-9 consistency check.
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

    K_val = int(rec.get("K", 8))
    max_s_ent = math.log(K_val)
    max_r_ent = math.log(slp.NUM_OBJECTS)
    decay_until = int(rec.get("decayUntilEpisodes", 2000))
    decay_factor = float(rec.get("decayFactor", 0.96))
    t_cfg = slp.merge_config({**(trainer_spec or {}), "K": K_val, "algoVersion": rec.get("algoVersion", slp.DEFAULT_ALGO_VERSION)})
    batch_size = int(t_cfg["batchSize"])
    noise_p = float(t_cfg["noiseP"])

    raw: Dict[str, Dict[str, List[float]]] = {c: {} for c in FACTORIAL_CONDITIONS}
    for d in req_dirs:
        d_obj = directions[d]
        if not isinstance(d_obj, dict):
            raise RunValidationError(f"Record {rec_id}: directions.{d} must be an object")

        # 1. Provenance checks: dirSeed, sharedRngTag, sharedInitialRngState, scratchInitSeed, fingerprints
        exp_dir_seed = (rec["seedA"] * 31 + rec["seedB"]) if d == "AB" else (rec["seedB"] * 31 + rec["seedA"])
        _check_field(rec_id, f"directions.{d}.dirSeed", d_obj.get("dirSeed"), exp_dir_seed)
        exp_shared_tag = f"factorial-{d}-train"
        _check_field(rec_id, f"directions.{d}.sharedRngTag", d_obj.get("sharedRngTag"), exp_shared_tag)
        exp_rng_state = slp.PRNG(slp.derive_seed(exp_dir_seed, exp_shared_tag)).get_state()
        _check_field(rec_id, f"directions.{d}.sharedInitialRngState", d_obj.get("sharedInitialRngState"), exp_rng_state)

        exp_sc_tag = f"factorial-{d}-scratch-init"
        _check_field(rec_id, f"directions.{d}.scratchInitTag", d_obj.get("scratchInitTag"), exp_sc_tag)
        exp_sc_seed = slp.derive_seed(exp_dir_seed, exp_sc_tag)
        _check_field(rec_id, f"directions.{d}.scratchInitSeed", d_obj.get("scratchInitSeed"), exp_sc_seed)

        sw_fp = _check_sha256_hex(rec_id, f"directions.{d}.swappedInitFingerprint", d_obj.get("swappedInitFingerprint"))
        sc_fp = _check_sha256_hex(rec_id, f"directions.{d}.scratchInitFingerprint", d_obj.get("scratchInitFingerprint"))
        if sw_fp == sc_fp:
            raise RunValidationError(f"Record {rec_id}: directions.{d} swappedInitFingerprint equals scratchInitFingerprint")

        # Cheap exact recomputation of scratchInitFingerprint from deterministic scratchInitSeed
        sc_rebuilt = slp.create_pair_state(exp_sc_seed, f"Scratch_{d}", t_cfg)
        exp_sc_fp = slp.policy_fingerprint(sc_rebuilt["sender"], sc_rebuilt["receiver"])
        if sc_fp != exp_sc_fp:
            raise RunValidationError(
                f"Record {rec_id}: directions.{d}.scratchInitFingerprint mismatch: stored={sc_fp}, recomputed={exp_sc_fp}"
            )

        # 2. Node-by-node validation for all 4 conditions x all checkpoints
        for cond in FACTORIAL_CONDITIONS:
            arr = d_obj.get(cond)
            if not isinstance(arr, list) or len(arr) != len(cps_int):
                raise RunValidationError(f"Record {rec_id}: directions.{d}.{cond} length mismatch")
            is_decay_cond = cond.endswith("_decay") and decay_factor < 1.0
            vals = []
            for ci, ep in enumerate(cps_int):
                pt = arr[ci]
                pfx = f"directions.{d}.{cond}[{ci}](ep={ep})"
                if not isinstance(pt, dict) or pt.get("episodes") != ep:
                    raise RunValidationError(f"Record {rec_id}: {pfx}.episodes expected {ep}, got {pt.get('episodes') if isinstance(pt, dict) else pt!r}")
                a_val = _check_prob(rec_id, f"{pfx}.analytical", pt.get("analytical"))
                _check_greedy(rec_id, f"{pfx}.greedy", pt.get("greedy"), K_val, noise_p)

                # Mandatory mechanism & entropy fields (NEVER silently drop mechanism table!)
                _check_entropy_nats(rec_id, f"{pfx}.senderEntropyNats", pt.get("senderEntropyNats"), max_s_ent)
                _check_entropy_nats(rec_id, f"{pfx}.receiverEntropyNats", pt.get("receiverEntropyNats"), max_r_ent)
                if "weightedReceiverEntropyNats" in pt:
                    _check_entropy_nats(rec_id, f"{pfx}.weightedReceiverEntropyNats", pt.get("weightedReceiverEntropyNats"), max_r_ent)
                _check_nonneg_float(rec_id, f"{pfx}.logitL2Norm", pt.get("logitL2Norm"))
                rew_g = _check_nonneg_float(rec_id, f"{pfx}.rewardGradNorm", pt.get("rewardGradNorm"))
                ent_g = _check_nonneg_float(rec_id, f"{pfx}.entropyGradNorm", pt.get("entropyGradNorm"))
                dec_d = _check_nonneg_float(rec_id, f"{pfx}.decayDeltaNorm", pt.get("decayDeltaNorm"))
                step_n = _check_nonneg_float(rec_id, f"{pfx}.policyStepNorm", pt.get("policyStepNorm"))

                prev_ep = 0 if ci == 0 else cps_int[ci - 1]
                exp_batches = 0 if ci == 0 else (ep - prev_ep) // batch_size
                b_in = pt.get("batchesInInterval")
                if not isinstance(b_in, int) or isinstance(b_in, bool) or b_in != exp_batches:
                    raise RunValidationError(
                        f"Record {rec_id}: {pfx}.batchesInInterval expected {exp_batches}, got {b_in!r}"
                    )
                if ep == 0:
                    for z_name, z_val in (
                        ("rewardGradNorm", rew_g),
                        ("entropyGradNorm", ent_g),
                        ("decayDeltaNorm", dec_d),
                        ("policyStepNorm", step_n),
                    ):
                        if z_val != 0.0:
                            raise RunValidationError(f"Record {rec_id}: {pfx}.{z_name} must be 0.0 at ep=0, got {z_val}")
                else:
                    decay_active_in_interval = is_decay_cond and (prev_ep < decay_until)
                    if not decay_active_in_interval and dec_d != 0.0:
                        raise RunValidationError(
                            f"Record {rec_id}: {pfx}.decayDeltaNorm must be 0.0 when decay is inactive, got {dec_d}"
                        )
                    if decay_active_in_interval and dec_d <= 0.0:
                        raise RunValidationError(
                            f"Record {rec_id}: {pfx}.decayDeltaNorm must be > 0 during active decay interval, got {dec_d}"
                        )
                vals.append(a_val)
            raw[cond][d] = vals

        # 3. Same-origin clone equality at ep=0
        for c_std, c_dec in (("swapped_standard", "swapped_decay"), ("scratch_standard", "scratch_decay")):
            p0_s = d_obj[c_std][0]
            p0_d = d_obj[c_dec][0]
            for fld in ("analytical", "greedy", "logitL2Norm", "senderEntropyNats", "receiverEntropyNats"):
                if abs(float(p0_s[fld]) - float(p0_d[fld])) > CONSISTENCY_TOL:
                    raise RunValidationError(
                        f"Record {rec_id}: directions.{d} ep=0 mismatch in '{fld}' between same-origin clones "
                        f"{c_std} ({p0_s[fld]}) and {c_dec} ({p0_d[fld]})"
                    )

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


def validate_mechanisms_record_and_recompute(
    rec_id: str,
    rec: Dict[str, Any],
    *,
    expected_cps: Optional[List[int]] = None,
    expected_dirs: Optional[List[str]] = None,
    expected_arms: Optional[List[str]] = None,
    expected_extra_c_cps: Optional[List[int]] = None,
    expected_tag_prefix: Optional[str] = None,
    trainer_spec: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Validate a Q34 forgetting_mechanisms record node-by-node across all directions x arms x checkpoints:
    - Bounds on analytical/greedy/entropy/norms/symbolUsage/activeSymbols/batchesInInterval
    - Provenance: dirSeed, sharedRngTag, recomputed sharedInitialRngState, scratchInitSeed,
      64-hex fingerprints, exact recomputed scratchInitFingerprint, ep=0 same-origin clone equality
    - Post-shrink pre-learning snapshots for E/F, returnToOriginal bounds & ep=0 baseline consistency for A/B/E
    - Recompute all per-direction & pair-averaged arm trajectories, diffs, and retention from raw AB/BA.
    """
    cps = rec.get("checkpoints")
    if not isinstance(cps, list) or len(cps) == 0:
        raise RunValidationError(f"Record {rec_id}: missing checkpoints")
    cps_int = validate_checkpoints_list(cps, int(rec.get("readaptEpisodes", cps[-1])), f"Record {rec_id}.checkpoints")
    if expected_cps is not None and cps_int != expected_cps:
        raise RunValidationError(f"Record {rec_id}: checkpoints expected {expected_cps}, got {cps_int}")

    req_dirs = expected_dirs if expected_dirs is not None else ["AB", "BA"]
    validate_directions_list(req_dirs, require_both=True)
    directions = rec.get("directions")
    if not isinstance(directions, dict) or set(directions.keys()) != set(req_dirs):
        raise RunValidationError(f"Record {rec_id}: directions expected {sorted(req_dirs)}")

    arms = expected_arms if expected_arms is not None else list(rec.get("arms", []))
    if not arms or any(a not in MECHANISM_ALL_ARMS for a in arms):
        raise RunValidationError(f"Record {rec_id}: invalid arms {arms!r}")
    if rec.get("arms") != arms:
        raise RunValidationError(f"Record {rec_id}: field 'arms' expected {arms}, got {rec.get('arms')!r}")

    K_val = int(rec.get("K", 8))
    eff_trainer = trainer_spec if trainer_spec is not None else (rec.get("config") or {})
    t_cfg = slp.merge_config({**eff_trainer, "K": K_val, "algoVersion": rec.get("algoVersion", slp.DEFAULT_ALGO_VERSION)})
    batch_size = int(t_cfg["batchSize"])
    noise_p = float(t_cfg["noiseP"])
    max_s_ent = math.log(K_val)
    max_r_ent = math.log(slp.NUM_OBJECTS)
    decay_until = int(rec.get("decayUntilEpisodes", 2000))
    delay_ep = int(rec.get("delayEpisodes", 2000))
    tag_pfx = expected_tag_prefix if expected_tag_prefix is not None else str(rec.get("rngTagPrefix", "mech"))

    pre_cross = rec.get("pretrainCross")
    if any(a in MECHANISM_SWAPPED_ARMS for a in arms):
        validate_pair_swap_math(f"{rec_id}.pretrainCross", {"cross": pre_cross})

    raw_acc: Dict[str, Dict[str, List[float]]] = {a: {} for a in arms}
    raw_ret: Dict[str, Dict[str, List[Dict[str, float]]]] = {a: {} for a in arms if a in MECHANISM_SWAPPED_ARMS}
    c_extra_vals: Dict[str, Dict[int, float]] = {}

    for d in req_dirs:
        d_obj = directions[d]
        if not isinstance(d_obj, dict):
            raise RunValidationError(f"Record {rec_id}: directions.{d} must be an object")

        exp_dir_seed = (rec["seedA"] * 31 + rec["seedB"]) if d == "AB" else (rec["seedB"] * 31 + rec["seedA"])
        _check_field(rec_id, f"directions.{d}.dirSeed", d_obj.get("dirSeed"), exp_dir_seed)
        exp_shared_tag = f"{tag_pfx}-{d}-train"
        _check_field(rec_id, f"directions.{d}.sharedRngTag", d_obj.get("sharedRngTag"), exp_shared_tag)
        exp_rng_state = slp.PRNG(slp.derive_seed(exp_dir_seed, exp_shared_tag)).get_state()
        _check_field(rec_id, f"directions.{d}.sharedInitialRngState", d_obj.get("sharedInitialRngState"), exp_rng_state)

        has_sw = any(a in MECHANISM_SWAPPED_ARMS for a in arms)
        has_sc = any(a in MECHANISM_SCRATCH_ARMS for a in arms)
        if has_sw:
            sw_fp = _check_sha256_hex(rec_id, f"directions.{d}.swappedInitFingerprint", d_obj.get("swappedInitFingerprint"))
        else:
            sw_fp = None
        if has_sc:
            exp_sc_tag = f"{tag_pfx}-{d}-scratch-init"
            _check_field(rec_id, f"directions.{d}.scratchInitTag", d_obj.get("scratchInitTag"), exp_sc_tag)
            exp_sc_seed = slp.derive_seed(exp_dir_seed, exp_sc_tag)
            _check_field(rec_id, f"directions.{d}.scratchInitSeed", d_obj.get("scratchInitSeed"), exp_sc_seed)
            sc_fp = _check_sha256_hex(rec_id, f"directions.{d}.scratchInitFingerprint", d_obj.get("scratchInitFingerprint"))
            sc_rebuilt = slp.create_pair_state(exp_sc_seed, f"Scratch_{d}", t_cfg)
            exp_sc_fp = slp.policy_fingerprint(sc_rebuilt["sender"], sc_rebuilt["receiver"])
            if sc_fp != exp_sc_fp:
                raise RunValidationError(f"Record {rec_id}: directions.{d}.scratchInitFingerprint mismatch")
            if sw_fp is not None and sw_fp == sc_fp:
                raise RunValidationError(f"Record {rec_id}: directions.{d} swappedInitFingerprint == scratchInitFingerprint")

        arms_map = d_obj.get("arms")
        if not isinstance(arms_map, dict) or set(arms_map.keys()) != set(arms):
            raise RunValidationError(f"Record {rec_id}: directions.{d}.arms expected {sorted(arms)}")

        for arm in arms:
            arm_obj = arms_map[arm]
            if not isinstance(arm_obj, dict):
                raise RunValidationError(f"Record {rec_id}: directions.{d}.arms.{arm} must be an object")
            traj = arm_obj.get("checkpoints")
            if not isinstance(traj, list) or len(traj) != len(cps_int):
                raise RunValidationError(f"Record {rec_id}: directions.{d}.arms.{arm}.checkpoints length mismatch")

            if arm in ("E", "F"):
                ps = arm_obj.get("postShrinkBeforeLearning")
                if not isinstance(ps, dict):
                    raise RunValidationError(f"Record {rec_id}: directions.{d}.arms.{arm} missing postShrinkBeforeLearning")
                _check_prob(rec_id, f"{d}.{arm}.postShrink.analytical", ps.get("analytical"))
                _check_nonneg_float(rec_id, f"{d}.{arm}.postShrink.logitL2Norm", ps.get("logitL2Norm"))
                _check_nonneg_float(rec_id, f"{d}.{arm}.postShrink.oneShotShrinkDeltaNorm", ps.get("oneShotShrinkDeltaNorm"))
                _check_sha256_hex(rec_id, f"{d}.{arm}.postShrink.postShrinkFingerprint", ps.get("postShrinkFingerprint"))

            vals = []
            ret_vals = []
            for ci, ep in enumerate(cps_int):
                pt = traj[ci]
                pfx = f"{d}.{arm}[{ci}](ep={ep})"
                if not isinstance(pt, dict) or pt.get("episodes") != ep:
                    raise RunValidationError(f"Record {rec_id}: {pfx}.episodes expected {ep}")
                a_val = _check_prob(rec_id, f"{pfx}.analytical", pt.get("analytical"))
                _check_greedy(rec_id, f"{pfx}.greedy", pt.get("greedy"), K_val, noise_p)
                _check_entropy_nats(rec_id, f"{pfx}.senderEntropyNats", pt.get("senderEntropyNats"), max_s_ent)
                _check_entropy_nats(rec_id, f"{pfx}.receiverEntropyNats", pt.get("receiverEntropyNats"), max_r_ent)
                _check_nonneg_float(rec_id, f"{pfx}.logitL2Norm", pt.get("logitL2Norm"))
                rew_g = _check_nonneg_float(rec_id, f"{pfx}.rewardGradNorm", pt.get("rewardGradNorm"))
                ent_g = _check_nonneg_float(rec_id, f"{pfx}.entropyGradNorm", pt.get("entropyGradNorm"))
                dec_d = _check_nonneg_float(rec_id, f"{pfx}.decayDeltaNorm", pt.get("decayDeltaNorm"))
                step_n = _check_nonneg_float(rec_id, f"{pfx}.policyStepNorm", pt.get("policyStepNorm"))

                usage = pt.get("symbolUsage")
                if not isinstance(usage, list) or len(usage) != K_val or abs(sum(float(x) for x in usage) - 1.0) > 1e-4:
                    raise RunValidationError(f"Record {rec_id}: {pfx}.symbolUsage invalid (len={len(usage) if isinstance(usage, list) else None})")
                act_s = pt.get("activeSymbols")
                if not isinstance(act_s, int) or isinstance(act_s, bool) or act_s < 0 or act_s > K_val:
                    raise RunValidationError(f"Record {rec_id}: {pfx}.activeSymbols invalid: {act_s!r}")

                prev_ep = 0 if ci == 0 else cps_int[ci - 1]
                if arm in ("G", "G2"):
                    exp_eff_ep = max(0, ep - delay_ep)
                    exp_prev_eff = max(0, prev_ep - delay_ep)
                    exp_batches = (exp_eff_ep - exp_prev_eff) // batch_size
                    _check_field(rec_id, f"{pfx}.effectiveEpisodes", pt.get("effectiveEpisodes"), exp_eff_ep)
                else:
                    exp_batches = 0 if ci == 0 else (ep - prev_ep) // batch_size
                _check_field(rec_id, f"{pfx}.batchesInInterval", pt.get("batchesInInterval"), exp_batches)

                if exp_batches == 0:
                    for zn, zv in (("rewardGradNorm", rew_g), ("entropyGradNorm", ent_g), ("decayDeltaNorm", dec_d), ("policyStepNorm", step_n)):
                        if zv != 0.0:
                            raise RunValidationError(f"Record {rec_id}: {pfx}.{zn} must be 0.0 when batchesInInterval=0")
                else:
                    is_cont_decay = arm in ("B", "D") and float(rec.get("decayFactor", 0.96)) < 1.0
                    dec_active = is_cont_decay and (prev_ep < decay_until)
                    if not dec_active and dec_d != 0.0:
                        raise RunValidationError(f"Record {rec_id}: {pfx}.decayDeltaNorm must be 0.0 when continuous decay inactive")

                if arm in MECHANISM_SWAPPED_ARMS:
                    ret = pt.get("returnToOriginal")
                    if not isinstance(ret, dict):
                        raise RunValidationError(f"Record {rec_id}: {pfx} missing returnToOriginal")
                    sb = _check_prob(rec_id, f"{pfx}.returnToOriginal.senderBack", ret.get("senderBack"))
                    rb = _check_prob(rec_id, f"{pfx}.returnToOriginal.receiverBack", ret.get("receiverBack"))
                    mr = _check_prob(rec_id, f"{pfx}.returnToOriginal.meanRetention", ret.get("meanRetention"))
                    _assert_close(rec_id, f"{pfx}.returnToOriginal.meanRetention", mr, 0.5 * (sb + rb), tol=1e-6)
                    if ep == 0:
                        exp_s0 = float(pre_cross["AA"] if d == "AB" else pre_cross["BB"])
                        exp_r0 = float(pre_cross["BB"] if d == "AB" else pre_cross["AA"])
                        _assert_close(rec_id, f"{pfx}.returnToOriginal.senderBack(ep=0)", sb, exp_s0, tol=1e-6)
                        _assert_close(rec_id, f"{pfx}.returnToOriginal.receiverBack(ep=0)", rb, exp_r0, tol=1e-6)
                    ret_vals.append({"senderBack": sb, "receiverBack": rb, "meanRetention": mr, "lossFromStart": float(ret.get("lossFromStart", 0.0))})

                vals.append(a_val)
            raw_acc[arm][d] = vals
            if arm in MECHANISM_SWAPPED_ARMS:
                raw_ret[arm][d] = ret_vals

            # Extra control diagnostic checkpoints (e.g. ep=3000 on arm C)
            if arm == "C" and expected_extra_c_cps:
                ex_list = arm_obj.get("extraCheckpoints")
                if not isinstance(ex_list, list) or [x.get("episodes") for x in ex_list] != list(expected_extra_c_cps):
                    raise RunValidationError(f"Record {rec_id}: {d}.C.extraCheckpoints expected {expected_extra_c_cps}")
                c_extra_vals[d] = {int(x["episodes"]): _check_prob(rec_id, f"{d}.C.extra({x['episodes']})", x.get("analytical")) for x in ex_list}

        # Same-origin ep=0 equality across swapped arms & across scratch arms
        sw_present = [a for a in MECHANISM_SWAPPED_ARMS if a in arms]
        for a2 in sw_present[1:]:
            p0_ref = arms_map[sw_present[0]]["checkpoints"][0]
            p0_cmp = arms_map[a2]["checkpoints"][0]
            for fld in ("analytical", "greedy", "logitL2Norm"):
                if abs(float(p0_ref[fld]) - float(p0_cmp[fld])) > CONSISTENCY_TOL:
                    raise RunValidationError(f"Record {rec_id}: {d} ep=0 mismatch between {sw_present[0]} and {a2} in '{fld}'")
        sc_present = [a for a in MECHANISM_SCRATCH_ARMS if a in arms]
        for a2 in sc_present[1:]:
            p0_ref = arms_map[sc_present[0]]["checkpoints"][0]
            p0_cmp = arms_map[a2]["checkpoints"][0]
            for fld in ("analytical", "greedy", "logitL2Norm"):
                if abs(float(p0_ref[fld]) - float(p0_cmp[fld])) > CONSISTENCY_TOL:
                    raise RunValidationError(f"Record {rec_id}: {d} ep=0 mismatch between {sc_present[0]} and {a2} in '{fld}'")

    pair_arm = {
        a: [sum(raw_acc[a][d][ci] for d in req_dirs) / len(req_dirs) for ci in range(len(cps_int))]
        for a in arms
    }
    def pair_diff(a_hi: str, a_lo: str) -> Optional[List[float]]:
        if a_hi not in arms or a_lo not in arms:
            return None
        return [
            sum((raw_acc[a_hi][d][ci] - raw_acc[a_lo][d][ci]) for d in req_dirs) / len(req_dirs)
            for ci in range(len(cps_int))
        ]

    diffs = {
        "E_minus_B": pair_diff("E", "B"),
        "E_minus_A": pair_diff("E", "A"),
        "E_minus_C": pair_diff("E", "C"),
        "B_minus_A": pair_diff("B", "A"),
        "B_minus_C": pair_diff("B", "C"),
        "B_minus_D": pair_diff("B", "D"),
        "D_minus_C": pair_diff("D", "C"),
        "F_minus_C": pair_diff("F", "C"),
        "D_minus_G": pair_diff("D", "G"),
        "G2_minus_G": pair_diff("G2", "G"),
    }
    if all(x in arms for x in ("A", "B", "C", "D")):
        diffs["interaction_BD_AC"] = [diffs["B_minus_A"][ci] - diffs["D_minus_C"][ci] for ci in range(len(cps_int))]
    if all(x in arms for x in ("A", "C", "E", "F")):
        diffs["interaction_EF_AC"] = [diffs["E_minus_A"][ci] - diffs["F_minus_C"][ci] for ci in range(len(cps_int))]

    if 5000 in cps_int and "primaryDiffEB5000" in rec and diffs["E_minus_B"] is not None:
        _assert_close(rec_id, "primaryDiffEB5000", rec["primaryDiffEB5000"], diffs["E_minus_B"][cps_int.index(5000)])

    return {
        "checkpoints": cps_int,
        "arms": arms,
        "rawAcc": raw_acc,
        "rawRet": raw_ret,
        "pairArm": pair_arm,
        "diffs": diffs,
        "cExtra": {ep: sum(c_extra_vals[d][ep] for d in req_dirs) / len(req_dirs) for ep in (expected_extra_c_cps or [])} if c_extra_vals else {},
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

    # 2b. Verify manifest effectiveSpec obeys whole-batch divisibility rules too
    try:
        build_run_manifest(manifest["mode"], manifest["effectiveSpec"], manifest["algoVersion"])
    except Exception as exc:
        raise RunValidationError(f"Run '{run_dir}': manifest effectiveSpec failed schedule validation: {exc}")

    # 3. Require config_used.json for v2 runs and verify it agrees with manifest
    if not cfg_path.exists():
        raise RunValidationError(f"Run '{run_dir}': missing required config_used.json alongside run_manifest.json")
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

    # 5b. Core provenance compatibility guard when resuming an INCOMPLETE run (refuse silently mixing unverified core changes!)
    if expected_manifest is not None and len(records) < len(expected_slots):
        old_prov = manifest.get("provenance") or {}
        new_prov = expected_manifest.get("provenance") or {}
        same_lf = old_prov.get("coreLfSha256") and old_prov.get("coreLfSha256") == new_prov.get("coreLfSha256")
        same_kernel = old_prov.get("coreKernelLfSha256") and old_prov.get("coreKernelLfSha256") == new_prov.get("coreKernelLfSha256")
        same_raw = old_prov.get("coreSha256") and old_prov.get("coreSha256") == new_prov.get("coreSha256")
        if not (same_lf or same_kernel or same_raw):
            raise RunValidationError(
                f"Run '{run_dir}': incomplete run cannot be silently resumed because core provenance changed "
                f"and compatibility cannot be proven (old coreLfSha256={old_prov.get('coreLfSha256')!r}, "
                f"old coreKernelLfSha256={old_prov.get('coreKernelLfSha256')!r}, "
                f"current coreKernelLfSha256={new_prov.get('coreKernelLfSha256')!r}). Start a fresh --run-dir."
            )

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
            validate_record_config(
                key, rec, slot["K"], slot["trainer"], expected_algo=manifest["algoVersion"]
            )
            validate_mc_block(key, rec, slot["mcEvalEpisodes"])
            validate_pair_trajectories(
                key,
                rec,
                slot["K"],
                slot.get("trainCheckpoints", []),
                slot.get("readaptEpisodes", 0),
                slot.get("readaptCheckpoints", []),
                noise_p=float(slot["trainer"].get("noiseP", 0.0)),
            )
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
                key,
                rec,
                expected_cps=slot["checkpoints"],
                expected_dirs=slot["directions"],
                trainer_spec=slot["trainer"],
            )
            seed_tuple = (rec["seedA"], rec["seedB"])
            cond_key = (rec["K"], rec["method"])

        elif exp_type == "forgetting_mechanisms":
            _check_field(key, "pairIndex", rec.get("pairIndex"), slot["pairIndex"])
            _check_field(key, "seedA", rec.get("seedA"), slot["seedA"])
            _check_field(key, "seedB", rec.get("seedB"), slot["seedB"])
            _check_field(key, "pretrainEpisodes", rec.get("pretrainEpisodes"), slot["pretrainEpisodes"])
            _check_field(key, "readaptEpisodes", rec.get("readaptEpisodes"), slot["readaptEpisodes"])
            _assert_close(key, "decayFactor", rec.get("decayFactor"), slot["decayFactor"])
            _check_field(key, "decayUntilEpisodes", rec.get("decayUntilEpisodes"), slot["decayUntilEpisodes"])
            _check_field(key, "delayEpisodes", rec.get("delayEpisodes"), slot["delayEpisodes"])
            validate_mechanisms_record_and_recompute(
                key,
                rec,
                expected_cps=slot["checkpoints"],
                expected_dirs=slot["directions"],
                expected_arms=slot["arms"],
                expected_extra_c_cps=slot["extraControlCheckpoints"],
                expected_tag_prefix=slot["rngTagPrefix"],
                trainer_spec=slot["trainer"],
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


def is_v2_run_data(data: Dict[str, Any]) -> bool:
    """Detect v2 format strictly from results.json content so missing manifest can NEVER silently downgrade to legacy!"""
    if data.get("schemaVersion") == RUN_MANIFEST_SCHEMA:
        return True
    if "planHash" in data and data.get("planHash") is not None:
        return True
    if data.get("mode") in ALLOWED_MODES:
        return True
    records = data.get("records")
    if isinstance(records, dict):
        for r in records.values():
            if isinstance(r, dict) and r.get("experiment") in ("forgetting", "forgetting_factorial", "forgetting_mechanisms"):
                return True
    return False


def validate_legacy_readonly_run(
    run_dir: Path,
    run_label: str,
    *,
    expected_experiment: str,
    allow_multiple_methods: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Explicit read-only validation path strictly for genuine historical runs/001..006
    that predate run_manifest.json. NEVER accepts v2 runs missing run_manifest.json,
    and ALWAYS requires an auditable config_used.json to derive the complete expected sample set.
    """
    res_path = run_dir / "results.json"
    if not res_path.exists():
        raise RunValidationError(f"Missing results.json in legacy run directory: {run_label}")
    data = json.loads(res_path.read_text(encoding="utf-8"))
    if is_v2_run_data(data):
        raise RunValidationError(
            f"Run '{run_label}' is v2 format (schemaVersion={data.get('schemaVersion')!r}, mode={data.get('mode')!r}) "
            f"but lacks run_manifest.json; refusing silent downgrade to legacy_readonly."
        )

    cfg_path = run_dir / "config_used.json"
    if not cfg_path.exists():
        raise RunValidationError(
            f"Legacy run '{run_label}' is missing auditable config_used.json; refusing to treat existing rows as complete."
        )
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    records = data.get("records")
    if not isinstance(records, dict) or len(records) == 0:
        raise RunValidationError(f"Legacy run '{run_label}' has empty or invalid records.")

    # Derive exact auditable expected slot map from legacy config_used.json
    expected_slots: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    if expected_experiment == "pair_swap":
        k_list = [int(k) for k in cfg["KList"]]
        n_pairs = int(cfg["numSeedPairs"])
        step = int(cfg.get("seedStep", 10))
        if n_pairs > 1 and step == 0:
            raise RunValidationError(f"Legacy run '{run_label}': config_used has invalid seedStep=0")
        base_a, base_b = int(cfg.get("baseSeedA", 1001)), int(cfg.get("baseSeedB", 2001))
        norm_tr = normalize_trainer_spec(cfg["trainer"], slp.DEFAULT_ALGO_VERSION)
        ep_team = int(cfg["episodesPerTeam"])
        ra_ep = int(cfg.get("readaptEpisodes", 0))
        tr_cps = [int(x) for x in cfg.get("trainCheckpoints", [])]
        ra_cps = [int(x) for x in cfg.get("readaptCheckpoints", [])]
        mc_ep = int(cfg.get("mcEvalEpisodes", 2000))
        m_name = str(cfg.get("methodName", "default"))
        for K in k_list:
            for idx in range(n_pairs):
                expected_slots[(K, idx)] = {
                    "K": K,
                    "method": m_name,
                    "pairIndex": idx,
                    "seedA": base_a + idx * step,
                    "seedB": base_b + idx * step,
                    "episodesPerTeam": ep_team,
                    "mcEvalEpisodes": mc_ep,
                    "trainCheckpoints": tr_cps,
                    "readaptEpisodes": ra_ep,
                    "readaptCheckpoints": ra_cps,
                    "trainer": norm_tr,
                }
    elif expected_experiment == "ablation":
        k_list = [int(k) for k in cfg["KList"]]
        n_pairs = int(cfg["numSeedPairs"])
        step = int(cfg.get("seedStep", 10))
        if n_pairs > 1 and step == 0:
            raise RunValidationError(f"Legacy run '{run_label}': config_used has invalid seedStep=0")
        base_a, base_b = int(cfg.get("baseSeedA", 3001)), int(cfg.get("baseSeedB", 4001))
        ep_team = int(cfg["episodesPerTeam"])
        tr_cps = [int(x) for x in cfg.get("trainCheckpoints", [])]
        mc_ep = int(cfg.get("mcEvalEpisodes", 1000))
        for var in cfg["variants"]:
            v_name = str(var["name"])
            norm_tr = normalize_trainer_spec(var["trainer"], slp.DEFAULT_ALGO_VERSION)
            for K in k_list:
                for idx in range(n_pairs):
                    expected_slots[(K, v_name, idx)] = {
                        "K": K,
                        "method": v_name,
                        "pairIndex": idx,
                        "seedA": base_a + idx * step,
                        "seedB": base_b + idx * step,
                        "episodesPerTeam": ep_team,
                        "mcEvalEpisodes": mc_ep,
                        "trainCheckpoints": tr_cps,
                        "trainer": norm_tr,
                    }
    elif expected_experiment == "population":
        k_list = [int(k) for k in cfg["KList"]]
        p_modes = [str(m) for m in cfg.get("modes", ["fixed", "rotating"])]
        n_groups = int(cfg["numGroups"])
        base_s = int(cfg.get("baseSeed", 5001))
        ep_ag = int(cfg["episodesPerAgent"])
        N_val = int(cfg.get("N", 3))
        for K in k_list:
            for pm in p_modes:
                for g in range(n_groups):
                    expected_slots[(K, pm, g)] = {
                        "K": K,
                        "mode": pm,
                        "groupIndex": g,
                        "seedPop1": base_s + g * 100 + 1,
                        "seedPop2": base_s + g * 100 + 2,
                        "episodesPerAgent": ep_ag,
                        "N": N_val,
                    }
    elif expected_experiment == "noise":
        k_list = [int(k) for k in cfg["KList"]]
        n_pairs = int(cfg["numSeedPairs"])
        step = int(cfg.get("seedStep", 10))
        if n_pairs > 1 and step == 0:
            raise RunValidationError(f"Legacy run '{run_label}': config_used has invalid seedStep=0")
        base_a, base_b = int(cfg.get("baseSeedA", 7001)), int(cfg.get("baseSeedB", 8001))
        ep_team = int(cfg["episodesPerTeam"])
        for K in k_list:
            chaos_p = (K - 1) / K
            lvs = sorted(set([float(x) for x in cfg["noiseLevels"]] + [chaos_p]))
            for idx in range(n_pairs):
                expected_slots[(K, idx)] = {
                    "K": K,
                    "pairIndex": idx,
                    "seedA": base_a + idx * step,
                    "seedB": base_b + idx * step,
                    "episodesPerTeam": ep_team,
                    "levels": lvs,
                }
    else:
        raise RunValidationError(f"Experiment type {expected_experiment!r} requires v2 run_manifest.json (not legacy_readonly).")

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
        elif expected_experiment == "ablation":
            uid = (r["K"], r["method"], r["pairIndex"])
            cond = (r["K"], r["method"])
            seeds = (r["seedA"], r["seedB"])
        elif expected_experiment == "population":
            uid = (r["K"], r["mode"], r["groupIndex"])
            cond = (r["K"], r["mode"])
            seeds = (r["seedPop1"], r["seedPop2"])
        elif expected_experiment == "noise":
            uid = (r["K"], r["pairIndex"])
            cond = (r["K"], str(r.get("method", "noise")))
            seeds = (r["seedA"], r["seedB"])
        else:
            raise RunValidationError(f"Unsupported legacy experiment type: {expected_experiment!r}")

        if uid not in expected_slots:
            raise RunValidationError(f"Legacy run '{run_label}' record '{key}': unexpected slot {uid} not in config_used plan")
        if uid in seen_ids:
            raise RunValidationError(f"Legacy run '{run_label}' duplicate record identity {uid} at '{key}'")
        seen_ids.add(uid)
        slot = expected_slots[uid]

        if expected_experiment in ("pair_swap", "ablation"):
            _check_field(key, "seedA", r.get("seedA"), slot["seedA"])
            _check_field(key, "seedB", r.get("seedB"), slot["seedB"])
            _check_field(key, "episodesPerTeam", r.get("episodesPerTeam"), slot["episodesPerTeam"])
            validate_record_config(key, r, slot["K"], slot["trainer"], expected_algo=None)
            validate_mc_block(key, r, slot["mcEvalEpisodes"])
            validate_pair_trajectories(
                key,
                r,
                slot["K"],
                slot["trainCheckpoints"],
                slot.get("readaptEpisodes", 0),
                slot.get("readaptCheckpoints", []),
                noise_p=float(slot["trainer"].get("noiseP", 0.0)),
            )
            validate_pair_swap_math(key, r)
        elif expected_experiment == "population":
            _check_field(key, "seedPop1", r.get("seedPop1"), slot["seedPop1"])
            _check_field(key, "seedPop2", r.get("seedPop2"), slot["seedPop2"])
            _check_field(key, "episodesPerAgent", r.get("episodesPerAgent"), slot["episodesPerAgent"])
            _check_field(key, "N", r.get("N"), slot["N"])
        elif expected_experiment == "noise":
            _check_field(key, "seedA", r.get("seedA"), slot["seedA"])
            _check_field(key, "seedB", r.get("seedB"), slot["seedB"])
            _check_field(key, "episodesPerTeam", r.get("episodesPerTeam"), slot["episodesPerTeam"])
            lvs = r.get("levels")
            if not isinstance(lvs, list) or len(lvs) != len(slot["levels"]):
                raise RunValidationError(f"Legacy run '{run_label}' record '{key}': levels length expected {len(slot['levels'])}")

        s_set = seen_seeds_by_cond.setdefault(cond, set())
        if seeds in s_set:
            raise RunValidationError(f"Legacy run '{run_label}' duplicate seed pair {seeds} in condition {cond} at '{key}'")
        s_set.add(seeds)

    if len(algos) > 1:
        raise RunValidationError(f"Legacy run '{run_label}' mixes algoVersions: {sorted(algos)}")
    if not allow_multiple_methods and len(methods) > 1:
        raise RunValidationError(f"Legacy run '{run_label}' mixes multiple methods: {sorted(methods)}")

    missing_slots = sorted(set(expected_slots.keys()) - seen_ids)
    if missing_slots:
        raise RunValidationError(
            f"Legacy run '{run_label}' is incomplete: found {len(seen_ids)}/{len(expected_slots)} expected records "
            f"(first missing slot: {missing_slots[0]!r})"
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
    """Unified report validation entrypoint: detects format strictly (never silently downgrades v2 runs)."""
    if not run_dir.exists() or not run_dir.is_dir():
        raise RunValidationError(f"Required run directory not found: '{run_label}'")
    res_path = run_dir / "results.json"
    if not res_path.exists():
        raise RunValidationError(f"Missing results.json in run directory: '{run_label}'")
    peek = json.loads(res_path.read_text(encoding="utf-8"))
    if (run_dir / "run_manifest.json").exists() or is_v2_run_data(peek):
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
