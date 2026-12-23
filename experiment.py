"""
SignalLab Offline Experiment Runner (v0.4.0 — Q14/Q15/Q19 hardened).
Usage:
  python experiment.py --mode main --config configs/main.json --run-dir runs/008 --minutes 20 --resume
  python experiment.py --mode population --config configs/population.json --run-dir runs/005_full --minutes 20 --resume
  python experiment.py --mode noise --config configs/noise.json --run-dir runs/006 --minutes 20 --resume
  python experiment.py --mode forgetting --config configs/forgetting.json --run-dir runs/009 --minutes 20 --resume

Guarantees:
- Explicit engine/algorithm versioning (py-ref-v1 canonical reference, py-fast-v2 legacy compat).
- Strict per-directory run identity binding via run_manifest.json saved atomically BEFORE batch 0.
- Refuses non-resume overwrite of non-empty directories, refuses appending to legacy unmanifested
  historical directories, and refuses --resume on ANY result-affecting parameter drift (zero files touched).
- Single thread, CPU only, bounded per-invocation wall-clock (--minutes), atomic writes,
  and safe early exit when root STOP_REQUESTED is present (never deletes it).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
import signallab_py as slp

STOP_FILE = ROOT / "STOP_REQUESTED"
RUN_MANIFEST_SCHEMA = "signallab.run.v2"
ALLOWED_MODES = ("smoke", "ablation", "main", "population", "noise", "forgetting")


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def canonical_hash(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def normalize_trainer_spec(raw: Dict[str, Any], algo_version: str) -> Dict[str, Any]:
    merged = slp.merge_config({**raw, "K": raw.get("K", 8), "algoVersion": algo_version})
    # Exclude K from shared trainer template when K varies across KList; keep K explicit per mode
    out = dict(merged)
    out.pop("K", None)
    return out


def build_run_manifest(mode: str, cfg_doc: Dict[str, Any], algo_version: str) -> Dict[str, Any]:
    if mode not in ALLOWED_MODES:
        raise ValueError(f"Unsupported mode: {mode}")
    if algo_version not in slp.SUPPORTED_ALGO_VERSIONS:
        raise ValueError(f"Unsupported algoVersion: {algo_version}")

    if mode in ("smoke", "main"):
        k_list = [int(k) for k in cfg_doc["KList"]]
        n_pairs = int(cfg_doc["numSeedPairs"])
        effective_spec = {
            "methodName": str(cfg_doc["methodName"]),
            "KList": k_list,
            "numSeedPairs": n_pairs,
            "baseSeedA": int(cfg_doc.get("baseSeedA", 1001)),
            "baseSeedB": int(cfg_doc.get("baseSeedB", 2001)),
            "seedStep": int(cfg_doc.get("seedStep", 10)),
            "episodesPerTeam": int(cfg_doc["episodesPerTeam"]),
            "trainCheckpoints": [int(x) for x in cfg_doc.get("trainCheckpoints", [])],
            "readaptEpisodes": int(cfg_doc.get("readaptEpisodes", 0)),
            "readaptCheckpoints": [int(x) for x in cfg_doc.get("readaptCheckpoints", [])],
            "mcEvalEpisodes": int(cfg_doc.get("mcEvalEpisodes", 2000)),
            "trainer": normalize_trainer_spec(cfg_doc["trainer"], algo_version),
        }
        expected_count = len(k_list) * n_pairs
    elif mode == "ablation":
        k_list = [int(k) for k in cfg_doc["KList"]]
        n_pairs = int(cfg_doc["numSeedPairs"])
        variants = [
            {
                "name": str(v["name"]),
                "trainer": normalize_trainer_spec(v["trainer"], algo_version),
            }
            for v in cfg_doc["variants"]
        ]
        effective_spec = {
            "KList": k_list,
            "numSeedPairs": n_pairs,
            "baseSeedA": int(cfg_doc.get("baseSeedA", 3001)),
            "baseSeedB": int(cfg_doc.get("baseSeedB", 4001)),
            "seedStep": int(cfg_doc.get("seedStep", 10)),
            "episodesPerTeam": int(cfg_doc["episodesPerTeam"]),
            "trainCheckpoints": [int(x) for x in cfg_doc.get("trainCheckpoints", [])],
            "mcEvalEpisodes": int(cfg_doc.get("mcEvalEpisodes", 1000)),
            "variants": variants,
        }
        expected_count = len(variants) * len(k_list) * n_pairs
    elif mode == "population":
        k_list = [int(k) for k in cfg_doc["KList"]]
        modes = [str(m) for m in cfg_doc.get("modes", ["fixed", "rotating"])]
        n_groups = int(cfg_doc["numGroups"])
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
        effective_spec = {
            "methodName": str(cfg_doc.get("methodName", "noise")),
            "KList": k_list,
            "noiseLevels": [float(x) for x in cfg_doc["noiseLevels"]],
            "episodesPerTeam": int(cfg_doc["episodesPerTeam"]),
            "numSeedPairs": n_pairs,
            "baseSeedA": int(cfg_doc.get("baseSeedA", 7001)),
            "baseSeedB": int(cfg_doc.get("baseSeedB", 8001)),
            "seedStep": int(cfg_doc.get("seedStep", 10)),
            "trainer": normalize_trainer_spec(cfg_doc["trainer"], algo_version),
        }
        expected_count = len(k_list) * n_pairs
    elif mode == "forgetting":
        n_pairs = int(cfg_doc["numSeedPairs"])
        effective_spec = {
            "methodName": str(cfg_doc.get("methodName", "paired_forgetting_study")),
            "K": int(cfg_doc.get("K", 8)),
            "numSeedPairs": n_pairs,
            "baseSeedA": int(cfg_doc["baseSeedA"]),
            "baseSeedB": int(cfg_doc["baseSeedB"]),
            "seedStep": int(cfg_doc.get("seedStep", 10)),
            "pretrainEpisodes": int(cfg_doc["pretrainEpisodes"]),
            "readaptEpisodes": int(cfg_doc["readaptEpisodes"]),
            "checkpoints": [int(x) for x in cfg_doc["checkpoints"]],
            "decayFactor": float(cfg_doc["decayFactor"]),
            "decayUntilEpisodes": int(cfg_doc["decayUntilEpisodes"]),
            "directions": [str(d) for d in cfg_doc.get("directions", ["AB", "BA"])],
            "trainer": normalize_trainer_spec(cfg_doc["trainer"], algo_version),
        }
        expected_count = n_pairs
    else:
        raise ValueError(f"Unhandled mode: {mode}")

    identity_core = {
        "mode": mode,
        "engine": "python",
        "algoVersion": algo_version,
        "seedDerivationRule": slp.SEED_DERIVATION_RULE,
        "effectiveSpec": effective_spec,
    }
    plan_hash = canonical_hash(identity_core)
    return {
        "schemaVersion": RUN_MANIFEST_SCHEMA,
        "createdAt": now_iso(),
        "mode": mode,
        "engine": "python",
        "algoVersion": algo_version,
        "seedDerivationRule": slp.SEED_DERIVATION_RULE,
        "provenance": slp.get_engine_provenance(algo_version),
        "planHash": plan_hash,
        "expectedRecordCount": expected_count,
        "effectiveSpec": effective_spec,
    }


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


def prepare_and_guard_run_dir(
    run_dir: Path,
    manifest: Dict[str, Any],
    cfg_doc: Dict[str, Any],
    resume: bool,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Validate run directory identity BEFORE writing any file.
    Raises SystemExit(2) on any conflict without modifying existing files.
    """
    results_path = run_dir / "results.json"
    manifest_path = run_dir / "run_manifest.json"
    has_existing = results_path.exists() or manifest_path.exists()

    if has_existing and not resume:
        print(
            f"[ERROR] Run directory '{run_dir}' already contains existing experiment data.\n"
            f"        Refusing to overwrite without --resume. Pass --resume with the exact matching config,\n"
            f"        or specify a new unused --run-dir.",
            file=sys.stderr,
        )
        raise SystemExit(2)

    if results_path.exists() and not manifest_path.exists():
        print(
            f"[ERROR] Run directory '{run_dir}' is a legacy historical run without run_manifest.json.\n"
            f"        Historical runs are strictly read-only. Create a new numbered --run-dir instead.",
            file=sys.stderr,
        )
        raise SystemExit(2)

    if manifest_path.exists():
        existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing_manifest.get("planHash") != manifest["planHash"]:
            diffs = []
            for field in ("mode", "engine", "algoVersion", "seedDerivationRule"):
                if existing_manifest.get(field) != manifest.get(field):
                    diffs.append(f"{field}: {existing_manifest.get(field)!r} -> {manifest.get(field)!r}")
            diffs.extend(diff_dicts(existing_manifest.get("effectiveSpec", {}), manifest["effectiveSpec"], "effectiveSpec"))
            print(
                f"[ERROR] Run identity conflict in '{run_dir}'! Refusing to mix different experiments.\n"
                f"        Existing planHash: {existing_manifest.get('planHash', '<none>')[:16]}\n"
                f"        New      planHash: {manifest['planHash'][:16]}\n"
                f"        Differences:\n          - " + "\n          - ".join(diffs[:12]) + "\n"
                f"        Use a new --run-dir for the modified experiment.",
                file=sys.stderr,
            )
            raise SystemExit(2)

        if results_path.exists():
            store = json.loads(results_path.read_text(encoding="utf-8"))
        else:
            store = create_empty_store(existing_manifest)
        return existing_manifest, store

    # Fresh directory: atomically persist normalized run_manifest.json and config_used.json BEFORE batch 0
    run_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(manifest_path, manifest)
    atomic_write_json(run_dir / "config_used.json", {**cfg_doc, "_effectiveSpec": manifest["effectiveSpec"], "_algoVersion": manifest["algoVersion"], "_planHash": manifest["planHash"]})
    store = create_empty_store(manifest)
    return manifest, store


def create_empty_store(manifest: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "schemaVersion": RUN_MANIFEST_SCHEMA,
        "mode": manifest["mode"],
        "engine": manifest["engine"],
        "algoVersion": manifest["algoVersion"],
        "planHash": manifest["planHash"],
        "provenance": manifest["provenance"],
        "createdAt": now_iso(),
        "updatedAt": now_iso(),
        "records": {},
        "canonicalDemo": None,
        "mistranslationReplay": None,
    }


def save_store(run_dir: Path, store: Dict[str, Any]) -> None:
    store["updatedAt"] = now_iso()
    atomic_write_json(run_dir / "results.json", store)


def should_stop(deadline_mono: float) -> Tuple[bool, str]:
    if STOP_FILE.exists():
        return True, "STOP_REQUESTED file detected (preserved untouched)"
    if time.monotonic() >= deadline_mono:
        return True, "Invocation time budget (--minutes) reached"
    return False, ""


def run_single_pair_experiment(
    K: int,
    pair_idx: int,
    seed_a: int,
    seed_b: int,
    method_name: str,
    trainer_cfg_raw: Dict[str, Any],
    algo_version: str,
    episodes_per_team: int,
    train_checkpoints: List[int],
    readapt_episodes: int,
    readapt_checkpoints: List[int],
    mc_eval_episodes: int,
    keep_demo_checkpoints: bool = False,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    t0 = time.perf_counter()
    cfg = slp.merge_config({**trainer_cfg_raw, "K": K, "algoVersion": algo_version})
    team_a = slp.create_pair_state(seed_a, "A", cfg)
    team_b = slp.create_pair_state(seed_b, "B", cfg)

    curve_a = slp.train_pair_to_episodes(team_a, episodes_per_team, cfg, train_checkpoints, keep_logits=keep_demo_checkpoints)
    curve_b = slp.train_pair_to_episodes(team_b, episodes_per_team, cfg, train_checkpoints, keep_logits=keep_demo_checkpoints)

    cross = slp.compute_cross_team_matrix(team_a, team_b, cfg["noiseP"])
    SA = slp.softmax_matrix(team_a["sender"]["logits"])
    RA = slp.softmax_matrix(team_a["receiver"]["logits"])
    SB = slp.softmax_matrix(team_b["sender"]["logits"])
    RB = slp.softmax_matrix(team_b["receiver"]["logits"])
    diag_a = slp.compute_protocol_diagnostics(SA, RA, cfg["noiseP"])
    diag_b = slp.compute_protocol_diagnostics(SB, RB, cfg["noiseP"])

    eval_rng = slp.PRNG(slp.derive_seed(f"{seed_a}-{seed_b}-K{K}", "mc-eval"))
    mc = {
        "AA": slp.sample_accuracy(SA, RA, mc_eval_episodes, eval_rng, cfg["noiseP"]),
        "BB": slp.sample_accuracy(SB, RB, mc_eval_episodes, eval_rng, cfg["noiseP"]),
        "AB": slp.sample_accuracy(SA, RB, mc_eval_episodes, eval_rng, cfg["noiseP"]),
        "BA": slp.sample_accuracy(SB, RA, mc_eval_episodes, eval_rng, cfg["noiseP"]),
    }

    readapt_data = None
    if readapt_episodes > 0:
        ra_cfg = slp.merge_config({**trainer_cfg_raw, "K": K, "algoVersion": algo_version})
        ab_clone = slp.create_readapt_state(team_a["sender"], team_b["receiver"], seed_a * 31 + seed_b, "AB")
        ba_clone = slp.create_readapt_state(team_b["sender"], team_a["receiver"], seed_b * 31 + seed_a, "BA")
        scratch = slp.create_pair_state(seed_a * 17 + seed_b * 13 + 7, "Scratch", ra_cfg)

        ab_curve = slp.train_pair_to_episodes(ab_clone, readapt_episodes, ra_cfg, readapt_checkpoints)
        ba_curve = slp.train_pair_to_episodes(ba_clone, readapt_episodes, ra_cfg, readapt_checkpoints)
        sc_curve = slp.train_pair_to_episodes(scratch, readapt_episodes, ra_cfg, readapt_checkpoints)
        readapt_data = {
            "checkpoints": readapt_checkpoints,
            "AB": [{"episodes": x["episodes"], "analytical": x["analyticalAccuracy"], "greedy": x["greedyAccuracy"]} for x in ab_curve],
            "BA": [{"episodes": x["episodes"], "analytical": x["analyticalAccuracy"], "greedy": x["greedyAccuracy"]} for x in ba_curve],
            "scratch": [{"episodes": x["episodes"], "analytical": x["analyticalAccuracy"], "greedy": x["greedyAccuracy"]} for x in sc_curve],
        }

    assert slp.compute_cross_team_matrix(team_a, team_b, cfg["noiseP"])["AA"] == cross["AA"]
    mistranslation = slp.find_most_interesting_mistranslation(team_a, team_b)
    elapsed = time.perf_counter() - t0

    record = {
        "experiment": "pair_swap",
        "method": method_name,
        "algoVersion": algo_version,
        "K": K,
        "pairIndex": pair_idx,
        "seedA": seed_a,
        "seedB": seed_b,
        "episodesPerTeam": episodes_per_team,
        "mcEvalEpisodes": mc_eval_episodes,
        "config": cfg,
        "elapsedSeconds": round(elapsed, 4),
        "cross": cross,
        "mc": {k: {"sampledAccuracy": v["sampledAccuracy"], "hits": v["hits"], "total": v["total"], "se": v["standardError"]} for k, v in mc.items()},
        "diagnostics": {
            "A": {k: diag_a[k] for k in ("analyticalAccuracy", "greedyAccuracy", "activeSymbols", "effectiveSymbols", "mutualInfoBits", "senderEntropyBits", "receiverEntropyBits", "symbolUsage")},
            "B": {k: diag_b[k] for k in ("analyticalAccuracy", "greedyAccuracy", "activeSymbols", "effectiveSymbols", "mutualInfoBits", "senderEntropyBits", "receiverEntropyBits", "symbolUsage")},
        },
        "trainCurve": [
            {
                "episodes": curve_a[i]["episodes"],
                "A_analytical": curve_a[i]["analyticalAccuracy"],
                "B_analytical": curve_b[i]["analyticalAccuracy"],
                "ownMean": (curve_a[i]["analyticalAccuracy"] + curve_b[i]["analyticalAccuracy"]) / 2.0,
                "activeMean": (curve_a[i]["activeSymbols"] + curve_b[i]["activeSymbols"]) / 2.0,
                "effectiveMean": (curve_a[i]["effectiveSymbols"] + curve_b[i]["effectiveSymbols"]) / 2.0,
                "miMean": (curve_a[i]["mutualInfoBits"] + curve_b[i]["mutualInfoBits"]) / 2.0,
            }
            for i in range(len(curve_a))
        ],
        "readapt": readapt_data,
        "mistranslation": mistranslation,
    }

    demo_payload = None
    replay_payload = None
    if keep_demo_checkpoints:
        cp_list = [
            {
                "episodes": curve_a[i]["episodes"],
                "teamASenderLogits": curve_a[i]["senderLogits"],
                "teamAReceiverLogits": curve_a[i]["receiverLogits"],
                "teamBSenderLogits": curve_b[i]["senderLogits"],
                "teamBReceiverLogits": curve_b[i]["receiverLogits"],
            }
            for i in range(len(curve_a))
        ]
        demo_payload = slp.export_experiment_payload(
            seed_a=seed_a,
            seed_b=seed_b,
            cfg=cfg,
            team_a=team_a,
            team_b=team_b,
            checkpoints=cp_list,
            active_pairing="AA",
            meta={
                "selectionRule": "Pre-registered first seed pair (pairIndex=0, seedA=1001, seedB=2001, K=8); not cherry-picked.",
                "method": method_name,
                "algoVersion": algo_version,
                "episodesPerTeam": episodes_per_team,
            },
            exported_at=now_iso(),
        )
        replay_payload = {
            "sourceRule": "Highest-confidence systematic cross-team collision from canonical seed pair (seedA=1001, seedB=2001, K=8)",
            "seedA": seed_a,
            "seedB": seed_b,
            "K": K,
            "algoVersion": algo_version,
            "event": mistranslation,
            "crossMatrix": cross,
            "teamA_S_targetRow": SA[mistranslation["targetClass"]],
            "teamA_R_symbolRow": RA[mistranslation["symbolId"]],
            "teamB_S_wrongClassRow": SB[mistranslation["wrongChoiceClass"]],
            "teamB_R_symbolRow": RB[mistranslation["symbolId"]],
        }

    return record, demo_payload, replay_payload


def run_smoke_or_main(args: argparse.Namespace, manifest: Dict[str, Any], store: Dict[str, Any], run_dir: Path, deadline_mono: float) -> int:
    spec = manifest["effectiveSpec"]
    plan_hash = manifest["planHash"][:12]
    algo_version = manifest["algoVersion"]
    method_name = spec["methodName"]
    k_list = spec["KList"]
    n_pairs = spec["numSeedPairs"]
    base_a = spec["baseSeedA"]
    base_b = spec["baseSeedB"]
    step = spec["seedStep"]

    completed_this_run = 0
    skipped = 0

    for K in k_list:
        for idx in range(n_pairs):
            seed_a = base_a + idx * step
            seed_b = base_b + idx * step
            key = f"{args.mode}|{method_name}|{algo_version}|{plan_hash}|K{K}|pair{idx}|s{seed_a}_{seed_b}"
            if args.resume and key in store["records"]:
                skipped += 1
                continue
            stop, reason = should_stop(deadline_mono)
            if stop:
                save_store(run_dir, store)
                print(f"[STOP] {reason}. Completed {completed_this_run}, skipped {skipped}, total stored {len(store['records'])}/{manifest['expectedRecordCount']}.")
                return 0

            is_canonical = (K == 8 and idx == 0)
            rec, demo, replay = run_single_pair_experiment(
                K=K,
                pair_idx=idx,
                seed_a=seed_a,
                seed_b=seed_b,
                method_name=method_name,
                trainer_cfg_raw=spec["trainer"],
                algo_version=algo_version,
                episodes_per_team=spec["episodesPerTeam"],
                train_checkpoints=spec["trainCheckpoints"],
                readapt_episodes=spec["readaptEpisodes"],
                readapt_checkpoints=spec["readaptCheckpoints"],
                mc_eval_episodes=spec["mcEvalEpisodes"],
                keep_demo_checkpoints=is_canonical,
            )
            store["records"][key] = rec
            if is_canonical and demo is not None:
                store["canonicalDemo"] = demo
                store["mistranslationReplay"] = replay
            save_store(run_dir, store)
            completed_this_run += 1
            print(
                f"[{args.mode}:{algo_version}] K={K} pair={idx} ({seed_a}/{seed_b}) | "
                f"own={rec['cross']['ownMean']*100:.1f}% cross={rec['cross']['crossMean']*100:.1f}% "
                f"active={0.5*(rec['diagnostics']['A']['activeSymbols']+rec['diagnostics']['B']['activeSymbols']):.1f}/{K} "
                f"({rec['elapsedSeconds']:.2f}s)"
            )

    print(f"[DONE] mode={args.mode} algo={algo_version} run_dir={run_dir} | newly_run={completed_this_run}, skipped={skipped}, total={len(store['records'])}")
    return 0


def run_ablation(args: argparse.Namespace, manifest: Dict[str, Any], store: Dict[str, Any], run_dir: Path, deadline_mono: float) -> int:
    spec = manifest["effectiveSpec"]
    plan_hash = manifest["planHash"][:12]
    algo_version = manifest["algoVersion"]
    completed_this_run = 0
    skipped = 0

    for var in spec["variants"]:
        v_name = var["name"]
        t_cfg = var["trainer"]
        for K in spec["KList"]:
            for idx in range(spec["numSeedPairs"]):
                seed_a = spec["baseSeedA"] + idx * spec["seedStep"]
                seed_b = spec["baseSeedB"] + idx * spec["seedStep"]
                key = f"ablation|{v_name}|{algo_version}|{plan_hash}|K{K}|pair{idx}|s{seed_a}_{seed_b}"
                if args.resume and key in store["records"]:
                    skipped += 1
                    continue
                stop, reason = should_stop(deadline_mono)
                if stop:
                    save_store(run_dir, store)
                    print(f"[STOP] {reason}. Completed {completed_this_run}, skipped {skipped}.")
                    return 0
                rec, _, _ = run_single_pair_experiment(
                    K=K,
                    pair_idx=idx,
                    seed_a=seed_a,
                    seed_b=seed_b,
                    method_name=v_name,
                    trainer_cfg_raw=t_cfg,
                    algo_version=algo_version,
                    episodes_per_team=spec["episodesPerTeam"],
                    train_checkpoints=spec["trainCheckpoints"],
                    readapt_episodes=0,
                    readapt_checkpoints=[],
                    mc_eval_episodes=spec["mcEvalEpisodes"],
                    keep_demo_checkpoints=False,
                )
                rec["experiment"] = "ablation"
                store["records"][key] = rec
                save_store(run_dir, store)
                completed_this_run += 1
                print(
                    f"[ablation:{algo_version}] {v_name:18s} K={K} pair={idx} | "
                    f"own={rec['cross']['ownMean']*100:5.1f}% cross={rec['cross']['crossMean']*100:5.1f}% "
                    f"({rec['elapsedSeconds']:.2f}s)"
                )

    print(f"[DONE] mode=ablation algo={algo_version} run_dir={run_dir} | newly_run={completed_this_run}, skipped={skipped}, total={len(store['records'])}")
    return 0


def run_population(args: argparse.Namespace, manifest: Dict[str, Any], store: Dict[str, Any], run_dir: Path, deadline_mono: float) -> int:
    spec = manifest["effectiveSpec"]
    plan_hash = manifest["planHash"][:12]
    algo_version = manifest["algoVersion"]
    completed_this_run = 0
    skipped = 0

    for K in spec["KList"]:
        cfg = slp.merge_config({**spec["trainer"], "K": K, "algoVersion": algo_version})
        for mode in spec["modes"]:
            for g in range(spec["numGroups"]):
                seed1 = spec["baseSeed"] + g * 100 + 1
                seed2 = spec["baseSeed"] + g * 100 + 2
                key = f"population|{mode}|{algo_version}|{plan_hash}|K{K}|group{g}|s{seed1}_{seed2}"
                if args.resume and key in store["records"]:
                    skipped += 1
                    continue
                stop, reason = should_stop(deadline_mono)
                if stop:
                    save_store(run_dir, store)
                    print(f"[STOP] {reason}. Completed {completed_this_run}, skipped {skipped}.")
                    return 0

                t0 = time.perf_counter()
                pop1 = slp.create_population(seed1, "P1", mode, spec["N"], spec["degree"], cfg)
                pop2 = slp.create_population(seed2, "P2", mode, spec["N"], spec["degree"], cfg)
                slp.train_population_to_episodes_per_agent(pop1, spec["episodesPerAgent"], cfg)
                slp.train_population_to_episodes_per_agent(pop2, spec["episodesPerAgent"], cfg)
                ev = slp.evaluate_population_group(pop1, pop2, cfg["noiseP"])
                elapsed = time.perf_counter() - t0

                store["records"][key] = {
                    "experiment": "population",
                    "method": spec["methodName"],
                    "algoVersion": algo_version,
                    "mode": mode,
                    "K": K,
                    "N": spec["N"],
                    "degree": pop1["degree"],
                    "groupIndex": g,
                    "seedPop1": seed1,
                    "seedPop2": seed2,
                    "episodesPerAgent": spec["episodesPerAgent"],
                    "elapsedSeconds": round(elapsed, 4),
                    "metrics": ev,
                }
                save_store(run_dir, store)
                completed_this_run += 1
                print(
                    f"[pop:{algo_version}] K={K} {mode:8s} group={g:2d} | "
                    f"seen={ev['seenWithin']*100:5.1f}% heldOut={ev['heldOutWithin']*100:5.1f}% "
                    f"crossPop={ev['crossPopulation']*100:5.1f}% ({elapsed:.2f}s)"
                )

    print(f"[DONE] mode=population algo={algo_version} run_dir={run_dir} | newly_run={completed_this_run}, skipped={skipped}, total={len(store['records'])}")
    return 0


def run_noise(args: argparse.Namespace, manifest: Dict[str, Any], store: Dict[str, Any], run_dir: Path, deadline_mono: float) -> int:
    spec = manifest["effectiveSpec"]
    plan_hash = manifest["planHash"][:12]
    algo_version = manifest["algoVersion"]
    completed_this_run = 0
    skipped = 0

    for K in spec["KList"]:
        chaos_p = (K - 1) / K
        levels = sorted(set(list(spec["noiseLevels"]) + [chaos_p]))
        for idx in range(spec["numSeedPairs"]):
            seed_a = spec["baseSeedA"] + idx * spec["seedStep"]
            seed_b = spec["baseSeedB"] + idx * spec["seedStep"]
            key = f"noise|{algo_version}|{plan_hash}|K{K}|pair{idx}|s{seed_a}_{seed_b}"
            if args.resume and key in store["records"]:
                skipped += 1
                continue
            stop, reason = should_stop(deadline_mono)
            if stop:
                save_store(run_dir, store)
                print(f"[STOP] {reason}. Completed {completed_this_run}, skipped {skipped}.")
                return 0

            t0 = time.perf_counter()
            clean_cfg = slp.merge_config({**spec["trainer"], "K": K, "noiseP": 0.0, "algoVersion": algo_version})
            clean_a = slp.create_pair_state(seed_a, "A", clean_cfg)
            clean_b = slp.create_pair_state(seed_b, "B", clean_cfg)
            slp.train_pair_to_episodes(clean_a, spec["episodesPerTeam"], clean_cfg)
            slp.train_pair_to_episodes(clean_b, spec["episodesPerTeam"], clean_cfg)

            rows = []
            for p_val in levels:
                clean_eval = slp.compute_cross_team_matrix(clean_a, clean_b, p_val)
                if p_val == 0.0:
                    noisy_eval_at_p = clean_eval
                    noisy_eval_at_0 = clean_eval
                else:
                    n_cfg = slp.merge_config({**spec["trainer"], "K": K, "noiseP": p_val, "algoVersion": algo_version})
                    na = slp.create_pair_state(seed_a, "A", n_cfg)
                    nb = slp.create_pair_state(seed_b, "B", n_cfg)
                    slp.train_pair_to_episodes(na, spec["episodesPerTeam"], n_cfg)
                    slp.train_pair_to_episodes(nb, spec["episodesPerTeam"], n_cfg)
                    noisy_eval_at_p = slp.compute_cross_team_matrix(na, nb, p_val)
                    noisy_eval_at_0 = slp.compute_cross_team_matrix(na, nb, 0.0)

                if abs(p_val - chaos_p) < 1e-12:
                    assert abs(clean_eval["ownMean"] - 0.125) < 1e-12
                    assert abs(noisy_eval_at_p["ownMean"] - 0.125) < 1e-12

                rows.append(
                    {
                        "noiseP": p_val,
                        "isChaosBound": abs(p_val - chaos_p) < 1e-12,
                        "cleanTrain_testP_own": clean_eval["ownMean"],
                        "cleanTrain_testP_cross": clean_eval["crossMean"],
                        "noiseTrain_testP_own": noisy_eval_at_p["ownMean"],
                        "noiseTrain_testP_cross": noisy_eval_at_p["crossMean"],
                        "noiseTrain_test0_own": noisy_eval_at_0["ownMean"],
                    }
                )

            elapsed = time.perf_counter() - t0
            store["records"][key] = {
                "experiment": "noise",
                "method": spec["methodName"],
                "algoVersion": algo_version,
                "K": K,
                "pairIndex": idx,
                "seedA": seed_a,
                "seedB": seed_b,
                "episodesPerTeam": spec["episodesPerTeam"],
                "elapsedSeconds": round(elapsed, 4),
                "levels": rows,
            }
            save_store(run_dir, store)
            completed_this_run += 1
            print(f"[noise:{algo_version}] K={K} pair={idx:2d} ({elapsed:.2f}s)")

    print(f"[DONE] mode=noise algo={algo_version} run_dir={run_dir} | newly_run={completed_this_run}, skipped={skipped}, total={len(store['records'])}")
    return 0


def train_readapt_with_optional_decay(
    pair_state: Dict[str, Any],
    target_ep: int,
    cfg: Dict[str, Any],
    checkpoints: List[int],
    decay_factor: float = 1.0,
    decay_until: int = 0,
) -> List[Dict[str, Any]]:
    targets = sorted(checkpoints)
    recorded: List[Dict[str, Any]] = []
    next_idx = 0

    def maybe_record() -> None:
        nonlocal next_idx
        while next_idx < len(targets) and pair_state["episodes"] >= targets[next_idx]:
            S = slp.softmax_matrix(pair_state["sender"]["logits"])
            R = slp.softmax_matrix(pair_state["receiver"]["logits"])
            recorded.append(
                {
                    "episodes": pair_state["episodes"],
                    "analytical": slp.compute_analytical_accuracy(S, R, cfg["noiseP"]),
                    "greedy": slp.compute_greedy_accuracy(S, R, cfg["noiseP"]),
                }
            )
            next_idx += 1

    maybe_record()
    while pair_state["episodes"] < target_ep:
        if decay_factor < 1.0 and pair_state["episodes"] < decay_until:
            for row in pair_state["sender"]["logits"]:
                for j in range(len(row)):
                    row[j] *= decay_factor
            for row in pair_state["receiver"]["logits"]:
                for j in range(len(row)):
                    row[j] *= decay_factor
        slp.train_batch(pair_state, cfg)
        maybe_record()
    return recorded


def run_forgetting(args: argparse.Namespace, manifest: Dict[str, Any], store: Dict[str, Any], run_dir: Path, deadline_mono: float) -> int:
    """
    Q19 Paired Forgetting Study:
    - Fresh non-overlapping seeds A = baseSeedA + i*step, B = baseSeedB + i*step.
    - Same frozen pre-trained A and B cloned into BOTH directions AB and BA.
    - Within each (pair, direction), standard and decay-0.96 share the EXACT SAME initial trainRng state
      (method name is strictly a label and NEVER enters RNG seed derivation).
    """
    spec = manifest["effectiveSpec"]
    plan_hash = manifest["planHash"][:12]
    algo_version = manifest["algoVersion"]
    K = spec["K"]
    cfg = slp.merge_config({**spec["trainer"], "K": K, "algoVersion": algo_version})
    cps = spec["checkpoints"]
    decay_factor = spec["decayFactor"]
    decay_until = spec["decayUntilEpisodes"]
    completed_this_run = 0
    skipped = 0

    for idx in range(spec["numSeedPairs"]):
        seed_a = spec["baseSeedA"] + idx * spec["seedStep"]
        seed_b = spec["baseSeedB"] + idx * spec["seedStep"]
        key = f"forgetting|{spec['methodName']}|{algo_version}|{plan_hash}|K{K}|pair{idx}|s{seed_a}_{seed_b}"
        if args.resume and key in store["records"]:
            skipped += 1
            continue
        stop, reason = should_stop(deadline_mono)
        if stop:
            save_store(run_dir, store)
            print(f"[STOP] {reason}. Completed {completed_this_run}, skipped {skipped}.")
            return 0

        t0 = time.perf_counter()
        team_a = slp.create_pair_state(seed_a, "A", cfg)
        team_b = slp.create_pair_state(seed_b, "B", cfg)
        slp.train_pair_to_episodes(team_a, spec["pretrainEpisodes"], cfg)
        slp.train_pair_to_episodes(team_b, spec["pretrainEpisodes"], cfg)
        pre_cross = slp.compute_cross_team_matrix(team_a, team_b, cfg["noiseP"])

        dir_results: Dict[str, Any] = {}
        for direction in spec["directions"]:
            if direction == "AB":
                s_pol, r_pol = team_a["sender"], team_b["receiver"]
                dir_seed = seed_a * 31 + seed_b
            else:
                s_pol, r_pol = team_b["sender"], team_a["receiver"]
                dir_seed = seed_b * 31 + seed_a
            shared_rng_tag = f"readapt-{direction}"

            p_std = slp.create_readapt_state(s_pol, r_pol, dir_seed, direction, rng_tag=shared_rng_tag)
            p_dec = slp.create_readapt_state(s_pol, r_pol, dir_seed, direction, rng_tag=shared_rng_tag)
            assert p_std["trainRng"].get_state() == p_dec["trainRng"].get_state(), "Initial RNG states must match!"
            shared_init_rng = p_std["trainRng"].get_state()

            c_std = train_readapt_with_optional_decay(p_std, spec["readaptEpisodes"], cfg, cps, 1.0, 0)
            c_dec = train_readapt_with_optional_decay(p_dec, spec["readaptEpisodes"], cfg, cps, decay_factor, decay_until)
            dir_results[direction] = {
                "dirSeed": dir_seed,
                "sharedRngTag": shared_rng_tag,
                "sharedInitialRngState": shared_init_rng,
                "standard": c_std,
                "decay": c_dec,
            }

        scratch = slp.create_pair_state(seed_a * 17 + seed_b * 13 + 7, "Scratch", cfg)
        c_scratch = train_readapt_with_optional_decay(scratch, spec["readaptEpisodes"], cfg, cps, 1.0, 0)

        # Verify originals untouched
        assert slp.compute_cross_team_matrix(team_a, team_b, cfg["noiseP"])["AA"] == pre_cross["AA"]
        elapsed = time.perf_counter() - t0

        pair_std = []
        pair_dec = []
        for ci, ep in enumerate(cps):
            ms = sum(dir_results[d]["standard"][ci]["analytical"] for d in spec["directions"]) / len(spec["directions"])
            md = sum(dir_results[d]["decay"][ci]["analytical"] for d in spec["directions"]) / len(spec["directions"])
            pair_std.append({"episodes": ep, "analytical": ms})
            pair_dec.append({"episodes": ep, "analytical": md})

        i5k = cps.index(5000)
        i15k = cps.index(15000)
        store["records"][key] = {
            "experiment": "forgetting",
            "method": spec["methodName"],
            "algoVersion": algo_version,
            "K": K,
            "pairIndex": idx,
            "seedA": seed_a,
            "seedB": seed_b,
            "pretrainEpisodes": spec["pretrainEpisodes"],
            "readaptEpisodes": spec["readaptEpisodes"],
            "decayFactor": decay_factor,
            "decayUntilEpisodes": decay_until,
            "checkpoints": cps,
            "pretrainCross": pre_cross,
            "directions": dir_results,
            "pairMean": {"standard": pair_std, "decay": pair_dec},
            "scratch": c_scratch,
            "diff5000": pair_dec[i5k]["analytical"] - pair_std[i5k]["analytical"],
            "diff15000": pair_dec[i15k]["analytical"] - pair_std[i15k]["analytical"],
            "elapsedSeconds": round(elapsed, 4),
        }
        save_store(run_dir, store)
        completed_this_run += 1
        print(
            f"[forgetting:{algo_version}] pair={idx:2d} ({seed_a}/{seed_b}) | "
            f"@5k std={pair_std[i5k]['analytical']*100:5.1f}% dec={pair_dec[i5k]['analytical']*100:5.1f}% "
            f"(diff={((pair_dec[i5k]['analytical']-pair_std[i5k]['analytical'])*100):+5.1f}pp) | "
            f"@15k std={pair_std[i15k]['analytical']*100:5.1f}% dec={pair_dec[i15k]['analytical']*100:5.1f}% ({elapsed:.2f}s)"
        )

    print(f"[DONE] mode=forgetting algo={algo_version} run_dir={run_dir} | newly_run={completed_this_run}, skipped={skipped}, total={len(store['records'])}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="SignalLab offline experiment runner")
    parser.add_argument("--mode", choices=ALLOWED_MODES, default="smoke")
    parser.add_argument("--config", type=str, default="configs/baseline.json")
    parser.add_argument("--run-dir", type=str, default="runs/008")
    parser.add_argument("--minutes", type=float, default=15.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--algo-version", type=str, choices=slp.SUPPORTED_ALGO_VERSIONS, default=None)
    args = parser.parse_args()

    cfg_path = (ROOT / args.config) if not os.path.isabs(args.config) else Path(args.config)
    if not cfg_path.exists():
        print(f"[ERROR] Config file not found: {cfg_path}", file=sys.stderr)
        return 2
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg_doc = json.load(f)

    algo_version = args.algo_version or cfg_doc.get("algoVersion") or slp.DEFAULT_ALGO_VERSION
    manifest = build_run_manifest(args.mode, cfg_doc, algo_version)
    run_dir = (ROOT / args.run_dir) if not os.path.isabs(args.run_dir) else Path(args.run_dir)

    manifest, store = prepare_and_guard_run_dir(run_dir, manifest, cfg_doc, args.resume)
    deadline_mono = time.monotonic() + max(0.05, args.minutes) * 60.0

    if args.mode in ("smoke", "main"):
        return run_smoke_or_main(args, manifest, store, run_dir, deadline_mono)
    if args.mode == "ablation":
        return run_ablation(args, manifest, store, run_dir, deadline_mono)
    if args.mode == "population":
        return run_population(args, manifest, store, run_dir, deadline_mono)
    if args.mode == "noise":
        return run_noise(args, manifest, store, run_dir, deadline_mono)
    if args.mode == "forgetting":
        return run_forgetting(args, manifest, store, run_dir, deadline_mono)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
