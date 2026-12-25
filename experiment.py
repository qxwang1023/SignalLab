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
import run_validation as rv

STOP_FILE = ROOT / "STOP_REQUESTED"
RUN_MANIFEST_SCHEMA = rv.RUN_MANIFEST_SCHEMA
ALLOWED_MODES = (
    "smoke",
    "ablation",
    "main",
    "population",
    "noise",
    "forgetting",
    "forgetting_factorial",
    "forgetting_mechanisms",
    "retention_study",
)


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def canonical_hash(obj: Any) -> str:
    return rv.canonical_hash(obj)


def now_iso() -> str:
    return rv.now_iso()


def build_run_manifest(mode: str, cfg_doc: Dict[str, Any], algo_version: str) -> Dict[str, Any]:
    manifest = rv.build_run_manifest(mode, cfg_doc, algo_version)
    # Also eagerly verify expected plan (catches duplicate seed pairs / seedStep=0 before touching disk)
    rv.generate_expected_plan(manifest)
    return manifest


def prepare_and_guard_run_dir(
    run_dir: Path,
    manifest: Dict[str, Any],
    cfg_doc: Dict[str, Any],
    resume: bool,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Validate run directory identity, config_used, results top-level metadata, and every stored record
    BEFORE writing a single byte. Raises SystemExit(2) on any conflict without modifying existing files.
    """
    if run_dir.exists() and not run_dir.is_dir():
        print(f"[ERROR] Run path '{run_dir}' exists and is not a directory.", file=sys.stderr)
        raise SystemExit(2)

    results_path = run_dir / "results.json"
    manifest_path = run_dir / "run_manifest.json"
    dir_has_any_entries = run_dir.exists() and any(run_dir.iterdir())

    if dir_has_any_entries and not resume:
        print(
            f"[ERROR] Run directory '{run_dir}' already exists and is non-empty.\n"
            f"        Refusing to overwrite without --resume. Pass --resume with the exact matching config,\n"
            f"        or specify a new unused --run-dir.",
            file=sys.stderr,
        )
        raise SystemExit(2)

    if dir_has_any_entries and not manifest_path.exists():
        print(
            f"[ERROR] Run directory '{run_dir}' is non-empty and lacks run_manifest.json (legacy/historical directory).\n"
            f"        Historical runs are strictly read-only and never treated as empty. Use a new --run-dir.",
            file=sys.stderr,
        )
        raise SystemExit(2)

    if manifest_path.exists():
        try:
            existing_manifest, validated_data, _ = rv.validate_manifested_run(
                run_dir,
                expected_experiment=rv.mode_to_experiment_type(manifest["mode"]),
                require_complete=False,
                expected_manifest=manifest,
                allow_multiple_methods=(manifest["mode"] == "ablation"),
            )
        except rv.RunValidationError as exc:
            print(
                f"[ERROR] Run validation failed on '{run_dir}'; refusing to resume and leaving all files untouched.\n"
                f"        Reason: {exc}",
                file=sys.stderr,
            )
            raise SystemExit(2)

        if results_path.exists():
            store = validated_data
        else:
            store = create_empty_store(existing_manifest)
        return existing_manifest, store

    # Fresh empty directory: atomically persist normalized run_manifest.json, config_used.json,
    # AND empty results.json BEFORE batch 0 so a valid directory NEVER lacks results.json (Q46).
    run_dir.mkdir(parents=True, exist_ok=True)
    store = create_empty_store(manifest)
    atomic_write_json(manifest_path, manifest)
    atomic_write_json(
        run_dir / "config_used.json",
        {
            **cfg_doc,
            "_effectiveSpec": manifest["effectiveSpec"],
            "_algoVersion": manifest["algoVersion"],
            "_planHash": manifest["planHash"],
        },
    )
    atomic_write_json(results_path, store)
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
            elif direction == "BA":
                s_pol, r_pol = team_b["sender"], team_a["receiver"]
                dir_seed = seed_b * 31 + seed_a
            else:
                raise rv.RunValidationError(f"Unsupported direction {direction!r}; must be 'AB' or 'BA'.")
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


def train_factorial_condition_instrumented(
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

    n_b = 0
    sum_rew_g = 0.0
    sum_ent_g = 0.0
    sum_dec_d = 0.0
    sum_step = 0.0

    def maybe_record() -> None:
        nonlocal next_idx, n_b, sum_rew_g, sum_ent_g, sum_dec_d, sum_step
        while next_idx < len(targets) and pair_state["episodes"] >= targets[next_idx]:
            S = slp.softmax_matrix(pair_state["sender"]["logits"])
            R = slp.softmax_matrix(pair_state["receiver"]["logits"])
            ent = slp.compute_policy_entropy_stats(S, R)
            inv_n = (1.0 / n_b) if n_b > 0 else 0.0
            recorded.append(
                {
                    "episodes": pair_state["episodes"],
                    "analytical": slp.compute_analytical_accuracy(S, R, cfg["noiseP"]),
                    "greedy": slp.compute_greedy_accuracy(S, R, cfg["noiseP"]),
                    "senderEntropyNats": round(ent["senderEntropyNats"], 6),
                    "receiverEntropyNats": round(ent["receiverEntropyNats"], 6),
                    "weightedReceiverEntropyNats": round(ent["weightedReceiverEntropyNats"], 6),
                    "logitL2Norm": round(slp.matrix_l2_norm(pair_state["sender"]["logits"], pair_state["receiver"]["logits"]), 6),
                    "batchesInInterval": n_b,
                    "rewardGradNorm": round(sum_rew_g * inv_n, 6),
                    "entropyGradNorm": round(sum_ent_g * inv_n, 6),
                    "decayDeltaNorm": round(sum_dec_d * inv_n, 6),
                    "policyStepNorm": round(sum_step * inv_n, 6),
                }
            )
            n_b = 0
            sum_rew_g = 0.0
            sum_ent_g = 0.0
            sum_dec_d = 0.0
            sum_step = 0.0
            next_idx += 1

    maybe_record()
    while pair_state["episodes"] < target_ep:
        res = slp.train_batch_instrumented(pair_state, cfg, decay_factor=decay_factor, decay_until=decay_until)
        n_b += 1
        sum_rew_g += res["rewardGradNorm"]
        sum_ent_g += res["entropyGradNorm"]
        sum_dec_d += res["decayDeltaNorm"]
        sum_step += res["policyStepNorm"]
        maybe_record()
    return recorded


def run_forgetting_factorial(args: argparse.Namespace, manifest: Dict[str, Any], store: Dict[str, Any], run_dir: Path, deadline_mono: float) -> int:
    """
    Q27 2x2 Factorial Paired Forgetting Study:
    - Fresh non-overlapping seeds (default A=13001+10i, B=14001+10i, K=8, n=20).
    - Pretrains Team A & Team B for pretrainEpisodes (15,000) under py-ref-v1.
    - For BOTH directions (AB and BA), evaluates 4 conditions:
        1. swapped_standard: frozen swapped (S_i, R_j) clone, no decay
        2. swapped_decay:    exact same frozen swapped clone, early decay (0.96 for first 2,000 ep)
        3. scratch_standard: fresh random-init clone (independent substream), no decay
        4. scratch_decay:    exact same random-init clone, early decay (0.96 for first 2,000 ep)
    - All 4 conditions within (pair, direction) share the EXACT SAME initial training RNG stream
      (condition/method name NEVER enters seed derivation).
    - Records policy fingerprints, shared initial RNG state, accuracy, policy entropy, and direct
      interval-mean L2 norms of reward gradient, entropy gradient, decay update, and policy step.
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
        key = f"forgetting_factorial|{spec['methodName']}|{algo_version}|{plan_hash}|K{K}|pair{idx}|s{seed_a}_{seed_b}"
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
        orig_a_fp = slp.policy_fingerprint(team_a["sender"], team_a["receiver"])
        orig_b_fp = slp.policy_fingerprint(team_b["sender"], team_b["receiver"])

        dir_results: Dict[str, Any] = {}
        for direction in spec["directions"]:
            if direction == "AB":
                s_pol, r_pol = team_a["sender"], team_b["receiver"]
                dir_seed = seed_a * 31 + seed_b
            elif direction == "BA":
                s_pol, r_pol = team_b["sender"], team_a["receiver"]
                dir_seed = seed_b * 31 + seed_a
            else:
                raise rv.RunValidationError(f"Unsupported direction {direction!r}; must be 'AB' or 'BA'.")

            # Shared pre-scheduled training RNG (method/condition name strictly excluded!)
            shared_rng_tag = f"factorial-{direction}-train"
            # Independent scratch initialization substream
            scratch_init_tag = f"factorial-{direction}-scratch-init"
            scratch_init_seed = slp.derive_seed(dir_seed, scratch_init_tag)
            scratch_base = slp.create_pair_state(scratch_init_seed, f"Scratch_{direction}", cfg)

            p_sw_std = slp.create_readapt_state(s_pol, r_pol, dir_seed, direction, rng_tag=shared_rng_tag)
            p_sw_dec = slp.create_readapt_state(s_pol, r_pol, dir_seed, direction, rng_tag=shared_rng_tag)
            p_sc_std = slp.create_readapt_state(scratch_base["sender"], scratch_base["receiver"], dir_seed, direction, rng_tag=shared_rng_tag)
            p_sc_dec = slp.create_readapt_state(scratch_base["sender"], scratch_base["receiver"], dir_seed, direction, rng_tag=shared_rng_tag)

            sw_fp_std = slp.policy_fingerprint(p_sw_std["sender"], p_sw_std["receiver"])
            sw_fp_dec = slp.policy_fingerprint(p_sw_dec["sender"], p_sw_dec["receiver"])
            sc_fp_std = slp.policy_fingerprint(p_sc_std["sender"], p_sc_std["receiver"])
            sc_fp_dec = slp.policy_fingerprint(p_sc_dec["sender"], p_sc_dec["receiver"])
            assert sw_fp_std == sw_fp_dec, "Swapped initial policy clones must be bit-identical!"
            assert sc_fp_std == sc_fp_dec, "Scratch initial policy clones must be bit-identical!"
            assert sw_fp_std != sc_fp_std, "Swapped and scratch initializations must differ!"

            rng_states = {
                p_sw_std["trainRng"].get_state(),
                p_sw_dec["trainRng"].get_state(),
                p_sc_std["trainRng"].get_state(),
                p_sc_dec["trainRng"].get_state(),
            }
            assert len(rng_states) == 1, f"All 4 conditions must share identical initial RNG state, got {rng_states}"
            shared_init_rng = next(iter(rng_states))

            c_sw_std = train_factorial_condition_instrumented(p_sw_std, spec["readaptEpisodes"], cfg, cps, 1.0, 0)
            c_sw_dec = train_factorial_condition_instrumented(p_sw_dec, spec["readaptEpisodes"], cfg, cps, decay_factor, decay_until)
            c_sc_std = train_factorial_condition_instrumented(p_sc_std, spec["readaptEpisodes"], cfg, cps, 1.0, 0)
            c_sc_dec = train_factorial_condition_instrumented(p_sc_dec, spec["readaptEpisodes"], cfg, cps, decay_factor, decay_until)

            dir_results[direction] = {
                "dirSeed": dir_seed,
                "sharedRngTag": shared_rng_tag,
                "scratchInitTag": scratch_init_tag,
                "scratchInitSeed": scratch_init_seed,
                "sharedInitialRngState": shared_init_rng,
                "swappedInitFingerprint": sw_fp_std,
                "scratchInitFingerprint": sc_fp_std,
                "swapped_standard": c_sw_std,
                "swapped_decay": c_sw_dec,
                "scratch_standard": c_sc_std,
                "scratch_decay": c_sc_dec,
            }

        # Verify frozen original teams remained 100% untouched
        assert slp.policy_fingerprint(team_a["sender"], team_a["receiver"]) == orig_a_fp
        assert slp.policy_fingerprint(team_b["sender"], team_b["receiver"]) == orig_b_fp
        assert slp.compute_cross_team_matrix(team_a, team_b, cfg["noiseP"])["AA"] == pre_cross["AA"]
        elapsed = time.perf_counter() - t0

        # Compute per-direction interaction then average within pair
        i5k = cps.index(5000)
        i15k = cps.index(15000)
        def _dir_inter(d: str, ci: int) -> float:
            dr = dir_results[d]
            sw_eff = dr["swapped_decay"][ci]["analytical"] - dr["swapped_standard"][ci]["analytical"]
            sc_eff = dr["scratch_decay"][ci]["analytical"] - dr["scratch_standard"][ci]["analytical"]
            return sw_eff - sc_eff

        inter_5k = sum(_dir_inter(d, i5k) for d in spec["directions"]) / len(spec["directions"])
        inter_15k = sum(_dir_inter(d, i15k) for d in spec["directions"]) / len(spec["directions"])
        sw_eff_5k = sum(dir_results[d]["swapped_decay"][i5k]["analytical"] - dir_results[d]["swapped_standard"][i5k]["analytical"] for d in spec["directions"]) / len(spec["directions"])
        sc_eff_5k = sum(dir_results[d]["scratch_decay"][i5k]["analytical"] - dir_results[d]["scratch_standard"][i5k]["analytical"] for d in spec["directions"]) / len(spec["directions"])

        store["records"][key] = {
            "experiment": "forgetting_factorial",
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
            "interaction5000": inter_5k,
            "interaction15000": inter_15k,
            "elapsedSeconds": round(elapsed, 4),
        }
        save_store(run_dir, store)
        completed_this_run += 1
        print(
            f"[factorial:{algo_version}] pair={idx:2d} ({seed_a}/{seed_b}) | "
            f"@5k swEff={sw_eff_5k*100:+6.2f}pp scEff={sc_eff_5k*100:+6.2f}pp inter={inter_5k*100:+6.2f}pp | "
            f"@15k inter={inter_15k*100:+6.2f}pp ({elapsed:.2f}s)"
        )

    print(f"[DONE] mode=forgetting_factorial algo={algo_version} run_dir={run_dir} | newly_run={completed_this_run}, skipped={skipped}, total={len(store['records'])}")
    return 0


def _eval_return_to_original(
    pair_state: Dict[str, Any],
    orig_sender_partner_recv: Dict[str, Any],
    orig_recv_partner_sender: Dict[str, Any],
    orig_sender_acc0: float,
    orig_recv_acc0: float,
    noise_p: float,
) -> Dict[str, Any]:
    """
    Read-only evaluation of return-to-original-partner communication (Q34):
    For AB (current S_A, current R_B):
      senderBack   = Acc(current S_A, frozen R_A0)
      receiverBack = Acc(frozen S_B0, current R_B)
    Symmetric for BA. Never modifies any weights or RNG!
    """
    S_cur = slp.softmax_matrix(pair_state["sender"]["logits"])
    R_cur = slp.softmax_matrix(pair_state["receiver"]["logits"])
    R_orig_partner = slp.softmax_matrix(orig_sender_partner_recv["logits"])
    S_orig_partner = slp.softmax_matrix(orig_recv_partner_sender["logits"])

    sb = slp.compute_analytical_accuracy(S_cur, R_orig_partner, noise_p)
    rb = slp.compute_analytical_accuracy(S_orig_partner, R_cur, noise_p)
    mean_ret = 0.5 * (sb + rb)
    base_mean = 0.5 * (orig_sender_acc0 + orig_recv_acc0)
    return {
        "senderBack": round(sb, 6),
        "receiverBack": round(rb, 6),
        "meanRetention": round(mean_ret, 6),
        "senderLoss": round(orig_sender_acc0 - sb, 6),
        "receiverLoss": round(orig_recv_acc0 - rb, 6),
        "lossFromStart": round(base_mean - mean_ret, 6),
    }


def _snapshot_mechanism_point(
    pair_state: Dict[str, Any],
    cfg: Dict[str, Any],
    *,
    display_ep: int,
    effective_ep: int,
    anneal_ep: int,
    batches_in_interval: int,
    sum_rew_g: float,
    sum_ent_g: float,
    sum_dec_d: float,
    sum_step: float,
    return_eval_args: Optional[Tuple[Dict[str, Any], Dict[str, Any], float, float]] = None,
) -> Dict[str, Any]:
    S = slp.softmax_matrix(pair_state["sender"]["logits"])
    R = slp.softmax_matrix(pair_state["receiver"]["logits"])
    diag = slp.compute_protocol_diagnostics(S, R, cfg["noiseP"])
    ent = slp.compute_policy_entropy_stats(S, R)
    inv_n = (1.0 / batches_in_interval) if batches_in_interval > 0 else 0.0
    pt: Dict[str, Any] = {
        "episodes": display_ep,
        "effectiveEpisodes": effective_ep,
        "annealEpisodes": anneal_ep,
        "baselineLen": len(pair_state["recentBatchRewards"]),
        "rngState": pair_state["trainRng"].get_state(),
        "analytical": diag["analyticalAccuracy"],
        "greedy": diag["greedyAccuracy"],
        "senderEntropyNats": round(ent["senderEntropyNats"], 6),
        "receiverEntropyNats": round(ent["receiverEntropyNats"], 6),
        "weightedReceiverEntropyNats": round(ent["weightedReceiverEntropyNats"], 6),
        "logitL2Norm": round(slp.matrix_l2_norm(pair_state["sender"]["logits"], pair_state["receiver"]["logits"]), 6),
        "symbolUsage": [round(u, 6) for u in diag["symbolUsage"]],
        "activeSymbols": int(diag["activeSymbols"]),
        "effectiveSymbols": round(diag["effectiveSymbols"], 6),
        "greedySenderMap": [slp.argmax(S[t]) for t in range(slp.NUM_OBJECTS)],
        "greedyReceiverMap": [slp.argmax(R[m]) for m in range(cfg["K"])],
        "batchesInInterval": batches_in_interval,
        "rewardGradNorm": round(sum_rew_g * inv_n, 6),
        "entropyGradNorm": round(sum_ent_g * inv_n, 6),
        "decayDeltaNorm": round(sum_dec_d * inv_n, 6),
        "policyStepNorm": round(sum_step * inv_n, 6),
    }
    if return_eval_args is not None:
        r_partner, s_partner, s_acc0, r_acc0 = return_eval_args
        pt["returnToOriginal"] = _eval_return_to_original(
            pair_state, r_partner, s_partner, s_acc0, r_acc0, cfg["noiseP"]
        )
    return pt


def train_mechanism_arm(
    arm: str,
    pair_state: Dict[str, Any],
    target_ep: int,
    cfg: Dict[str, Any],
    checkpoints: List[int],
    *,
    decay_factor: float,
    decay_until: int,
    delay_ep: int,
    extra_checkpoints: Optional[List[int]] = None,
    return_eval_args: Optional[Tuple[Dict[str, Any], Dict[str, Any], float, float]] = None,
) -> Dict[str, Any]:
    """
    Execute one arm (A, B, C, D, E, F, G, or G2) of the Q34 mechanism study cleanly:
      - A, C: standard REINFORCE
      - B, D: pre-batch continuous decay (x decay_factor for display_ep < decay_until)
      - E, F: pre-shrink ep=0 snapshot recorded, then one-shot multiply x (decay_factor ** (decay_until // batchSize))
              with separate postShrinkBeforeLearning snapshot, then standard REINFORCE
      - G:    frozen for display_ep < delay_ep (consumes aligned 3*B uint32 RNG draws per batch without
              updating weights or baseline); then standard REINFORCE with annealing clock starting at 0 (effective_ep)
      - G2:   same explicit delay as G, except annealing clock follows display_ep (for Backup Extension B1)
    """
    batch_size = int(cfg["batchSize"])
    targets = sorted(checkpoints)
    extra_targets = sorted(extra_checkpoints or [])
    recorded: List[Dict[str, Any]] = []
    extra_recorded: List[Dict[str, Any]] = []
    next_idx = 0
    next_extra_idx = 0

    display_ep = 0
    effective_ep = 0
    n_b = 0
    sum_rew_g = 0.0
    sum_ent_g = 0.0
    sum_dec_d = 0.0
    sum_step = 0.0

    def cur_anneal_ep() -> int:
        if arm == "G":
            return effective_ep
        return display_ep

    def record_main_if_due() -> None:
        nonlocal next_idx, n_b, sum_rew_g, sum_ent_g, sum_dec_d, sum_step
        while next_idx < len(targets) and display_ep >= targets[next_idx]:
            recorded.append(
                _snapshot_mechanism_point(
                    pair_state,
                    cfg,
                    display_ep=display_ep,
                    effective_ep=effective_ep,
                    anneal_ep=cur_anneal_ep(),
                    batches_in_interval=n_b,
                    sum_rew_g=sum_rew_g,
                    sum_ent_g=sum_ent_g,
                    sum_dec_d=sum_dec_d,
                    sum_step=sum_step,
                    return_eval_args=return_eval_args,
                )
            )
            n_b = 0
            sum_rew_g = 0.0
            sum_ent_g = 0.0
            sum_dec_d = 0.0
            sum_step = 0.0
            next_idx += 1

    def record_extra_if_due() -> None:
        nonlocal next_extra_idx
        while next_extra_idx < len(extra_targets) and display_ep >= extra_targets[next_extra_idx]:
            extra_recorded.append(
                _snapshot_mechanism_point(
                    pair_state,
                    cfg,
                    display_ep=display_ep,
                    effective_ep=effective_ep,
                    anneal_ep=cur_anneal_ep(),
                    batches_in_interval=n_b,
                    sum_rew_g=sum_rew_g,
                    sum_ent_g=sum_ent_g,
                    sum_dec_d=sum_dec_d,
                    sum_step=sum_step,
                    return_eval_args=return_eval_args,
                )
            )
            next_extra_idx += 1

    # Record display_ep = 0 BEFORE any one-shot shrink or training!
    record_main_if_due()

    post_shrink_snap = None
    if arm in ("E", "F"):
        n_decay_batches = decay_until // batch_size
        mult = decay_factor ** n_decay_batches
        sq_delta = 0.0
        for row in pair_state["sender"]["logits"]:
            for j in range(len(row)):
                old = row[j]
                new = old * mult
                row[j] = new
                sq_delta += (new - old) ** 2
        for row in pair_state["receiver"]["logits"]:
            for j in range(len(row)):
                old = row[j]
                new = old * mult
                row[j] = new
                sq_delta += (new - old) ** 2
        ps_pt = _snapshot_mechanism_point(
            pair_state,
            cfg,
            display_ep=0,
            effective_ep=0,
            anneal_ep=0,
            batches_in_interval=0,
            sum_rew_g=0.0,
            sum_ent_g=0.0,
            sum_dec_d=0.0,
            sum_step=0.0,
            return_eval_args=return_eval_args,
        )
        ps_pt["oneShotMultiplier"] = mult
        ps_pt["oneShotShrinkDeltaNorm"] = round(sq_delta ** 0.5, 6)
        ps_pt["postShrinkFingerprint"] = slp.policy_fingerprint(pair_state["sender"], pair_state["receiver"])
        post_shrink_snap = ps_pt

    while display_ep < target_ep:
        if arm in ("G", "G2") and display_ep < delay_ep:
            # Explicit delayed start: consume aligned batch RNG segment (3*B draws when noiseP=0)
            # without updating logits, baseline history, or effectiveEpisodes!
            for _ in range(3 * batch_size):
                pair_state["trainRng"].next_uint32()
            display_ep += batch_size
            record_extra_if_due()
            record_main_if_due()
            continue

        # Set pair_state["episodes"] to the exact annealing clock expected by train_batch_instrumented
        pair_state["episodes"] = cur_anneal_ep()
        arm_decay = decay_factor if arm in ("B", "D") else 1.0
        arm_decay_until = decay_until if arm in ("B", "D") else 0
        res = slp.train_batch_instrumented(pair_state, cfg, decay_factor=arm_decay, decay_until=arm_decay_until)
        display_ep += batch_size
        effective_ep += batch_size
        n_b += 1
        sum_rew_g += res["rewardGradNorm"]
        sum_ent_g += res["entropyGradNorm"]
        sum_dec_d += res["decayDeltaNorm"]
        sum_step += res["policyStepNorm"]
        record_extra_if_due()
        record_main_if_due()

    out: Dict[str, Any] = {
        "arm": arm,
        "checkpoints": recorded,
    }
    if post_shrink_snap is not None:
        out["postShrinkBeforeLearning"] = post_shrink_snap
    if extra_recorded:
        out["extraCheckpoints"] = extra_recorded
    return out


def run_forgetting_mechanisms(args: argparse.Namespace, manifest: Dict[str, Any], store: Dict[str, Any], run_dir: Path, deadline_mono: float) -> int:
    """
    Q34 / Backup Extensions Paired Mechanism & Return-to-Original-Partner Study Runner.
    Supports any subset of arms (A, B, C, D, E, F, G, G2) with shared pre-scheduled per-batch
    training RNG per direction, exact frozen-original return evaluation, and full resume safety.
    """
    spec = manifest["effectiveSpec"]
    plan_hash = manifest["planHash"][:12]
    algo_version = manifest["algoVersion"]
    K = spec["K"]
    cfg = slp.merge_config({**spec["trainer"], "K": K, "algoVersion": algo_version})
    cps = spec["checkpoints"]
    extra_c_cps = spec.get("extraControlCheckpoints", [])
    decay_factor = spec["decayFactor"]
    decay_until = spec["decayUntilEpisodes"]
    delay_ep = spec["delayEpisodes"]
    arms = spec["arms"]
    tag_pfx = spec["rngTagPrefix"]
    need_pretrain = any(a in rv.MECHANISM_SWAPPED_ARMS for a in arms)
    need_scratch = any(a in rv.MECHANISM_SCRATCH_ARMS for a in arms)

    completed_this_run = 0
    skipped = 0

    for idx in range(spec["numSeedPairs"]):
        seed_a = spec["baseSeedA"] + idx * spec["seedStep"]
        seed_b = spec["baseSeedB"] + idx * spec["seedStep"]
        key = f"forgetting_mechanisms|{spec['methodName']}|{algo_version}|{plan_hash}|K{K}|pair{idx}|s{seed_a}_{seed_b}"
        if args.resume and key in store["records"]:
            skipped += 1
            continue
        stop, reason = should_stop(deadline_mono)
        if stop:
            save_store(run_dir, store)
            print(f"[STOP] {reason}. Completed {completed_this_run}, skipped {skipped}.")
            return 0

        t0 = time.perf_counter()
        team_a = team_b = pre_cross = orig_a_fp = orig_b_fp = None
        if need_pretrain:
            team_a = slp.create_pair_state(seed_a, "A", cfg)
            team_b = slp.create_pair_state(seed_b, "B", cfg)
            slp.train_pair_to_episodes(team_a, spec["pretrainEpisodes"], cfg)
            slp.train_pair_to_episodes(team_b, spec["pretrainEpisodes"], cfg)
            pre_cross = slp.compute_cross_team_matrix(team_a, team_b, cfg["noiseP"])
            orig_a_fp = slp.policy_fingerprint(team_a["sender"], team_a["receiver"])
            orig_b_fp = slp.policy_fingerprint(team_b["sender"], team_b["receiver"])

        dir_results: Dict[str, Any] = {}
        for direction in spec["directions"]:
            dir_seed = (seed_a * 31 + seed_b) if direction == "AB" else (seed_b * 31 + seed_a)
            shared_rng_tag = f"{tag_pfx}-{direction}-train"
            shared_init_rng = slp.PRNG(slp.derive_seed(dir_seed, shared_rng_tag)).get_state()

            s_pol = r_pol = ret_eval_args = sw_fp = None
            if need_pretrain:
                if direction == "AB":
                    s_pol, r_pol = team_a["sender"], team_b["receiver"]
                    ret_eval_args = (team_a["receiver"], team_b["sender"], pre_cross["AA"], pre_cross["BB"])
                else:
                    s_pol, r_pol = team_b["sender"], team_a["receiver"]
                    ret_eval_args = (team_b["receiver"], team_a["sender"], pre_cross["BB"], pre_cross["AA"])
                sw_fp = slp.policy_fingerprint(s_pol, r_pol)

            sc_tag = f"{tag_pfx}-{direction}-scratch-init"
            sc_seed = slp.derive_seed(dir_seed, sc_tag)
            scratch_base = sc_fp = None
            if need_scratch:
                scratch_base = slp.create_pair_state(sc_seed, f"Scratch_{direction}", cfg)
                sc_fp = slp.policy_fingerprint(scratch_base["sender"], scratch_base["receiver"])
                if sw_fp is not None:
                    assert sw_fp != sc_fp

            arm_outputs: Dict[str, Any] = {}
            for arm in arms:
                if arm in rv.MECHANISM_SWAPPED_ARMS:
                    p_state = slp.create_readapt_state(s_pol, r_pol, dir_seed, direction, rng_tag=shared_rng_tag)
                    assert slp.policy_fingerprint(p_state["sender"], p_state["receiver"]) == sw_fp
                    r_args = ret_eval_args
                else:
                    p_state = slp.create_readapt_state(
                        scratch_base["sender"], scratch_base["receiver"], dir_seed, direction, rng_tag=shared_rng_tag
                    )
                    assert slp.policy_fingerprint(p_state["sender"], p_state["receiver"]) == sc_fp
                    r_args = None
                assert p_state["trainRng"].get_state() == shared_init_rng

                arm_outputs[arm] = train_mechanism_arm(
                    arm,
                    p_state,
                    spec["readaptEpisodes"],
                    cfg,
                    cps,
                    decay_factor=decay_factor,
                    decay_until=decay_until,
                    delay_ep=delay_ep,
                    extra_checkpoints=(extra_c_cps if arm == "C" else None),
                    return_eval_args=r_args,
                )

            # Verify ep=2000 RNG alignment across all noiseless arms (including delayed G/G2!)
            if cfg["noiseP"] == 0.0 and 2000 in cps:
                i2k = cps.index(2000)
                rngs_2k = {arm_outputs[a]["checkpoints"][i2k]["rngState"] for a in arms}
                assert len(rngs_2k) == 1, f"Noise-free arms diverged in RNG state at ep=2000: {rngs_2k}"

            d_entry: Dict[str, Any] = {
                "dirSeed": dir_seed,
                "sharedRngTag": shared_rng_tag,
                "sharedInitialRngState": shared_init_rng,
                "arms": arm_outputs,
            }
            if sw_fp is not None:
                d_entry["swappedInitFingerprint"] = sw_fp
            if sc_fp is not None:
                d_entry["scratchInitTag"] = sc_tag
                d_entry["scratchInitSeed"] = sc_seed
                d_entry["scratchInitFingerprint"] = sc_fp
            dir_results[direction] = d_entry

        if need_pretrain:
            assert slp.policy_fingerprint(team_a["sender"], team_a["receiver"]) == orig_a_fp
            assert slp.policy_fingerprint(team_b["sender"], team_b["receiver"]) == orig_b_fp
            assert slp.compute_cross_team_matrix(team_a, team_b, cfg["noiseP"])["AA"] == pre_cross["AA"]
        elapsed = time.perf_counter() - t0

        rec: Dict[str, Any] = {
            "experiment": "forgetting_mechanisms",
            "method": spec["methodName"],
            "protocolVersion": spec["protocolVersion"],
            "algoVersion": algo_version,
            "K": K,
            "pairIndex": idx,
            "seedA": seed_a,
            "seedB": seed_b,
            "pretrainEpisodes": spec["pretrainEpisodes"],
            "readaptEpisodes": spec["readaptEpisodes"],
            "decayFactor": decay_factor,
            "decayUntilEpisodes": decay_until,
            "delayEpisodes": delay_ep,
            "arms": arms,
            "rngTagPrefix": tag_pfx,
            "checkpoints": cps,
            "extraControlCheckpoints": extra_c_cps,
            "pretrainCross": pre_cross,
            "directions": dir_results,
            "elapsedSeconds": round(elapsed, 4),
        }
        if "E" in arms and "B" in arms and 5000 in cps:
            i5k = cps.index(5000)
            eb5k = sum(
                dir_results[d]["arms"]["E"]["checkpoints"][i5k]["analytical"]
                - dir_results[d]["arms"]["B"]["checkpoints"][i5k]["analytical"]
                for d in spec["directions"]
            ) / len(spec["directions"])
            rec["primaryDiffEB5000"] = eb5k

        store["records"][key] = rec
        save_store(run_dir, store)
        completed_this_run += 1

        # Concise progress readout
        i5k = cps.index(5000) if 5000 in cps else -1
        if i5k >= 0 and "E" in arms and "B" in arms:
            e5 = 50.0 * sum(dir_results[d]["arms"]["E"]["checkpoints"][i5k]["analytical"] for d in spec["directions"])
            b5 = 50.0 * sum(dir_results[d]["arms"]["B"]["checkpoints"][i5k]["analytical"] for d in spec["directions"])
            extra_s = ""
            if "G" in arms:
                g5 = 50.0 * sum(dir_results[d]["arms"]["G"]["checkpoints"][i5k]["analytical"] for d in spec["directions"])
                extra_s = f" G={g5:5.1f}%"
            print(
                f"[mech:{algo_version}] pair={idx:2d} ({seed_a}/{seed_b}) | "
                f"@5k B={b5:5.1f}% E={e5:5.1f}% (E-B={e5-b5:+6.2f}pp){extra_s} ({elapsed:.2f}s)"
            )
        else:
            print(f"[mech:{algo_version}] pair={idx:2d} ({seed_a}/{seed_b}) arms={arms} ({elapsed:.2f}s)")

    print(f"[DONE] mode=forgetting_mechanisms algo={algo_version} run_dir={run_dir} | newly_run={completed_this_run}, skipped={skipped}, total={len(store['records'])}")
    return 0


def _eval_return_to_original_v060(
    pair_state: Dict[str, Any],
    orig_sender_init: Dict[str, Any],
    orig_recv_init: Dict[str, Any],
    orig_sender_partner_recv: Dict[str, Any],
    orig_recv_partner_sender: Dict[str, Any],
    orig_sender_acc0: float,
    orig_recv_acc0: float,
    noise_p: float,
) -> Dict[str, Any]:
    """
    Read-only v0.6.0 return-to-original-partner evaluation recording BOTH soft and greedy accuracies,
    worst-side retention, signed losses (never clamped), and exact argmax preservation rates!
    """
    S_cur = slp.softmax_matrix(pair_state["sender"]["logits"])
    R_cur = slp.softmax_matrix(pair_state["receiver"]["logits"])
    S_o0 = slp.softmax_matrix(orig_sender_init["logits"])
    R_o0 = slp.softmax_matrix(orig_recv_init["logits"])
    R_partner = slp.softmax_matrix(orig_sender_partner_recv["logits"])
    S_partner = slp.softmax_matrix(orig_recv_partner_sender["logits"])

    sb = slp.compute_analytical_accuracy(S_cur, R_partner, noise_p)
    rb = slp.compute_analytical_accuracy(S_partner, R_cur, noise_p)
    mean_ret = 0.5 * (sb + rb)
    base_mean = 0.5 * (orig_sender_acc0 + orig_recv_acc0)

    sbg = slp.compute_greedy_accuracy(S_cur, R_partner, noise_p)
    rbg = slp.compute_greedy_accuracy(S_partner, R_cur, noise_p)
    K = pair_state["sender"]["K"]
    s_same = sum(1 for t in range(slp.NUM_OBJECTS) if slp.argmax(S_cur[t]) == slp.argmax(S_o0[t]))
    r_same = sum(1 for m in range(K) if slp.argmax(R_cur[m]) == slp.argmax(R_o0[m]))

    return {
        "senderBack": round(sb, 6),
        "receiverBack": round(rb, 6),
        "meanRetention": round(mean_ret, 6),
        "worstSide": round(min(sb, rb), 6),
        "senderLoss": round(orig_sender_acc0 - sb, 6),
        "receiverLoss": round(orig_recv_acc0 - rb, 6),
        "lossFromStart": round(base_mean - mean_ret, 6),
        "senderBackGreedy": round(sbg, 6),
        "receiverBackGreedy": round(rbg, 6),
        "meanRetentionGreedy": round(0.5 * (sbg + rbg), 6),
        "worstSideGreedy": round(min(sbg, rbg), 6),
        "senderArgmaxPreserved": round(s_same / float(slp.NUM_OBJECTS), 6),
        "receiverArgmaxPreserved": round(r_same / float(K), 6),
    }


def train_retention_arm(
    arm: str,
    pair_state: Dict[str, Any],
    target_ep: int,
    cfg: Dict[str, Any],
    checkpoints: List[int],
    *,
    decay_factor: float,
    decay_until: int,
    return_eval_args: Optional[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any], float, float]] = None,
) -> Dict[str, Any]:
    """
    Execute one arm of the v0.6.0 Q42/Q43 retention_study cleanly:
      - A/B/C/E: exact 011 definitions
      - P10/P20/P35/P50/P70: bilateral one-shot partial shrink x alpha before batch 0, both learn
      - SH_S/SH_R: asymmetric one-side shrink x 0.96^80 before batch 0, both learn
      - UL_S/UL_R: one-side shrink x 0.96^80 on learning side ONLY; opposite side completely frozen (0-drift asserted!)
    """
    batch_size = int(cfg["batchSize"])
    arm_spec = rv.get_retention_arm_spec(arm, decay_factor, decay_until, batch_size)
    init_s_fp = slp.single_policy_fingerprint(pair_state["sender"])
    init_r_fp = slp.single_policy_fingerprint(pair_state["receiver"])

    targets = sorted(checkpoints)
    recorded: List[Dict[str, Any]] = []
    next_idx = 0

    display_ep = 0
    n_b = 0
    sum_rew_g = 0.0
    sum_ent_g = 0.0
    sum_dec_d = 0.0
    sum_step = 0.0
    s_upd_cum = 0
    r_upd_cum = 0

    def make_pt(ep_now: int, b_cnt: int, rg: float, eg: float, dd: float, stp: float) -> Dict[str, Any]:
        pt = _snapshot_mechanism_point(
            pair_state,
            cfg,
            display_ep=ep_now,
            effective_ep=ep_now,
            anneal_ep=ep_now,
            batches_in_interval=b_cnt,
            sum_rew_g=rg,
            sum_ent_g=eg,
            sum_dec_d=dd,
            sum_step=stp,
            return_eval_args=None,
        )
        pt["senderParamUpdatesCum"] = s_upd_cum
        pt["receiverParamUpdatesCum"] = r_upd_cum
        if return_eval_args is not None:
            s_o0, r_o0, r_partner, s_partner, s_acc0, r_acc0 = return_eval_args
            pt["returnToOriginal"] = _eval_return_to_original_v060(
                pair_state, s_o0, r_o0, r_partner, s_partner, s_acc0, r_acc0, cfg["noiseP"]
            )
        return pt

    def record_if_due() -> None:
        nonlocal next_idx, n_b, sum_rew_g, sum_ent_g, sum_dec_d, sum_step
        while next_idx < len(targets) and display_ep >= targets[next_idx]:
            if not arm_spec["updR"]:
                assert slp.single_policy_fingerprint(pair_state["receiver"]) == init_r_fp, f"{arm} mutated frozen receiver!"
            if not arm_spec["updS"]:
                assert slp.single_policy_fingerprint(pair_state["sender"]) == init_s_fp, f"{arm} mutated frozen sender!"
            recorded.append(make_pt(display_ep, n_b, sum_rew_g, sum_ent_g, sum_dec_d, sum_step))
            n_b = 0
            sum_rew_g = 0.0
            sum_ent_g = 0.0
            sum_dec_d = 0.0
            sum_step = 0.0
            next_idx += 1

    # Record ep=0 BEFORE any one-shot shrink or training
    record_if_due()

    post_shrink_snap = None
    alpha_s = float(arm_spec["alphaS"])
    alpha_r = float(arm_spec["alphaR"])
    if alpha_s < 1.0 or alpha_r < 1.0:
        sq_delta = 0.0
        if alpha_s < 1.0:
            for row in pair_state["sender"]["logits"]:
                for j in range(len(row)):
                    old = row[j]
                    new = old * alpha_s
                    row[j] = new
                    sq_delta += (new - old) ** 2
        if alpha_r < 1.0:
            for row in pair_state["receiver"]["logits"]:
                for j in range(len(row)):
                    old = row[j]
                    new = old * alpha_r
                    row[j] = new
                    sq_delta += (new - old) ** 2
        ps_pt = make_pt(0, 0, 0.0, 0.0, 0.0, 0.0)
        ps_pt["alphaS"] = alpha_s
        ps_pt["alphaR"] = alpha_r
        ps_pt["oneShotShrinkDeltaNorm"] = round(sq_delta ** 0.5, 6)
        ps_pt["postShrinkFingerprint"] = slp.policy_fingerprint(pair_state["sender"], pair_state["receiver"])
        post_shrink_snap = ps_pt

    arm_decay = decay_factor if arm_spec["contDecay"] else 1.0
    arm_decay_until = decay_until if arm_spec["contDecay"] else 0

    while display_ep < target_ep:
        res = slp.train_batch_selective_instrumented(
            pair_state,
            cfg,
            decay_factor=arm_decay,
            decay_until=arm_decay_until,
            update_sender=arm_spec["updS"],
            update_receiver=arm_spec["updR"],
        )
        display_ep += batch_size
        n_b += 1
        sum_rew_g += res["rewardGradNorm"]
        sum_ent_g += res["entropyGradNorm"]
        sum_dec_d += res["decayDeltaNorm"]
        sum_step += res["policyStepNorm"]
        s_upd_cum += res["senderParamsUpdated"]
        r_upd_cum += res["receiverParamsUpdated"]
        record_if_due()

    final_s_fp = slp.single_policy_fingerprint(pair_state["sender"])
    final_r_fp = slp.single_policy_fingerprint(pair_state["receiver"])
    if not arm_spec["updR"]:
        assert final_r_fp == init_r_fp
    if not arm_spec["updS"]:
        assert final_s_fp == init_s_fp

    out: Dict[str, Any] = {
        "arm": arm,
        "alphaS": alpha_s,
        "alphaR": alpha_r,
        "updateSender": arm_spec["updS"],
        "updateReceiver": arm_spec["updR"],
        "finalSenderFingerprint": final_s_fp,
        "finalReceiverFingerprint": final_r_fp,
        "checkpoints": recorded,
    }
    if post_shrink_snap is not None:
        out["postShrinkBeforeLearning"] = post_shrink_snap
    return out


def run_retention_study(args: argparse.Namespace, manifest: Dict[str, Any], store: Dict[str, Any], run_dir: Path, deadline_mono: float) -> int:
    """
    Q42 Screening (13 arms) & Q43 Independent Confirmation (5 arms) Runner (v0.6.0).
    """
    spec = manifest["effectiveSpec"]
    plan_hash = manifest["planHash"][:12]
    algo_version = manifest["algoVersion"]
    K = spec["K"]
    cfg = slp.merge_config({**spec["trainer"], "K": K, "algoVersion": algo_version})
    cps = spec["checkpoints"]
    decay_factor = spec["decayFactor"]
    decay_until = spec["decayUntilEpisodes"]
    arms = spec["arms"]
    tag_pfx = spec["rngTagPrefix"]
    need_pretrain = any(a in rv.RETENTION_SWAPPED_ARMS for a in arms)
    need_scratch = any(a in rv.RETENTION_SCRATCH_ARMS for a in arms)

    completed_this_run = 0
    skipped = 0

    for idx in range(spec["numSeedPairs"]):
        seed_a = spec["baseSeedA"] + idx * spec["seedStep"]
        seed_b = spec["baseSeedB"] + idx * spec["seedStep"]
        key = f"retention_study|{spec['methodName']}|{algo_version}|{plan_hash}|K{K}|pair{idx}|s{seed_a}_{seed_b}"
        if args.resume and key in store["records"]:
            skipped += 1
            continue
        stop, reason = should_stop(deadline_mono)
        if stop:
            save_store(run_dir, store)
            print(f"[STOP] {reason}. Completed {completed_this_run}, skipped {skipped}, total={len(store['records'])}/{manifest['expectedRecordCount']}.")
            return 0

        t0 = time.perf_counter()
        team_a = team_b = pre_cross = orig_a_fp = orig_b_fp = None
        if need_pretrain:
            team_a = slp.create_pair_state(seed_a, "A", cfg)
            team_b = slp.create_pair_state(seed_b, "B", cfg)
            slp.train_pair_to_episodes(team_a, spec["pretrainEpisodes"], cfg)
            slp.train_pair_to_episodes(team_b, spec["pretrainEpisodes"], cfg)
            pre_cross = slp.compute_cross_team_matrix(team_a, team_b, cfg["noiseP"])
            orig_a_fp = slp.policy_fingerprint(team_a["sender"], team_a["receiver"])
            orig_b_fp = slp.policy_fingerprint(team_b["sender"], team_b["receiver"])

        dir_results: Dict[str, Any] = {}
        for direction in spec["directions"]:
            dir_seed = (seed_a * 31 + seed_b) if direction == "AB" else (seed_b * 31 + seed_a)
            shared_rng_tag = f"{tag_pfx}-{direction}-train"
            shared_init_rng = slp.PRNG(slp.derive_seed(dir_seed, shared_rng_tag)).get_state()

            s_pol = r_pol = ret_eval_args = sw_fp = sw_s_fp = sw_r_fp = None
            if need_pretrain:
                if direction == "AB":
                    s_pol, r_pol = team_a["sender"], team_b["receiver"]
                    ret_eval_args = (s_pol, r_pol, team_a["receiver"], team_b["sender"], pre_cross["AA"], pre_cross["BB"])
                else:
                    s_pol, r_pol = team_b["sender"], team_a["receiver"]
                    ret_eval_args = (s_pol, r_pol, team_b["receiver"], team_a["sender"], pre_cross["BB"], pre_cross["AA"])
                sw_fp = slp.policy_fingerprint(s_pol, r_pol)
                sw_s_fp = slp.single_policy_fingerprint(s_pol)
                sw_r_fp = slp.single_policy_fingerprint(r_pol)

            sc_tag = f"{tag_pfx}-{direction}-scratch-init"
            sc_seed = slp.derive_seed(dir_seed, sc_tag)
            scratch_base = sc_fp = None
            if need_scratch:
                scratch_base = slp.create_pair_state(sc_seed, f"Scratch_{direction}", cfg)
                sc_fp = slp.policy_fingerprint(scratch_base["sender"], scratch_base["receiver"])

            arm_outputs: Dict[str, Any] = {}
            for arm in arms:
                if arm in rv.RETENTION_SWAPPED_ARMS:
                    p_state = slp.create_readapt_state(s_pol, r_pol, dir_seed, direction, rng_tag=shared_rng_tag)
                    r_args = ret_eval_args
                else:
                    p_state = slp.create_readapt_state(scratch_base["sender"], scratch_base["receiver"], dir_seed, direction, rng_tag=shared_rng_tag)
                    r_args = None
                assert p_state["trainRng"].get_state() == shared_init_rng

                arm_outputs[arm] = train_retention_arm(
                    arm,
                    p_state,
                    spec["readaptEpisodes"],
                    cfg,
                    cps,
                    decay_factor=decay_factor,
                    decay_until=decay_until,
                    return_eval_args=r_args,
                )

            d_entry: Dict[str, Any] = {
                "dirSeed": dir_seed,
                "sharedRngTag": shared_rng_tag,
                "sharedInitialRngState": shared_init_rng,
                "arms": arm_outputs,
            }
            if sw_fp is not None:
                d_entry["swappedInitFingerprint"] = sw_fp
                d_entry["swappedInitSenderFingerprint"] = sw_s_fp
                d_entry["swappedInitReceiverFingerprint"] = sw_r_fp
            if sc_fp is not None:
                d_entry["scratchInitTag"] = sc_tag
                d_entry["scratchInitSeed"] = sc_seed
                d_entry["scratchInitFingerprint"] = sc_fp
            dir_results[direction] = d_entry

        if need_pretrain:
            assert slp.policy_fingerprint(team_a["sender"], team_a["receiver"]) == orig_a_fp
            assert slp.policy_fingerprint(team_b["sender"], team_b["receiver"]) == orig_b_fp
        elapsed = time.perf_counter() - t0

        store["records"][key] = {
            "experiment": "retention_study",
            "method": spec["methodName"],
            "protocolVersion": spec["protocolVersion"],
            "algoVersion": algo_version,
            "K": K,
            "pairIndex": idx,
            "seedA": seed_a,
            "seedB": seed_b,
            "pretrainEpisodes": spec["pretrainEpisodes"],
            "readaptEpisodes": spec["readaptEpisodes"],
            "decayFactor": decay_factor,
            "decayUntilEpisodes": decay_until,
            "arms": arms,
            "rngTagPrefix": tag_pfx,
            "checkpoints": cps,
            "pretrainCross": pre_cross,
            "directions": dir_results,
            "elapsedSeconds": round(elapsed, 4),
        }
        save_store(run_dir, store)
        completed_this_run += 1

        i5k = cps.index(5000) if 5000 in cps else len(cps) - 1
        e5 = 50.0 * sum(dir_results[d]["arms"]["E"]["checkpoints"][i5k]["analytical"] for d in spec["directions"]) if "E" in arms else 0.0
        extra = ""
        if "UL_S" in arms:
            us_n = 50.0 * sum(dir_results[d]["arms"]["UL_S"]["checkpoints"][i5k]["analytical"] for d in spec["directions"])
            us_o = 50.0 * sum(dir_results[d]["arms"]["UL_S"]["checkpoints"][i5k]["returnToOriginal"]["meanRetention"] for d in spec["directions"])
            extra = f" | UL_S new={us_n:5.1f}% orig={us_o:5.1f}%"
        print(f"[retention:{algo_version}] pair={idx:2d} ({seed_a}/{seed_b}) | @5k E={e5:5.1f}%{extra} ({elapsed:.2f}s)")

    print(f"[DONE] mode=retention_study algo={algo_version} run_dir={run_dir} | newly_run={completed_this_run}, skipped={skipped}, total={len(store['records'])}")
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
    try:
        manifest = build_run_manifest(args.mode, cfg_doc, algo_version)
    except (rv.RunValidationError, ValueError, KeyError) as exc:
        print(f"[ERROR] Invalid experiment configuration: {exc}", file=sys.stderr)
        return 2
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
    if args.mode == "forgetting_factorial":
        return run_forgetting_factorial(args, manifest, store, run_dir, deadline_mono)
    if args.mode == "forgetting_mechanisms":
        return run_forgetting_mechanisms(args, manifest, store, run_dir, deadline_mono)
    if args.mode == "retention_study":
        return run_retention_study(args, manifest, store, run_dir, deadline_mono)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
