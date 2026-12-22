"""
SignalLab Offline Experiment Runner (Python parity CLI).
Usage:
  python experiment.py --mode smoke --run-dir runs/001 --minutes 5 --resume
  python experiment.py --mode ablation --run-dir runs/002 --minutes 10 --resume
  python experiment.py --mode main --config configs/main.json --run-dir runs/003 --minutes 20 --resume
  python experiment.py --mode population --config configs/population.json --run-dir runs/004 --minutes 20 --resume
  python experiment.py --mode noise --config configs/noise.json --run-dir runs/005 --minutes 20 --resume

Guarantees:
- Single thread, CPU only, bounded per-invocation wall-clock (--minutes).
- Deduplication by (mode, method, config_hash, K, seed_id).
- Atomic disk writes after every micro-batch.
- Safe early stop when root file STOP_REQUESTED is present (never deletes it).
- Historical timestamps never block future manual invocations.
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
from typing import Any, Dict, List

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
import signallab_py as slp

STOP_FILE = ROOT / "STOP_REQUESTED"
EXPERIMENT_CODE_VERSION = "v1.0"


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def config_hash(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:12]


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def load_store(run_dir: Path, resume: bool) -> Dict[str, Any]:
    path = run_dir / "results.json"
    if resume and path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "codeVersion": EXPERIMENT_CODE_VERSION,
        "createdAt": now_iso(),
        "updatedAt": now_iso(),
        "records": {},
        "canonicalDemo": None,
        "mistranslationReplay": None,
    }


def save_store(run_dir: Path, store: Dict[str, Any]) -> None:
    store["updatedAt"] = now_iso()
    atomic_write_json(run_dir / "results.json", store)


def should_stop(deadline_mono: float) -> tuple[bool, str]:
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
    episodes_per_team: int,
    train_checkpoints: List[int],
    readapt_episodes: int,
    readapt_checkpoints: List[int],
    mc_eval_episodes: int,
    keep_demo_checkpoints: bool = False,
) -> tuple[Dict[str, Any], Dict[str, Any] | None, Dict[str, Any] | None]:
    t0 = time.perf_counter()
    cfg = slp.merge_config({**trainer_cfg_raw, "K": K})
    team_a = slp.create_pair_state(seed_a, "A", cfg)
    team_b = slp.create_pair_state(seed_b, "B", cfg)

    curve_a = slp.train_pair_to_episodes(team_a, episodes_per_team, cfg, train_checkpoints, keep_logits=keep_demo_checkpoints)
    curve_b = slp.train_pair_to_episodes(team_b, episodes_per_team, cfg, train_checkpoints, keep_logits=keep_demo_checkpoints)

    # Freeze snapshots (never modify team_a/team_b during cross eval or readapt!)
    cross = slp.compute_cross_team_matrix(team_a, team_b, cfg["noiseP"])
    SA = slp.softmax_matrix(team_a["sender"]["logits"])
    RA = slp.softmax_matrix(team_a["receiver"]["logits"])
    SB = slp.softmax_matrix(team_b["sender"]["logits"])
    RB = slp.softmax_matrix(team_b["receiver"]["logits"])
    diag_a = slp.compute_protocol_diagnostics(SA, RA, cfg["noiseP"])
    diag_b = slp.compute_protocol_diagnostics(SB, RB, cfg["noiseP"])

    # Independent Monte Carlo verification with dedicated eval RNG
    eval_rng = slp.PRNG(slp.derive_seed(f"{seed_a}-{seed_b}-K{K}", "mc-eval"))
    mc = {
        "AA": slp.sample_accuracy(SA, RA, mc_eval_episodes, eval_rng, cfg["noiseP"]),
        "BB": slp.sample_accuracy(SB, RB, mc_eval_episodes, eval_rng, cfg["noiseP"]),
        "AB": slp.sample_accuracy(SA, RB, mc_eval_episodes, eval_rng, cfg["noiseP"]),
        "BA": slp.sample_accuracy(SB, RA, mc_eval_episodes, eval_rng, cfg["noiseP"]),
    }

    # Re-adaptation from frozen clones (AB, BA) + matched from-scratch control
    readapt_data = None
    if readapt_episodes > 0:
        ra_cfg = slp.merge_config({**trainer_cfg_raw, "K": K})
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

    # Verify frozen teams stayed intact
    assert slp.compute_cross_team_matrix(team_a, team_b, cfg["noiseP"])["AA"] == cross["AA"]

    mistranslation = slp.find_most_interesting_mistranslation(team_a, team_b)
    elapsed = time.perf_counter() - t0

    record = {
        "experiment": "pair_swap",
        "method": method_name,
        "K": K,
        "pairIndex": pair_idx,
        "seedA": seed_a,
        "seedB": seed_b,
        "episodesPerTeam": episodes_per_team,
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
        cp_list = []
        for i in range(len(curve_a)):
            cp_list.append(
                {
                    "episodes": curve_a[i]["episodes"],
                    "teamASenderLogits": curve_a[i]["senderLogits"],
                    "teamAReceiverLogits": curve_a[i]["receiverLogits"],
                    "teamBSenderLogits": curve_b[i]["senderLogits"],
                    "teamBReceiverLogits": curve_b[i]["receiverLogits"],
                }
            )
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
                "episodesPerTeam": episodes_per_team,
            },
            exported_at=now_iso(),
        )
        replay_payload = {
            "sourceRule": "Highest-confidence systematic cross-team collision from canonical seed pair (seedA=1001, seedB=2001, K=8)",
            "seedA": seed_a,
            "seedB": seed_b,
            "K": K,
            "event": mistranslation,
            "crossMatrix": cross,
            "teamA_S_targetRow": SA[mistranslation["targetClass"]],
            "teamA_R_symbolRow": RA[mistranslation["symbolId"]],
            "teamB_S_wrongClassRow": SB[mistranslation["wrongChoiceClass"]],
            "teamB_R_symbolRow": RB[mistranslation["symbolId"]],
        }

    return record, demo_payload, replay_payload


def run_smoke_or_main(args: argparse.Namespace, cfg_doc: Dict[str, Any], store: Dict[str, Any], run_dir: Path, deadline_mono: float) -> int:
    method_name = cfg_doc["methodName"]
    trainer_cfg = cfg_doc["trainer"]
    c_hash = config_hash({"method": method_name, "trainer": trainer_cfg, "ep": cfg_doc["episodesPerTeam"], "ra": cfg_doc["readaptEpisodes"]})
    k_list = cfg_doc["KList"]
    n_pairs = cfg_doc["numSeedPairs"]
    base_a = cfg_doc.get("baseSeedA", 1001)
    base_b = cfg_doc.get("baseSeedB", 2001)

    total_tasks = len(k_list) * n_pairs
    completed_this_run = 0
    skipped = 0

    for K in k_list:
        for idx in range(n_pairs):
            key = f"{args.mode}|{method_name}|{EXPERIMENT_CODE_VERSION}|{c_hash}|K{K}|pair{idx}"
            if args.resume and key in store["records"]:
                skipped += 1
                continue
            stop, reason = should_stop(deadline_mono)
            if stop:
                save_store(run_dir, store)
                print(f"[STOP] {reason}. Completed {completed_this_run}, skipped {skipped}, total stored {len(store['records'])}/{total_tasks}.")
                return 0

            seed_a = base_a + idx * 10
            seed_b = base_b + idx * 10
            is_canonical = (K == 8 and idx == 0)
            rec, demo, replay = run_single_pair_experiment(
                K=K,
                pair_idx=idx,
                seed_a=seed_a,
                seed_b=seed_b,
                method_name=method_name,
                trainer_cfg_raw=trainer_cfg,
                episodes_per_team=cfg_doc["episodesPerTeam"],
                train_checkpoints=cfg_doc["trainCheckpoints"],
                readapt_episodes=cfg_doc["readaptEpisodes"],
                readapt_checkpoints=cfg_doc["readaptCheckpoints"],
                mc_eval_episodes=cfg_doc.get("mcEvalEpisodes", 2000),
                keep_demo_checkpoints=is_canonical,
            )
            store["records"][key] = rec
            if is_canonical and demo is not None:
                store["canonicalDemo"] = demo
                store["mistranslationReplay"] = replay
            save_store(run_dir, store)
            completed_this_run += 1
            print(
                f"[{args.mode}] K={K} pair={idx} ({seed_a}/{seed_b}) | "
                f"own={rec['cross']['ownMean']*100:.1f}% cross={rec['cross']['crossMean']*100:.1f}% "
                f"active={0.5*(rec['diagnostics']['A']['activeSymbols']+rec['diagnostics']['B']['activeSymbols']):.1f}/{K} "
                f"({rec['elapsedSeconds']:.2f}s)"
            )

    atomic_write_json(run_dir / "config_used.json", cfg_doc)
    print(f"[DONE] mode={args.mode} run_dir={run_dir} | newly_run={completed_this_run}, skipped={skipped}, total={len(store['records'])}")
    return 0


def run_ablation(args: argparse.Namespace, cfg_doc: Dict[str, Any], store: Dict[str, Any], run_dir: Path, deadline_mono: float) -> int:
    variants = cfg_doc["variants"]
    k_list = cfg_doc["KList"]
    n_pairs = cfg_doc["numSeedPairs"]
    base_a = cfg_doc.get("baseSeedA", 3001)
    base_b = cfg_doc.get("baseSeedB", 4001)
    completed_this_run = 0
    skipped = 0

    for var in variants:
        v_name = var["name"]
        t_cfg = var["trainer"]
        c_hash = config_hash({"v": v_name, "trainer": t_cfg, "ep": cfg_doc["episodesPerTeam"]})
        for K in k_list:
            for idx in range(n_pairs):
                key = f"ablation|{v_name}|{EXPERIMENT_CODE_VERSION}|{c_hash}|K{K}|pair{idx}"
                if args.resume and key in store["records"]:
                    skipped += 1
                    continue
                stop, reason = should_stop(deadline_mono)
                if stop:
                    save_store(run_dir, store)
                    print(f"[STOP] {reason}. Completed {completed_this_run}, skipped {skipped}.")
                    return 0
                seed_a = base_a + idx * 10
                seed_b = base_b + idx * 10
                rec, _, _ = run_single_pair_experiment(
                    K=K,
                    pair_idx=idx,
                    seed_a=seed_a,
                    seed_b=seed_b,
                    method_name=v_name,
                    trainer_cfg_raw=t_cfg,
                    episodes_per_team=cfg_doc["episodesPerTeam"],
                    train_checkpoints=cfg_doc["trainCheckpoints"],
                    readapt_episodes=0,
                    readapt_checkpoints=[],
                    mc_eval_episodes=1000,
                    keep_demo_checkpoints=False,
                )
                rec["experiment"] = "ablation"
                store["records"][key] = rec
                save_store(run_dir, store)
                completed_this_run += 1
                print(
                    f"[ablation] {v_name:18s} K={K} pair={idx} | "
                    f"own={rec['cross']['ownMean']*100:5.1f}% cross={rec['cross']['crossMean']*100:5.1f}% "
                    f"active={0.5*(rec['diagnostics']['A']['activeSymbols']+rec['diagnostics']['B']['activeSymbols']):.1f}/{K} "
                    f"eff={0.5*(rec['diagnostics']['A']['effectiveSymbols']+rec['diagnostics']['B']['effectiveSymbols']):.2f} "
                    f"({rec['elapsedSeconds']:.2f}s)"
                )

    atomic_write_json(run_dir / "config_used.json", cfg_doc)
    print(f"[DONE] mode=ablation run_dir={run_dir} | newly_run={completed_this_run}, skipped={skipped}, total={len(store['records'])}")
    return 0


def run_population(args: argparse.Namespace, cfg_doc: Dict[str, Any], store: Dict[str, Any], run_dir: Path, deadline_mono: float) -> int:
    trainer_cfg = cfg_doc["trainer"]
    k_list = cfg_doc["KList"]
    modes = cfg_doc.get("modes", ["fixed", "rotating"])
    N = cfg_doc.get("N", 3)
    degree = cfg_doc.get("degree", 2)
    ep_per_agent = cfg_doc["episodesPerAgent"]
    n_groups = cfg_doc["numGroups"]
    base_seed = cfg_doc.get("baseSeed", 5001)
    c_hash = config_hash({"trainer": trainer_cfg, "N": N, "degree": degree, "ep": ep_per_agent})

    completed_this_run = 0
    skipped = 0

    for K in k_list:
        cfg = slp.merge_config({**trainer_cfg, "K": K})
        for mode in modes:
            for g in range(n_groups):
                key = f"population|{mode}|{EXPERIMENT_CODE_VERSION}|{c_hash}|K{K}|group{g}"
                if args.resume and key in store["records"]:
                    skipped += 1
                    continue
                stop, reason = should_stop(deadline_mono)
                if stop:
                    save_store(run_dir, store)
                    print(f"[STOP] {reason}. Completed {completed_this_run}, skipped {skipped}.")
                    return 0

                t0 = time.perf_counter()
                seed1 = base_seed + g * 100 + 1
                seed2 = base_seed + g * 100 + 2
                pop1 = slp.create_population(seed1, "P1", mode, N, degree, cfg)
                pop2 = slp.create_population(seed2, "P2", mode, N, degree, cfg)
                slp.train_population_to_episodes_per_agent(pop1, ep_per_agent, cfg)
                slp.train_population_to_episodes_per_agent(pop2, ep_per_agent, cfg)
                ev = slp.evaluate_population_group(pop1, pop2, cfg["noiseP"])
                elapsed = time.perf_counter() - t0

                store["records"][key] = {
                    "experiment": "population",
                    "mode": mode,
                    "K": K,
                    "N": N,
                    "degree": pop1["degree"],
                    "groupIndex": g,
                    "seedPop1": seed1,
                    "seedPop2": seed2,
                    "episodesPerAgent": ep_per_agent,
                    "elapsedSeconds": round(elapsed, 4),
                    "metrics": ev,
                }
                save_store(run_dir, store)
                completed_this_run += 1
                print(
                    f"[pop] K={K} {mode:8s} group={g:2d} | "
                    f"seen={ev['seenWithin']*100:5.1f}% heldOut={ev['heldOutWithin']*100:5.1f}% "
                    f"crossPop={ev['crossPopulation']*100:5.1f}% ({elapsed:.2f}s)"
                )

    atomic_write_json(run_dir / "config_used.json", cfg_doc)
    print(f"[DONE] mode=population run_dir={run_dir} | newly_run={completed_this_run}, skipped={skipped}, total={len(store['records'])}")
    return 0


def run_noise(args: argparse.Namespace, cfg_doc: Dict[str, Any], store: Dict[str, Any], run_dir: Path, deadline_mono: float) -> int:
    trainer_cfg = cfg_doc["trainer"]
    k_list = cfg_doc["KList"]
    noise_levels_base = cfg_doc["noiseLevels"]
    n_pairs = cfg_doc["numSeedPairs"]
    ep_per_team = cfg_doc["episodesPerTeam"]
    base_a = cfg_doc.get("baseSeedA", 7001)
    base_b = cfg_doc.get("baseSeedB", 8001)
    c_hash = config_hash({"trainer": trainer_cfg, "ep": ep_per_team, "levels": noise_levels_base})

    completed_this_run = 0
    skipped = 0

    for K in k_list:
        chaos_p = (K - 1) / K
        levels = sorted(set(list(noise_levels_base) + [chaos_p]))
        for idx in range(n_pairs):
            key = f"noise|{EXPERIMENT_CODE_VERSION}|{c_hash}|K{K}|pair{idx}"
            if args.resume and key in store["records"]:
                skipped += 1
                continue
            stop, reason = should_stop(deadline_mono)
            if stop:
                save_store(run_dir, store)
                print(f"[STOP] {reason}. Completed {completed_this_run}, skipped {skipped}.")
                return 0

            t0 = time.perf_counter()
            seed_a = base_a + idx * 10
            seed_b = base_b + idx * 10
            # Train clean baseline once (p_train = 0)
            clean_cfg = slp.merge_config({**trainer_cfg, "K": K, "noiseP": 0.0})
            clean_a = slp.create_pair_state(seed_a, "A", clean_cfg)
            clean_b = slp.create_pair_state(seed_b, "B", clean_cfg)
            slp.train_pair_to_episodes(clean_a, ep_per_team, clean_cfg)
            slp.train_pair_to_episodes(clean_b, ep_per_team, clean_cfg)

            rows = []
            for p_val in levels:
                # Evaluate clean-trained under test noise p_val
                clean_eval = slp.compute_cross_team_matrix(clean_a, clean_b, p_val)
                # Train noise-aware under p_train = p_val
                if p_val == 0.0:
                    noisy_eval_at_p = clean_eval
                    noisy_eval_at_0 = clean_eval
                else:
                    n_cfg = slp.merge_config({**trainer_cfg, "K": K, "noiseP": p_val})
                    na = slp.create_pair_state(seed_a, "A", n_cfg)
                    nb = slp.create_pair_state(seed_b, "B", n_cfg)
                    slp.train_pair_to_episodes(na, ep_per_team, n_cfg)
                    slp.train_pair_to_episodes(nb, ep_per_team, n_cfg)
                    noisy_eval_at_p = slp.compute_cross_team_matrix(na, nb, p_val)
                    noisy_eval_at_0 = slp.compute_cross_team_matrix(na, nb, 0.0)

                if abs(p_val - chaos_p) < 1e-12:
                    assert abs(clean_eval["ownMean"] - 0.125) < 1e-12, "Chaos noise invariant violated!"
                    assert abs(noisy_eval_at_p["ownMean"] - 0.125) < 1e-12, "Chaos noise invariant violated!"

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
                "K": K,
                "pairIndex": idx,
                "seedA": seed_a,
                "seedB": seed_b,
                "episodesPerTeam": ep_per_team,
                "elapsedSeconds": round(elapsed, 4),
                "levels": rows,
            }
            save_store(run_dir, store)
            completed_this_run += 1
            p20 = [r for r in rows if abs(r["noiseP"] - 0.2) < 1e-9]
            msg = ""
            if p20:
                r = p20[0]
                msg = f"p=0.2 cleanTr={r['cleanTrain_testP_own']*100:.1f}% noiseTr={r['noiseTrain_testP_own']*100:.1f}%"
            print(f"[noise] K={K} pair={idx:2d} | {msg} ({elapsed:.2f}s)")

    atomic_write_json(run_dir / "config_used.json", cfg_doc)
    print(f"[DONE] mode=noise run_dir={run_dir} | newly_run={completed_this_run}, skipped={skipped}, total={len(store['records'])}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="SignalLab offline experiment runner")
    parser.add_argument("--mode", choices=["smoke", "ablation", "main", "population", "noise"], default="smoke")
    parser.add_argument("--config", type=str, default="configs/baseline.json")
    parser.add_argument("--run-dir", type=str, default="runs/001")
    parser.add_argument("--minutes", type=float, default=15.0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    cfg_path = (ROOT / args.config) if not os.path.isabs(args.config) else Path(args.config)
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg_doc = json.load(f)

    run_dir = (ROOT / args.run_dir) if not os.path.isabs(args.run_dir) else Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    store = load_store(run_dir, args.resume)
    deadline_mono = time.monotonic() + max(0.05, args.minutes) * 60.0

    if args.mode in ("smoke", "main"):
        return run_smoke_or_main(args, cfg_doc, store, run_dir, deadline_mono)
    if args.mode == "ablation":
        return run_ablation(args, cfg_doc, store, run_dir, deadline_mono)
    if args.mode == "population":
        return run_population(args, cfg_doc, store, run_dir, deadline_mono)
    if args.mode == "noise":
        return run_noise(args, cfg_doc, store, run_dir, deadline_mono)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
