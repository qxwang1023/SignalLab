"""
SignalLab v0.7.0 Y13b Large-Sample Fair-Matched Confirmation Runner (runs/043, n=40 unseen pairs / 80 dirs).

Tests locked P50_NORM_1000_LR10 against ALL FOUR fair controls:
- UL_S (lr=8), UL_S_LR10 (lr=10), P50 (lr=8), P50_LR10 (lr=10)
Saves exact raw float64 logits at ep=5000 + frozen pre-swap originals for standalone `python -S` verification.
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
from typing import Any, Dict, List, Tuple

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import signallab_py as slp
import run_validation as rv
from study_archive import read_resume

STOP_FILE = ROOT / "STOP_REQUESTED"
ONE_SHOT_FULL_ALPHA = 0.96 ** 80


def atomic_write_json(path: Path, data: Any, pretty: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        if pretty:
            json.dump(data, f, ensure_ascii=False, indent=2)
        else:
            json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    for attempt in range(15):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 14:
                raise
            time.sleep(0.05 * (attempt + 1))


def clone_pol(pol: Dict[str, Any]) -> Dict[str, Any]:
    return {"role": pol["role"], "id": pol["id"], "K": pol["K"], "logits": slp.clone_matrix(pol["logits"])}


def scale_pol(pol: Dict[str, Any], alpha: float) -> None:
    if alpha != 1.0:
        for row in pol["logits"]:
            for j in range(len(row)):
                row[j] *= alpha


def centered_frob_norm(logits: List[List[float]]) -> float:
    acc = 0.0
    for row in logits:
        m = sum(row) / len(row)
        for x in row:
            d = x - m
            acc += d * d
    return math.sqrt(acc)


def set_centered_frob_norm(pol: Dict[str, Any], target_norm: float) -> None:
    cur = centered_frob_norm(pol["logits"])
    if cur <= 1e-12:
        return
    s = target_norm / cur
    for i, row in enumerate(pol["logits"]):
        m = sum(row) / len(row)
        pol["logits"][i] = [(x - m) * s for x in row]


def eval_sr(s_pol: Dict[str, Any], r_pol: Dict[str, Any]) -> Tuple[float, float]:
    sm = slp.softmax_matrix(s_pol["logits"])
    rm = slp.softmax_matrix(r_pol["logits"])
    return slp.compute_analytical_accuracy(sm, rm, 0.0), slp.compute_greedy_accuracy(sm, rm, 0.0)


def run_arm(arm: str, s_init: Dict[str, Any], r_init: Dict[str, Any], r_orig: Dict[str, Any], s_orig: Dict[str, Any], dir_seed: int, d: str, base_cfg: Dict[str, Any]) -> Dict[str, Any]:
    sp, rp = clone_pol(s_init), clone_pol(r_init)
    lr = 10.0 if "LR10" in arm else 8.0
    is_uls = arm.startswith("UL_S")
    if is_uls:
        scale_pol(sp, ONE_SHOT_FULL_ALPHA)
        upd_s, upd_r = True, False
    else:
        scale_pol(sp, 0.50)
        scale_pol(rp, 0.50)
        upd_s, upd_r = True, True
    s_n0 = centered_frob_norm(sp["logits"])
    r_n0 = centered_frob_norm(rp["logits"])
    cfg_a = slp.merge_config({**base_cfg, "lr": lr})
    pair = slp.create_readapt_state(sp, rp, dir_seed, f"y13b-{arm}", rng_tag=f"y13b-{d}")
    while int(pair["episodes"]) < 5000:
        slp.train_batch_selective_instrumented(pair, cfg_a, decay_factor=1.0, decay_until=0, update_sender=upd_s, update_receiver=upd_r)
        if arm == "P50_NORM_1000_LR10" and int(pair["episodes"]) <= 1000:
            set_centered_frob_norm(pair["sender"], s_n0)
            set_centered_frob_norm(pair["receiver"], r_n0)
    ns, ng = eval_sr(pair["sender"], pair["receiver"])
    sa, sg = eval_sr(pair["sender"], r_orig)
    ra, rg = eval_sr(s_orig, pair["receiver"])
    return {
        "N": float(ns), "N_greedy": float(ng),
        "S": float(sa), "R": float(ra), "M": 0.5 * (float(sa) + float(ra)), "W": min(float(sa), float(ra)),
        "S_greedy": float(sg), "R_greedy": float(rg), "W_greedy": min(float(sg), float(rg)),
        "logits5k": {"S": slp.clone_matrix(pair["sender"]["logits"]), "R": slp.clone_matrix(pair["receiver"]["logits"])},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="SignalLab Y13b n=40 Fair-Matched Confirmation of P50_NORM_1000_LR10")
    ap.add_argument("--config", default=str(ROOT / "configs" / "v070_y13b_norm1000_lr10_confirm.json"))
    ap.add_argument("--run-dir", default="runs/043")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--minutes", type=float, default=2.3)
    args = ap.parse_args()

    cfg_doc = json.loads(Path(args.config).read_text(encoding="utf-8"))
    arms = list(cfg_doc["arms"])
    study_id = cfg_doc["studyId"]
    plan_hash = rv.canonical_hash(cfg_doc)
    run_dir = Path(args.run_dir)
    mp, rp = run_dir / "run_manifest.json", run_dir / "results.json"

    if run_dir.exists() and any(run_dir.iterdir()):
        if not args.resume:
            print(f"[ERROR] {run_dir} non-empty; pass --resume.", file=sys.stderr)
            return 2
        try:
            store = read_resume(run_dir, plan_hash, __file__)
        except (KeyError, TypeError, ValueError) as exc:
            print(f"[ERROR] Cannot resume {run_dir}: {exc}", file=sys.stderr)
            return 2
    else:
        run_dir.mkdir(parents=True, exist_ok=True)
        now = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
        atomic_write_json(run_dir / "config_used.json", cfg_doc, pretty=True)
        manifest = {
            "schemaVersion": "signallab-y13b-confirm-v1", "createdAt": now, "studyId": study_id, "planHash": plan_hash,
            "coreLfSha256": hashlib.sha256((ROOT / "scripts" / "signallab_py.py").read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
            "runnerLfSha256": hashlib.sha256(Path(__file__).resolve().read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
            "effectiveSpec": cfg_doc,
        }
        atomic_write_json(mp, manifest, pretty=True)
        store = {"schemaVersion": "signallab-y13b-confirm-v1", "studyId": study_id, "planHash": plan_hash, "createdAt": now, "updatedAt": now, "effectiveSpec": cfg_doc, "records": {}}
        atomic_write_json(rp, store)

    base_cfg = slp.merge_config({**cfg_doc["trainer"], "K": int(cfg_doc["K"]), "noiseP": float(cfg_doc["noiseP"]), "algoVersion": cfg_doc["algoVersion"]})
    deadline = time.monotonic() + max(0.2, args.minutes) * 60.0
    n_pairs = int(cfg_doc["numSeedPairs"])
    for idx in range(n_pairs):
        sA = int(cfg_doc["baseSeedA"]) + idx * int(cfg_doc["seedStep"])
        sB = int(cfg_doc["baseSeedB"]) + idx * int(cfg_doc["seedStep"])
        key = f"{study_id}|{plan_hash[:12]}|pair{idx:02d}|s{sA}_{sB}"
        if args.resume and key in store["records"]:
            continue
        if STOP_FILE.exists():
            print(f"[STOP] STOP_REQUESTED. total={len(store['records'])}/{n_pairs}")
            return 0
        if time.monotonic() >= deadline:
            print(f"[STOP] Time budget reached. total={len(store['records'])}/{n_pairs}")
            return 0
        t0 = time.perf_counter()
        ta = slp.create_pair_state(sA, "A", base_cfg)
        tb = slp.create_pair_state(sB, "B", base_cfg)
        slp.train_pair_to_episodes(ta, int(cfg_doc["pretrainEpisodes"]), base_cfg)
        slp.train_pair_to_episodes(tb, int(cfg_doc["pretrainEpisodes"]), base_cfg)
        dirs_out = {}
        for d in ("AB", "BA"):
            if d == "AB":
                s_init, r_init, r_orig, s_orig, dseed = ta["sender"], tb["receiver"], ta["receiver"], tb["sender"], sA * 31 + sB
            else:
                s_init, r_init, r_orig, s_orig, dseed = tb["sender"], ta["receiver"], tb["receiver"], ta["sender"], sB * 31 + sA
            dirs_out[d] = {
                "dirSeed": dseed,
                "frozenOriginals": {"rOrigLogits": slp.clone_matrix(r_orig["logits"]), "sOrigLogits": slp.clone_matrix(s_orig["logits"])},
                "arms": {a: run_arm(a, s_init, r_init, r_orig, s_orig, dseed, d, base_cfg) for a in arms},
            }
        elapsed = time.perf_counter() - t0
        store["records"][key] = {"pairIndex": idx, "seedA": sA, "seedB": sB, "directions": dirs_out, "elapsedSeconds": round(elapsed, 4)}
        store["updatedAt"] = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
        atomic_write_json(rp, store)
        if idx % 5 == 0 or idx == n_pairs - 1:
            p_w = 0.5 * (dirs_out["AB"]["arms"]["P50"]["W"] + dirs_out["BA"]["arms"]["P50"]["W"]) * 100
            c_w = 0.5 * (dirs_out["AB"]["arms"]["P50_NORM_1000_LR10"]["W"] + dirs_out["BA"]["arms"]["P50_NORM_1000_LR10"]["W"]) * 100
            c_n = 0.5 * (dirs_out["AB"]["arms"]["P50_NORM_1000_LR10"]["N"] + dirs_out["BA"]["arms"]["P50_NORM_1000_LR10"]["N"]) * 100
            print(f"[{study_id}] pair={idx:02d}/{n_pairs} ({sA}/{sB}) P50 W={p_w:4.1f}% vs NORM1000_LR10 N={c_n:5.1f}% W={c_w:4.1f}% ({elapsed:.2f}s)")

    print(f"[DONE] {study_id} total={len(store['records'])}/{n_pairs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
