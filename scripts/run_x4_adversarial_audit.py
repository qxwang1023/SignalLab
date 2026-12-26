#!/usr/bin/env python3
"""
Exploratory Extension X4: Adversarial Fault-Injection, Clean-Room Recovery,
and Alternate-Code-Path Verification Audit.

Strictly operates in a unique sandbox under .tmp/ (cleaned up on exit) and NEVER
mutates workspace runs/, versions/, or historical files.

Covers all three X4 pillars for v0.6.0 adversarial & clean-room verification:
  1. Six isolated fault injections across:
       (a) learning rate mutation on resume
       (b) intervention direction / frozen-side drift
       (c) anneal/episode clock tampering
       (d) cross-study seed collision
       (e) swapped study labels
       (f) tampered report + experiment_data.js (even when both agree!)
  2. Clean-room recovery from ONLY raw runs/ + public source (zero pre-existing
     reports/ or data/experiment_data.js), running blank-slate rebuild + report +
     independent verifiers, confirming byte/content parity with workspace.
  3. Independent alternate-code-path recomputation (zero imports of signallab_py.py,
     experiment.py, or report.py!) from seeds of:
       - worst 3 pairs (by UL_S - E origMean@5k, plus worst 3 by UL_S - E newSoft@5k)
       - pre-set random 3 pairs [3, 11, 17]
     of confirmation run runs/017 across ALL 5 arms (A, B, C, E, UL_S) and ALL
     checkpoints, verifying exact numerical + RNG-state parity (< 1e-12).

Outputs: reports/x4_adversarial_audit.json
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import shutil
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
PRESET_RANDOM_PAIRS = [3, 11, 17]


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def run_cmd(cmd: List[str], cwd: Path) -> Tuple[int, str, str]:
    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, encoding="utf-8", errors="replace")
    return proc.returncode, proc.stdout, proc.stderr


# =========================================================================
# STANDALONE ALTERNATE CODE PATH (zero imports of signallab_py/experiment!)
# =========================================================================
def _alt_hash_seed(seed: Any) -> int:
    h = 2166136261
    for ch in str(seed):
        h = ((h ^ ord(ch)) * 16777619) & 0xFFFFFFFF
    h = ((h ^ (h >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF
    h = (h ^ (h >> 16)) & 0xFFFFFFFF
    return h


def _alt_derive_seed(base: Any, salt: str) -> int:
    return _alt_hash_seed(f"{base}::{salt}")


class _AltMulberry32:
    def __init__(self, seed: Any):
        self.state = _alt_hash_seed(seed)

    def next_u32(self) -> int:
        self.state = (self.state + 0x6D2B79F5) & 0xFFFFFFFF
        t = ((self.state ^ (self.state >> 15)) * (1 | self.state)) & 0xFFFFFFFF
        t = (((t + (((t ^ (t >> 7)) * (61 | t)) & 0xFFFFFFFF)) & 0xFFFFFFFF) ^ t) & 0xFFFFFFFF
        return (t ^ (t >> 14)) & 0xFFFFFFFF

    def next_f(self) -> float:
        return self.next_u32() / 4294967296.0


def _alt_softmax_rows(logits: List[List[float]]) -> List[List[float]]:
    out = []
    for row in logits:
        m = max(row)
        ex = [math.exp(v - m) for v in row]
        s = sum(ex)
        out.append([e / s for e in ex])
    return out


def _alt_acc_no_noise(S: List[List[float]], R: List[List[float]]) -> float:
    tot = 0.0
    K = len(S[0])
    for t in range(8):
        s_row = S[t]
        p = 0.0
        for m in range(K):
            p += s_row[m] * R[m][t]
        tot += p
    return tot / 8.0


def _alt_argmax(row: List[float]) -> int:
    bi, bv = 0, row[0]
    for i in range(1, len(row)):
        if row[i] > bv:
            bv = row[i]
            bi = i
    return bi


def _alt_greedy_no_noise(S: List[List[float]], R: List[List[float]]) -> float:
    hits = 0
    for t in range(8):
        sm = _alt_argmax(S[t])
        if _alt_argmax(R[sm]) == t:
            hits += 1
    return hits / 8.0


def _alt_init_pair(seed: int, label: str, K: int, init_scale: float) -> Dict[str, Any]:
    sr = _AltMulberry32(_alt_derive_seed(seed, f"{label}-sender-init"))
    rr = _AltMulberry32(_alt_derive_seed(seed, f"{label}-receiver-init"))
    tr = _AltMulberry32(_alt_derive_seed(seed, f"{label}-train"))
    s_mat = [[(sr.next_f() * 2.0 - 1.0) * init_scale for _ in range(K)] for _ in range(8)]
    r_mat = [[(rr.next_f() * 2.0 - 1.0) * init_scale for _ in range(8)] for _ in range(K)]
    return {"S": s_mat, "R": r_mat, "rng": tr, "ep": 0, "rew": []}


def _alt_train_batch(
    st: Dict[str, Any],
    K: int,
    B: int,
    lr: float,
    ent_start: float,
    ent_end: float,
    ent_decay: int,
    marg_start: float,
    marg_end: float,
    marg_decay: int,
    base_win: int,
    anneal_ep: int,
    update_s: bool = True,
    update_r: bool = True,
    decay_factor: float = 1.0,
    decay_until: int = 0,
    display_ep: int = 0,
) -> None:
    if decay_factor < 1.0 and display_ep < decay_until:
        for row in st["S"]:
            for j in range(K):
                row[j] *= decay_factor
        for row in st["R"]:
            for j in range(8):
                row[j] *= decay_factor

    S = _alt_softmax_rows(st["S"])
    R = _alt_softmax_rows(st["R"])
    rew_list = st["rew"]
    base = (sum(rew_list) / len(rew_list)) if rew_list else 0.125
    gS = [[0.0] * K for _ in range(8)]
    gR = [[0.0] * 8 for _ in range(K)]
    hits = 0
    state = st["rng"].state
    km1 = K - 1
    for _ in range(B):
        state = (state + 0x6D2B79F5) & 0xFFFFFFFF
        t = ((state ^ (state >> 15)) * (1 | state)) & 0xFFFFFFFF
        t = (((t + (((t ^ (t >> 7)) * (61 | t)) & 0xFFFFFFFF)) & 0xFFFFFFFF) ^ t) & 0xFFFFFFFF
        target = ((t ^ (t >> 14)) & 0xFFFFFFFF) & 7

        state = (state + 0x6D2B79F5) & 0xFFFFFFFF
        t = ((state ^ (state >> 15)) * (1 | state)) & 0xFFFFFFFF
        t = (((t + (((t ^ (t >> 7)) * (61 | t)) & 0xFFFFFFFF)) & 0xFFFFFFFF) ^ t) & 0xFFFFFFFF
        u_s = ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0
        s_row = S[target]
        acc = 0.0
        sent = km1
        for k in range(K):
            acc += s_row[k]
            if u_s < acc:
                sent = k
                break

        state = (state + 0x6D2B79F5) & 0xFFFFFFFF
        t = ((state ^ (state >> 15)) * (1 | state)) & 0xFFFFFFFF
        t = (((t + (((t ^ (t >> 7)) * (61 | t)) & 0xFFFFFFFF)) & 0xFFFFFFFF) ^ t) & 0xFFFFFFFF
        u_r = ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0
        r_row = R[sent]
        acc = 0.0
        choice = 7
        for c in range(8):
            acc += r_row[c]
            if u_r < acc:
                choice = c
                break

        if choice == target:
            hits += 1
            adv = 1.0 - base
        else:
            adv = -base
        gs_row = gS[target]
        gr_row = gR[sent]
        for k in range(K):
            gs_row[k] += adv * ((1.0 if k == sent else 0.0) - s_row[k])
        for c in range(8):
            gr_row[c] += adv * ((1.0 if c == choice else 0.0) - r_row[c])
    st["rng"].state = state

    inv_b = 1.0 / B
    for t in range(8):
        gs_row = gS[t]
        for k in range(K):
            gs_row[k] *= inv_b
    for m in range(K):
        gr_row = gR[m]
        for c in range(8):
            gr_row[c] *= inv_b

    _log = math.log
    prog_h = min(1.0, max(0.0, anneal_ep / ent_decay)) if ent_decay > 0 else 1.0
    lambda_h = ent_start + (ent_end - ent_start) * prog_h
    if lambda_h > 0.0:
        scale_s = lambda_h / 8.0
        for t in range(8):
            p_row = S[t]
            H = 0.0
            for p in p_row:
                if p > 0.0:
                    H -= p * _log(p)
            gs_row = gS[t]
            for k in range(K):
                p = p_row[k]
                if p > 0.0:
                    gs_row[k] += scale_s * (-p * (_log(p) + H))
        scale_r = lambda_h / K
        for m in range(K):
            p_row = R[m]
            H = 0.0
            for p in p_row:
                if p > 0.0:
                    H -= p * _log(p)
            gr_row = gR[m]
            for c in range(8):
                p = p_row[c]
                if p > 0.0:
                    gr_row[c] += scale_r * (-p * (_log(p) + H))

    prog_m = min(1.0, max(0.0, anneal_ep / marg_decay)) if marg_decay > 0 else 1.0
    lambda_m = marg_start + (marg_end - marg_start) * prog_m
    if lambda_m > 0.0:
        u_marg = [0.0] * K
        for t in range(8):
            s_row = S[t]
            for k in range(K):
                u_marg[k] += s_row[k] / 8.0
        log_u = [_log(uk) if uk > 1e-15 else _log(1e-15) for uk in u_marg]
        scale_m = lambda_m / 8.0
        for t in range(8):
            p_row = S[t]
            exp_log_u = sum(p_row[k] * log_u[k] for k in range(K))
            gs_row = gS[t]
            for k in range(K):
                gs_row[k] += scale_m * (-p_row[k] * (log_u[k] - exp_log_u))

    if update_s:
        for t in range(8):
            for k in range(K):
                st["S"][t][k] += lr * gS[t][k]
    if update_r:
        for m in range(K):
            for c in range(8):
                st["R"][m][c] += lr * gR[m][c]

    st["rew"].append(hits / B)
    if len(st["rew"]) > base_win:
        st["rew"] = st["rew"][-base_win:]
    st["ep"] += B


def verify_alternate_path_runs017() -> Dict[str, Any]:
    store = json.loads((ROOT / "runs" / "017" / "results.json").read_text(encoding="utf-8"))
    spec = json.loads((ROOT / "runs" / "017" / "run_manifest.json").read_text(encoding="utf-8"))["effectiveSpec"]
    K = int(spec["K"])
    tr = spec["trainer"]
    B = int(tr["batchSize"])
    lr = float(tr["lr"])
    ent_start = float(tr["entropyStart"])
    ent_end = float(tr["entropyEnd"])
    ent_decay = int(tr["entropyDecayEpisodes"])
    marg_start = float(tr["marginalEntropyStart"])
    marg_end = float(tr["marginalEntropyEnd"])
    marg_decay = int(tr["marginalEntropyDecayEpisodes"])
    base_win = int(tr["baselineWindow"])
    init_scale = float(tr["initScale"])
    pre_ep = int(spec["pretrainEpisodes"])
    ra_ep = int(spec["readaptEpisodes"])
    cps = list(spec["checkpoints"])
    rng_prefix = str(spec["rngTagPrefix"])
    ci5 = cps.index(5000)

    records = sorted(store["records"].values(), key=lambda r: int(r["pairIndex"]))
    by_orig = sorted(
        records,
        key=lambda r: 0.5 * (
            (r["directions"]["AB"]["arms"]["UL_S"]["checkpoints"][ci5]["returnToOriginal"]["meanRetention"] - r["directions"]["AB"]["arms"]["E"]["checkpoints"][ci5]["returnToOriginal"]["meanRetention"])
            + (r["directions"]["BA"]["arms"]["UL_S"]["checkpoints"][ci5]["returnToOriginal"]["meanRetention"] - r["directions"]["BA"]["arms"]["E"]["checkpoints"][ci5]["returnToOriginal"]["meanRetention"])
        ),
    )
    by_new = sorted(
        records,
        key=lambda r: 0.5 * (
            (r["directions"]["AB"]["arms"]["UL_S"]["checkpoints"][ci5]["analytical"] - r["directions"]["AB"]["arms"]["E"]["checkpoints"][ci5]["analytical"])
            + (r["directions"]["BA"]["arms"]["UL_S"]["checkpoints"][ci5]["analytical"] - r["directions"]["BA"]["arms"]["E"]["checkpoints"][ci5]["analytical"])
        ),
    )
    worst3_orig = [int(r["pairIndex"]) for r in by_orig[:3]]
    worst3_new = [int(r["pairIndex"]) for r in by_new[:3]]
    target_indices = sorted(set(worst3_orig + worst3_new + PRESET_RANDOM_PAIRS))

    mult_e = 0.96 ** (2000 // B)
    max_ana_err = 0.0
    max_greedy_err = 0.0
    max_ret_err = 0.0
    rng_mismatches = 0
    checked_nodes = 0
    rec_by_idx = {int(r["pairIndex"]): r for r in records}

    for pidx in target_indices:
        rec = rec_by_idx[pidx]
        sa, sb = int(rec["seedA"]), int(rec["seedB"])
        team_a = _alt_init_pair(sa, "A", K, init_scale)
        team_b = _alt_init_pair(sb, "B", K, init_scale)
        for _ in range(pre_ep // B):
            _alt_train_batch(team_a, K, B, lr, ent_start, ent_end, ent_decay, marg_start, marg_end, marg_decay, base_win, team_a["ep"])
            _alt_train_batch(team_b, K, B, lr, ent_start, ent_end, ent_decay, marg_start, marg_end, marg_decay, base_win, team_b["ep"])

        SA0 = _alt_softmax_rows(team_a["S"])
        RA0 = _alt_softmax_rows(team_a["R"])
        SB0 = _alt_softmax_rows(team_b["S"])
        RB0 = _alt_softmax_rows(team_b["R"])

        for direction in ("AB", "BA"):
            if direction == "AB":
                s_init = [row[:] for row in team_a["S"]]
                r_init = [row[:] for row in team_b["R"]]
                orig_r_partner, orig_s_partner = RA0, SB0
                dir_seed = sa * 31 + sb
            else:
                s_init = [row[:] for row in team_b["S"]]
                r_init = [row[:] for row in team_a["R"]]
                orig_r_partner, orig_s_partner = RB0, SA0
                dir_seed = sb * 31 + sa

            sc_seed = _alt_derive_seed(dir_seed, f"{rng_prefix}-{direction}-scratch-init")
            sc_base = _alt_init_pair(sc_seed, f"Scratch_{direction}", K, init_scale)

            for arm in ("A", "B", "C", "E", "UL_S"):
                st = {
                    "S": [row[:] for row in (sc_base["S"] if arm == "C" else s_init)],
                    "R": [row[:] for row in (sc_base["R"] if arm == "C" else r_init)],
                    "rng": _AltMulberry32(_alt_derive_seed(dir_seed, f"{rng_prefix}-{direction}-train")),
                    "ep": 0,
                    "rew": [],
                }
                stored_cps = rec["directions"][direction]["arms"][arm]["checkpoints"]
                cp_map = {int(pt["episodes"]): pt for pt in stored_cps}

                def check_pt(ep_val: int) -> None:
                    nonlocal max_ana_err, max_greedy_err, max_ret_err, rng_mismatches, checked_nodes
                    pt = cp_map[ep_val]
                    S_cur = _alt_softmax_rows(st["S"])
                    R_cur = _alt_softmax_rows(st["R"])
                    ana = _alt_acc_no_noise(S_cur, R_cur)
                    grd = _alt_greedy_no_noise(S_cur, R_cur)
                    max_ana_err = max(max_ana_err, abs(ana - pt["analytical"]))
                    max_greedy_err = max(max_greedy_err, abs(grd - pt["greedy"]))
                    if st["rng"].state != pt["rngState"]:
                        rng_mismatches += 1
                    if "returnToOriginal" in pt:
                        sb_acc = _alt_acc_no_noise(S_cur, orig_r_partner)
                        rb_acc = _alt_acc_no_noise(orig_s_partner, R_cur)
                        max_ret_err = max(max_ret_err, abs(round(sb_acc, 6) - pt["returnToOriginal"]["senderBack"]))
                        max_ret_err = max(max_ret_err, abs(round(rb_acc, 6) - pt["returnToOriginal"]["receiverBack"]))
                    checked_nodes += 1

                check_pt(0)
                if arm == "E":
                    for row in st["S"]:
                        for j in range(K):
                            row[j] *= mult_e
                    for row in st["R"]:
                        for j in range(8):
                            row[j] *= mult_e
                elif arm == "UL_S":
                    for row in st["S"]:
                        for j in range(K):
                            row[j] *= mult_e

                for step_i in range(ra_ep // B):
                    disp_ep = step_i * B
                    _alt_train_batch(
                        st, K, B, lr, ent_start, ent_end, ent_decay, marg_start, marg_end, marg_decay, base_win,
                        anneal_ep=disp_ep,
                        update_s=True,
                        update_r=(arm != "UL_S"),
                        decay_factor=(0.96 if arm == "B" else 1.0),
                        decay_until=(2000 if arm == "B" else 0),
                        display_ep=disp_ep,
                    )
                    if (disp_ep + B) in cp_map:
                        check_pt(disp_ep + B)

    passed = (max_ana_err < 1e-12) and (max_greedy_err < 1e-12) and (max_ret_err <= 1e-6) and (rng_mismatches == 0)
    return {
        "passed": passed,
        "worst3ByOrigGain": worst3_orig,
        "worst3ByNewDiff": worst3_new,
        "presetRandom3": PRESET_RANDOM_PAIRS,
        "allAuditedPairIndices": target_indices,
        "checkedNodes": checked_nodes,
        "maxAbsAnalyticalErr": max_ana_err,
        "maxAbsGreedyErr": max_greedy_err,
        "maxAbsReturnRoundingErr": max_ret_err,
        "rngStateMismatches": rng_mismatches,
    }


def run_six_fault_injections(sandbox: Path) -> List[Dict[str, Any]]:
    results = []

    # Fault 1: Learning-rate mutation on resume (017 copy drop last pair + change lr to 4.0)
    f1_dir = sandbox / "f1_lr_resume"
    f1_run = f1_dir / "run017_copy"
    shutil.copytree(ROOT / "runs" / "017", f1_run)
    d17 = json.loads((f1_run / "results.json").read_text(encoding="utf-8"))
    last_k = sorted(d17["records"].keys())[-1]
    del d17["records"][last_k]
    (f1_run / "results.json").write_text(json.dumps(d17), encoding="utf-8")
    cfg17 = json.loads((ROOT / "configs" / "retention_confirm.json").read_text(encoding="utf-8"))
    cfg17["trainer"]["lr"] = 4.0
    f1_cfg = f1_dir / "bad_lr_cfg.json"
    f1_cfg.write_text(json.dumps(cfg17), encoding="utf-8")
    rc, out, err = run_cmd(
        [sys.executable, str(ROOT / "experiment.py"), "--mode", "retention_study", "--config", str(f1_cfg),
         "--algo-version", "py-ref-v1", "--run-dir", str(f1_run), "--resume", "--minutes", "1"],
        cwd=ROOT,
    )
    results.append({
        "id": "fault_1_lr_mutation_on_resume",
        "caught": rc != 0,
        "exitCode": rc,
        "detail": (err or out).strip().splitlines()[-1] if (err or out).strip() else "",
    })

    # Fault 2: Intervention direction / frozen-side drift in UL_S
    f2_dir = sandbox / "f2_frozen_drift"
    shutil.copytree(ROOT / "runs" / "017", f2_dir)
    d17_b = json.loads((f2_dir / "results.json").read_text(encoding="utf-8"))
    first_k = sorted(d17_b["records"].keys())[0]
    d17_b["records"][first_k]["directions"]["AB"]["arms"]["UL_S"]["finalReceiverFingerprint"] = "0" * 64
    (f2_dir / "results.json").write_text(json.dumps(d17_b), encoding="utf-8")
    rc2, out2, err2 = run_cmd(
        [sys.executable, "-S", str(ROOT / "scripts" / "verify_q43_confirmation_independent.py"),
         "--run-dir", str(f2_dir), "--out", str(f2_dir / "out.json"), "--pairs-csv", str(f2_dir / "out.csv")],
        cwd=ROOT,
    )
    results.append({
        "id": "fault_2_intervention_frozen_side_drift",
        "caught": rc2 != 0,
        "exitCode": rc2,
        "detail": (err2 or out2).strip().splitlines()[-1] if (err2 or out2).strip() else "",
    })

    # Fault 3: Anneal clock tampering on Arm G in runs/011
    f3_dir = sandbox / "f3_clock_tamper"
    shutil.copytree(ROOT / "runs" / "011", f3_dir)
    d11 = json.loads((f3_dir / "results.json").read_text(encoding="utf-8"))
    k11 = sorted(d11["records"].keys())[0]
    for pt in d11["records"][k11]["directions"]["AB"]["arms"]["G"]["checkpoints"]:
        if pt["episodes"] == 5000:
            pt["annealEpisodes"] = 5000  # illegal! Arm G annealEpisodes must be 3000
    (f3_dir / "results.json").write_text(json.dumps(d11), encoding="utf-8")
    rc3, out3, err3 = run_cmd(
        [sys.executable, "-S", str(ROOT / "report.py"),
         "--forgetting-mechanisms", str(f3_dir),
         "--out-dir", str(sandbox / "f3_out"),
         "--data-dir", str(sandbox / "f3_data"),
         "--allow-custom-runs"],
        cwd=ROOT,
    )
    results.append({
        "id": "fault_3_anneal_clock_tampering",
        "caught": rc3 != 0,
        "exitCode": rc3,
        "detail": (err3 or out3).strip().splitlines()[-1] if (err3 or out3).strip() else "",
    })

    # Fault 4: Cross-study seed collision (copy pair 0 seed from screening 016 into confirmation 017)
    f4_dir = sandbox / "f4_seed_collision"
    shutil.copytree(ROOT / "runs" / "017", f4_dir)
    d17_s = json.loads((f4_dir / "results.json").read_text(encoding="utf-8"))
    k17 = sorted(d17_s["records"].keys())[0]
    d17_s["records"][k17]["seedA"] = 23001
    d17_s["records"][k17]["seedB"] = 24001
    (f4_dir / "results.json").write_text(json.dumps(d17_s), encoding="utf-8")
    rc4, out4, err4 = run_cmd(
        [sys.executable, "-S", str(ROOT / "scripts" / "verify_q43_confirmation_independent.py"),
         "--run-dir", str(f4_dir), "--out", str(f4_dir / "out.json"), "--pairs-csv", str(f4_dir / "out.csv")],
        cwd=ROOT,
    )
    results.append({
        "id": "fault_4_cross_study_seed_collision",
        "caught": rc4 != 0,
        "exitCode": rc4,
        "detail": (err4 or out4).strip().splitlines()[-1] if (err4 or out4).strip() else "",
    })

    # Fault 5: Swapped study labels (--ext-k4 runs/015 --ext-noise runs/014)
    f5_dir = sandbox / "f5_swapped_labels"
    f5_dir.mkdir(parents=True)
    rc5, out5, err5 = run_cmd(
        [sys.executable, "-S", str(ROOT / "report.py"),
         "--ext-k4", str(ROOT / "runs" / "015"),
         "--ext-noise", str(ROOT / "runs" / "014"),
         "--out-dir", str(f5_dir / "reports"),
         "--data-dir", str(f5_dir / "data")],
        cwd=ROOT,
    )
    no_partial = not (f5_dir / "reports" / "summary.json").exists()
    results.append({
        "id": "fault_5_swapped_study_labels",
        "caught": (rc5 != 0) and no_partial,
        "exitCode": rc5,
        "noPartialOutput": no_partial,
        "detail": (err5 or out5).strip().splitlines()[-1] if (err5 or out5).strip() else "",
    })

    # Fault 6: Tampered report + experiment_data.js agreeing on a plausible lie inside isolated copy
    f6_root = sandbox / "f6_tampered_root"
    (f6_root / "scripts").mkdir(parents=True)
    (f6_root / "reports").mkdir(parents=True)
    (f6_root / "data").mkdir(parents=True)
    shutil.copy2(ROOT / "scripts" / "verify_q34_q35_independent.py", f6_root / "scripts" / "verify_q34_q35_independent.py")
    shutil.copy2(ROOT / "scripts" / "signallab_py.py", f6_root / "scripts" / "signallab_py.py")
    shutil.copytree(ROOT / "configs", f6_root / "configs")
    for rname in ("010", "011", "012", "013", "014", "015"):
        shutil.copytree(ROOT / "runs" / rname, f6_root / "runs" / rname)
    for rfile in ("run010_gradient_and_tails.json", "run011_gradient_diagnostics.json", "run015_gradient_diagnostics.json", "forgetting_mechanisms_pairs.csv"):
        shutil.copy2(ROOT / "reports" / rfile, f6_root / "reports" / rfile)
    sum_obj = json.loads((ROOT / "reports" / "summary.json").read_text(encoding="utf-8"))
    i5k = sum_obj["forgettingMechanisms"]["checkpoints"].index(5000)
    sum_obj["forgettingMechanisms"]["byArm"]["E"][i5k]["mean"] = 0.912345
    (f6_root / "reports" / "summary.json").write_text(json.dumps(sum_obj, indent=2) + "\n", encoding="utf-8")
    (f6_root / "data" / "experiment_data.js").write_text(f"window.SIGNALLAB_EXPERIMENTS = {json.dumps(sum_obj)};\n", encoding="utf-8")
    rc6, out6, err6 = run_cmd(
        [sys.executable, "-S", str(f6_root / "scripts" / "verify_q34_q35_independent.py")],
        cwd=f6_root,
    )
    results.append({
        "id": "fault_6_tampered_matching_report_and_data_js",
        "caught": rc6 != 0,
        "exitCode": rc6,
        "detail": (err6 or out6).strip().splitlines()[-1] if (err6 or out6).strip() else "",
    })

    return results


def run_cleanroom_recovery(sandbox: Path) -> Dict[str, Any]:
    cr = sandbox / "cleanroom"
    cr.mkdir(parents=True)
    # Copy ONLY public source + configs + raw runs (ZERO reports/, ZERO data/)
    for fname in ("index.html", "experiment.py", "experiment.cjs", "report.py"):
        shutil.copy2(ROOT / fname, cr / fname)
    for dname in ("src", "configs", "scripts"):
        shutil.copytree(ROOT / dname, cr / dname)
    runs_dst = cr / "runs"
    runs_dst.mkdir()
    for rname in ("002", "003", "003b", "004", "005", "005_full", "006", "007", "008", "009", "010", "011", "012", "013", "014", "015", "016", "017", "018"):
        src_r = ROOT / "runs" / rname
        if src_r.exists():
            shutil.copytree(src_r, runs_dst / rname)

    assert not (cr / "reports").exists()
    assert not (cr / "data").exists()

    steps = []
    # Step 1: Rebuild gradient diagnostics (010, 011, 015) from raw runs alone (blank slate!)
    ts = time.perf_counter()
    rc1, o1, e1 = run_cmd([sys.executable, "-S", str(cr / "scripts" / "rebuild_diagnostics.py"), "--skip-b4"], cwd=cr)
    steps.append({"step": "rebuild_diagnostics", "passed": rc1 == 0, "exitCode": rc1, "elapsedSec": round(time.perf_counter() - ts, 2)})
    print(f"  [cleanroom] rebuild_diagnostics rc={rc1} ({steps[-1]['elapsedSec']}s)", flush=True)
    # Step 2: Rebuild Q42 screening selection from raw runs/016
    ts = time.perf_counter()
    rc2a, o2a, e2a = run_cmd([sys.executable, "-S", str(cr / "scripts" / "analyze_q42_screening.py")], cwd=cr)
    steps.append({"step": "analyze_q42_screening", "passed": rc2a == 0, "exitCode": rc2a, "elapsedSec": round(time.perf_counter() - ts, 2)})
    print(f"  [cleanroom] analyze_q42_screening rc={rc2a} ({steps[-1]['elapsedSec']}s)", flush=True)
    # Step 3: Independent Q43 confirmation verifier from raw runs/017 (explicit --write-default for cleanroom blank slate)
    ts = time.perf_counter()
    rc4, o4, e4 = run_cmd([sys.executable, "-S", str(cr / "scripts" / "verify_q43_confirmation_independent.py"), "--write-default"], cwd=cr)
    steps.append({"step": "verify_q43_confirmation_independent", "passed": rc4 == 0, "exitCode": rc4, "elapsedSec": round(time.perf_counter() - ts, 2)})
    print(f"  [cleanroom] verify_q43_confirmation_independent rc={rc4} ({steps[-1]['elapsedSec']}s)", flush=True)
    # Step 4: Run report.py from blank slate
    ts = time.perf_counter()
    rc2, o2, e2 = run_cmd([sys.executable, "-S", str(cr / "report.py"), "--legacy-q43"], cwd=cr)
    steps.append({"step": "report_py", "passed": rc2 == 0, "exitCode": rc2, "elapsedSec": round(time.perf_counter() - ts, 2)})
    print(f"  [cleanroom] report.py rc={rc2} ({steps[-1]['elapsedSec']}s)", flush=True)
    # Step 5: Independent Q34-Q35 verifier
    ts = time.perf_counter()
    rc3, o3, e3 = run_cmd([sys.executable, "-S", str(cr / "scripts" / "verify_q34_q35_independent.py")], cwd=cr)
    steps.append({"step": "verify_q34_q35_independent", "passed": rc3 == 0, "exitCode": rc3, "elapsedSec": round(time.perf_counter() - ts, 2)})
    print(f"  [cleanroom] verify_q34_q35_independent rc={rc3} ({steps[-1]['elapsedSec']}s)", flush=True)

    # Verify cleanroom rebuilt diagnostics match workspace content-for-content (excluding generatedAt timestamps)
    def strip_ts(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: strip_ts(v) for k, v in obj.items() if k not in ("generatedAt", "exportedAt")}
        if isinstance(obj, list):
            return [strip_ts(v) for v in obj]
        return obj

    parity_ok = True
    parity_checks = []
    for rel in (
        "reports/run010_gradient_and_tails.json",
        "reports/run011_gradient_diagnostics.json",
        "reports/run015_gradient_diagnostics.json",
        "reports/q42_screening_selection.json",
        "reports/q43_confirmation_results.json",
    ):
        a = strip_ts(json.loads((ROOT / rel).read_text(encoding="utf-8")))
        b = strip_ts(json.loads((cr / rel).read_text(encoding="utf-8")))
        eq = (a == b)
        if not eq:
            parity_ok = False
        parity_checks.append({"file": rel, "contentExactMatch": eq})

    return {
        "passed": all(s["passed"] for s in steps) and parity_ok,
        "steps": steps,
        "parityChecks": parity_checks,
    }


def main() -> int:
    t0 = time.perf_counter()
    sandbox = ROOT / ".tmp" / f"x4_audit_{uuid.uuid4().hex[:8]}"
    sandbox.mkdir(parents=True, exist_ok=True)
    try:
        t1 = time.perf_counter()
        faults = run_six_fault_injections(sandbox)
        print(f"[X4] Pillar 1 (6 faults) finished in {time.perf_counter()-t1:.1f}s (caught={sum(1 for f in faults if f['caught'])}/{len(faults)})", flush=True)
        t2 = time.perf_counter()
        cleanroom = run_cleanroom_recovery(sandbox)
        print(f"[X4] Pillar 2 (cleanroom) finished in {time.perf_counter()-t2:.1f}s (passed={cleanroom['passed']})", flush=True)
        t3 = time.perf_counter()
        alt_path = verify_alternate_path_runs017()
        print(f"[X4] Pillar 3 (alternate path) finished in {time.perf_counter()-t3:.1f}s (passed={alt_path['passed']})", flush=True)
    finally:
        shutil.rmtree(sandbox, ignore_errors=True)

    all_passed = all(f["caught"] for f in faults) and cleanroom["passed"] and alt_path["passed"]
    report = {
        "schemaVersion": "signallab.x4.adversarial_audit.v1",
        "generatedAt": now_iso(),
        "elapsedSeconds": round(time.perf_counter() - t0, 3),
        "allPassed": all_passed,
        "pillar1_faultInjections": faults,
        "pillar2_cleanRoomRecovery": cleanroom,
        "pillar3_alternateCodePathRuns017": alt_path,
    }
    out_path = ROOT / "reports" / "x4_adversarial_audit.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"=== X4 Adversarial & Clean-Room Audit ({report['elapsedSeconds']:.2f}s) ===")
    for f in faults:
        print(f"  [{'PASS' if f['caught'] else 'FAIL'}] {f['id']} (rc={f['exitCode']})")
    print(f"  [{'PASS' if cleanroom['passed'] else 'FAIL'}] cleanroom_recovery ({sum(1 for s in cleanroom['steps'] if s['passed'])}/{len(cleanroom['steps'])} steps)")
    print(
        f"  [{'PASS' if alt_path['passed'] else 'FAIL'}] alternate_code_path runs/017 "
        f"(pairs={alt_path['allAuditedPairIndices']}, nodes={alt_path['checkedNodes']}, "
        f"maxAnaErr={alt_path['maxAbsAnalyticalErr']:.1e}, rngMismatch={alt_path['rngStateMismatches']})"
    )
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
