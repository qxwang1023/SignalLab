"""
Bit-for-bit Python parity implementation of SignalLab core engine (src/core/*.js).
Used for high-speed offline batch experiments on machines without Node.js, while
remaining 100% compatible with src/core/*.js and signallab.v1 JSON snapshots.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import platform
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

NUM_OBJECTS = 8
ALLOWED_K = (2, 4, 8)
SCHEMA_VERSION = "signallab.v1"
MAX_JSON_BYTES = 2 * 1024 * 1024
LN2 = math.log(2.0)

SUPPORTED_ALGO_VERSIONS = ("py-ref-v1", "py-fast-v2")
DEFAULT_ALGO_VERSION = "py-ref-v1"
SEED_DERIVATION_RULE = "fnv1a-splitmix32-mulberry32-v1"

DEFAULT_CONFIG: Dict[str, Any] = {
    "K": 8,
    "lr": 8.0,
    "batchSize": 25,
    "baselineWindow": 20,
    "entropyStart": 0.15,
    "entropyEnd": 0.0,
    "entropyDecayEpisodes": 8000,
    "marginalEntropyStart": 0.25,
    "marginalEntropyEnd": 0.0,
    "marginalEntropyDecayEpisodes": 8000,
    "noiseP": 0.0,
    "initScale": 0.05,
    "algoVersion": DEFAULT_ALGO_VERSION,
}


def get_kernel_lf_sha256(algo_version: str = DEFAULT_ALGO_VERSION) -> str:
    """Stable LF-normalized hash of the canonical training kernel symbols (invariant to doc/helper additions)."""
    if algo_version not in SUPPORTED_ALGO_VERSIONS:
        raise ValueError(f"Unsupported algoVersion '{algo_version}'")
    kernel_objs = (
        hash_seed,
        derive_seed,
        PRNG,
        softmax_row,
        softmax_matrix,
        linear_anneal,
        compute_baseline,
        compute_batch_gradients_and_sample,
        apply_simultaneous_update,
        train_batch,
    )
    chunks = [algo_version]
    for obj in kernel_objs:
        src = inspect.getsource(obj).replace("\r\n", "\n")
        chunks.append(src)
    return hashlib.sha256("\n---\n".join(chunks).encode("utf-8")).hexdigest()


def get_engine_provenance(algo_version: str = DEFAULT_ALGO_VERSION) -> Dict[str, Any]:
    if algo_version not in SUPPORTED_ALGO_VERSIONS:
        raise ValueError(f"Unsupported algoVersion '{algo_version}'; expected one of {SUPPORTED_ALGO_VERSIONS}")
    core_path = Path(__file__).resolve()
    raw = core_path.read_bytes()
    core_sha = hashlib.sha256(raw).hexdigest()
    core_lf_sha = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
    return {
        "engine": "python",
        "algoVersion": algo_version,
        "coreFile": "scripts/signallab_py.py",
        "coreSha256": core_sha,
        "coreLfSha256": core_lf_sha,
        "coreKernelLfSha256": get_kernel_lf_sha256(algo_version),
        "pythonVersion": platform.python_version(),
        "platform": platform.system(),
        "seedDerivationRule": SEED_DERIVATION_RULE,
    }


def hash_seed(seed: Any) -> int:
    s = str(seed)
    h = 2166136261
    for ch in s:
        h = ((h ^ ord(ch)) * 16777619) & 0xFFFFFFFF
    h = ((h ^ (h >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF
    h = (h ^ (h >> 16)) & 0xFFFFFFFF
    return h


def derive_seed(base_seed: Any, tag: str) -> int:
    return hash_seed(f"{base_seed}::{tag}")


class PRNG:
    """Deterministic Mulberry32 PRNG matching src/core/prng.js bit-for-bit."""

    def __init__(self, seed_or_state: Any, is_raw_state: bool = False):
        self.state = (int(seed_or_state) & 0xFFFFFFFF) if is_raw_state else hash_seed(seed_or_state)

    def next_uint32(self) -> int:
        self.state = (self.state + 0x6D2B79F5) & 0xFFFFFFFF
        t = ((self.state ^ (self.state >> 15)) * (1 | self.state)) & 0xFFFFFFFF
        t2 = ((t ^ (t >> 7)) * (61 | t)) & 0xFFFFFFFF
        t = (((t + t2) & 0xFFFFFFFF) ^ t) & 0xFFFFFFFF
        return (t ^ (t >> 14)) & 0xFFFFFFFF

    def next_float(self) -> float:
        return self.next_uint32() / 4294967296.0

    def next_int(self, n: int) -> int:
        if not isinstance(n, int) or n <= 0:
            raise ValueError(f"next_int requires positive int, got {n}")
        if n == 1:
            return 0
        limit = (4294967296 // n) * n
        while True:
            x = self.next_uint32()
            if x < limit:
                return x % n

    def sample_categorical(self, probs: Sequence[float]) -> int:
        u = self.next_float()
        acc = 0.0
        for i, p in enumerate(probs):
            acc += p
            if u < acc:
                return i
        return len(probs) - 1

    def shuffle(self, arr: Sequence[Any]) -> List[Any]:
        out = list(arr)
        for i in range(len(out) - 1, 0, -1):
            j = self.next_int(i + 1)
            out[i], out[j] = out[j], out[i]
        return out

    def get_state(self) -> int:
        return self.state & 0xFFFFFFFF

    def clone(self) -> "PRNG":
        return PRNG(self.state, is_raw_state=True)


def softmax_row(logits: Sequence[float]) -> List[float]:
    if not logits:
        raise ValueError("softmax_row requires non-empty sequence")
    max_val = -math.inf
    for v in logits:
        if not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError(f"Non-finite logit: {v}")
        if v > max_val:
            max_val = v
    exps = [math.exp(v - max_val) for v in logits]
    s = sum(exps)
    if not math.isfinite(s) or s <= 0.0:
        raise ValueError(f"Invalid softmax sum: {s}")
    return [e / s for e in exps]


def softmax_matrix(mat: Sequence[Sequence[float]]) -> List[List[float]]:
    return [softmax_row(row) for row in mat]


def clone_matrix(mat: Sequence[Sequence[float]]) -> List[List[float]]:
    return [list(row) for row in mat]


def build_noise_matrix(K: int, noise_p: float = 0.0) -> List[List[float]]:
    if not isinstance(K, int) or K < 1:
        raise ValueError(f"Invalid K: {K}")
    if not math.isfinite(noise_p) or noise_p < 0.0 or noise_p > 1.0:
        raise ValueError(f"Invalid noiseP: {noise_p}")
    diag = 1.0 if K == 1 else 1.0 - noise_p
    off = 0.0 if K == 1 else noise_p / (K - 1)
    return [[diag if i == j else off for j in range(K)] for i in range(K)]


def apply_channel_noise(symbol: int, K: int, noise_p: float, rng: PRNG) -> int:
    if noise_p <= 0.0 or K <= 1:
        return symbol
    if rng.next_float() < noise_p:
        offset = 1 + rng.next_int(K - 1)
        return (symbol + offset) % K
    return symbol


def row_entropy_nats(probs: Sequence[float]) -> float:
    h = 0.0
    for p in probs:
        if p > 0.0:
            h -= p * math.log(p)
    return h


def argmax(arr: Sequence[float]) -> int:
    best_idx = 0
    best_val = arr[0]
    for i in range(1, len(arr)):
        if arr[i] > best_val:
            best_val = arr[i]
            best_idx = i
    return best_idx


def compute_analytical_accuracy(S: Sequence[Sequence[float]], R: Sequence[Sequence[float]], noise_p: float = 0.0) -> float:
    K = len(S[0])
    if len(S) != NUM_OBJECTS or len(R) != K or any(len(r) != NUM_OBJECTS for r in R):
        raise ValueError("Invalid S or R dimensions")
    for row in S:
        if abs(sum(row) - 1.0) > 1e-6:
            raise ValueError("S row does not sum to 1")
    for row in R:
        if abs(sum(row) - 1.0) > 1e-6:
            raise ValueError("R row does not sum to 1")
    trace = 0.0
    if noise_p == 0.0:
        for t in range(NUM_OBJECTS):
            st = S[t]
            for m in range(K):
                trace += st[m] * R[m][t]
    else:
        T = build_noise_matrix(K, noise_p)
        for t in range(NUM_OBJECTS):
            st = S[t]
            for m in range(K):
                stm = st[m]
                if stm == 0.0:
                    continue
                tm = T[m]
                for m2 in range(K):
                    trace += stm * tm[m2] * R[m2][t]
    acc = trace / NUM_OBJECTS
    upper = min(K, NUM_OBJECTS) / NUM_OBJECTS
    if not math.isfinite(acc) or acc < -1e-9 or acc > upper + 1e-9:
        raise ValueError(f"Analytical accuracy out of bounds [0, {upper}]: {acc}")
    return max(0.0, min(upper, acc))


def compute_greedy_accuracy(S: Sequence[Sequence[float]], R: Sequence[Sequence[float]], noise_p: float = 0.0) -> float:
    K = len(S[0])
    s_g = []
    for t in range(NUM_OBJECTS):
        row = [0.0] * K
        row[argmax(S[t])] = 1.0
        s_g.append(row)
    r_g = []
    for m in range(K):
        row = [0.0] * NUM_OBJECTS
        row[argmax(R[m])] = 1.0
        r_g.append(row)
    return compute_analytical_accuracy(s_g, r_g, noise_p)


def sample_accuracy(S: Sequence[Sequence[float]], R: Sequence[Sequence[float]], num_episodes: int, eval_rng: PRNG, noise_p: float = 0.0) -> Dict[str, Any]:
    K = len(S[0])
    hits = 0
    for _ in range(num_episodes):
        target = eval_rng.next_int(NUM_OBJECTS)
        sent = eval_rng.sample_categorical(S[target])
        recv = apply_channel_noise(sent, K, noise_p, eval_rng)
        choice = eval_rng.sample_categorical(R[recv])
        if choice == target:
            hits += 1
    rate = hits / num_episodes
    se = math.sqrt(rate * (1.0 - rate) / num_episodes)
    return {"sampledAccuracy": rate, "hits": hits, "total": num_episodes, "standardError": se}


def compute_protocol_diagnostics(S: Sequence[Sequence[float]], R: Sequence[Sequence[float]], noise_p: float = 0.0) -> Dict[str, Any]:
    K = len(S[0])
    acc = compute_analytical_accuracy(S, R, noise_p)
    greedy = compute_greedy_accuracy(S, R, noise_p)
    T = build_noise_matrix(K, noise_p) if noise_p > 0.0 else None

    st_mat = []
    for t in range(NUM_OBJECTS):
        if T is None:
            st_mat.append(list(S[t]))
        else:
            row = [0.0] * K
            for m in range(K):
                for m2 in range(K):
                    row[m2] += S[t][m] * T[m][m2]
            st_mat.append(row)

    symbol_usage = [0.0] * K
    recv_usage = [0.0] * K
    sender_cond_ent = 0.0
    recv_cond_ent = 0.0
    for t in range(NUM_OBJECTS):
        sender_cond_ent += row_entropy_nats(S[t]) / NUM_OBJECTS
        recv_cond_ent += row_entropy_nats(st_mat[t]) / NUM_OBJECTS
        for m in range(K):
            symbol_usage[m] += S[t][m] / NUM_OBJECTS
            recv_usage[m] += st_mat[t][m] / NUM_OBJECTS

    marg_sent = row_entropy_nats(symbol_usage)
    marg_recv = row_entropy_nats(recv_usage)
    mi_bits = max(0.0, (marg_recv - recv_cond_ent) / LN2)

    rec_ent_weighted = sum(recv_usage[m] * row_entropy_nats(R[m]) for m in range(K))
    active_symbols = sum(1 for u in symbol_usage if u > 0.02)
    effective_symbols = math.exp(marg_sent)

    return {
        "K": K,
        "noiseP": noise_p,
        "analyticalAccuracy": acc,
        "greedyAccuracy": greedy,
        "theoreticalUpperBound": min(K, NUM_OBJECTS) / NUM_OBJECTS,
        "chanceBaseline": 1.0 / NUM_OBJECTS,
        "symbolUsage": symbol_usage,
        "activeSymbols": active_symbols,
        "effectiveSymbols": effective_symbols,
        "mutualInfoBits": mi_bits,
        "maxMutualInfoBits": math.log(min(K, NUM_OBJECTS)) / LN2,
        "senderEntropyBits": sender_cond_ent / LN2,
        "receiverEntropyBits": rec_ent_weighted / LN2,
    }


def merge_config(overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cfg = dict(DEFAULT_CONFIG)
    if overrides:
        cfg.update(overrides)
    if cfg["K"] not in ALLOWED_K:
        raise ValueError(f"Invalid K: {cfg['K']}")
    algo = cfg.get("algoVersion", DEFAULT_ALGO_VERSION)
    if algo not in SUPPORTED_ALGO_VERSIONS:
        raise ValueError(f"Unsupported algoVersion: {algo}")
    cfg["algoVersion"] = algo
    return cfg


def linear_anneal(start_val: float, end_val: float, episodes: int, decay_episodes: int) -> float:
    if not start_val and not end_val:
        return 0.0
    if not decay_episodes or decay_episodes <= 0:
        return float(end_val)
    progress = min(1.0, max(0.0, episodes / decay_episodes))
    return start_val + (end_val - start_val) * progress


def compute_baseline(recent: Sequence[float]) -> float:
    if not recent:
        return 1.0 / NUM_OBJECTS
    return sum(recent) / len(recent)


def create_random_matrix(rows: int, cols: int, rng: PRNG, init_scale: float) -> List[List[float]]:
    return [[(rng.next_float() * 2.0 - 1.0) * init_scale for _ in range(cols)] for _ in range(rows)]


def create_pair_state(seed: Any, team_id: str, config_overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cfg = merge_config(config_overrides)
    s_rng = PRNG(derive_seed(seed, f"{team_id}-sender-init"))
    r_rng = PRNG(derive_seed(seed, f"{team_id}-receiver-init"))
    t_rng = PRNG(derive_seed(seed, f"{team_id}-train"))
    K = cfg["K"]
    return {
        "teamId": team_id,
        "seed": seed,
        "K": K,
        "sender": {"role": "sender", "id": f"S_{team_id}", "K": K, "logits": create_random_matrix(NUM_OBJECTS, K, s_rng, cfg["initScale"])},
        "receiver": {"role": "receiver", "id": f"R_{team_id}", "K": K, "logits": create_random_matrix(K, NUM_OBJECTS, r_rng, cfg["initScale"])},
        "trainRng": t_rng,
        "episodes": 0,
        "batches": 0,
        "recentBatchRewards": [],
        "lastBatchMeanReward": 1.0 / NUM_OBJECTS,
    }


def create_readapt_state(
    sender_policy: Dict[str, Any],
    receiver_policy: Dict[str, Any],
    readapt_seed: Any,
    label: str,
    rng_tag: Optional[str] = None,
) -> Dict[str, Any]:
    K = sender_policy["K"]
    tag = rng_tag if rng_tag is not None else f"readapt-{label}"
    return {
        "teamId": label,
        "seed": readapt_seed,
        "K": K,
        "sender": {"role": "sender", "id": sender_policy["id"], "K": K, "logits": clone_matrix(sender_policy["logits"])},
        "receiver": {"role": "receiver", "id": receiver_policy["id"], "K": K, "logits": clone_matrix(receiver_policy["logits"])},
        "trainRng": PRNG(derive_seed(readapt_seed, tag)),
        "episodes": 0,
        "batches": 0,
        "recentBatchRewards": [],
        "lastBatchMeanReward": 1.0 / NUM_OBJECTS,
    }


def compute_batch_gradients_and_sample(
    sender_policy: Dict[str, Any],
    receiver_policy: Dict[str, Any],
    baseline_s: float,
    baseline_r: float,
    rng: PRNG,
    cfg: Dict[str, Any],
    current_episodes: int,
) -> Dict[str, Any]:
    K = sender_policy["K"]
    B = cfg["batchSize"]
    noise_p = cfg["noiseP"]
    S = softmax_matrix(sender_policy["logits"])
    R = softmax_matrix(receiver_policy["logits"])

    gS = [[0.0] * K for _ in range(NUM_OBJECTS)]
    gR = [[0.0] * NUM_OBJECTS for _ in range(K)]

    algo_version = cfg.get("algoVersion", DEFAULT_ALGO_VERSION)
    use_ref_v1 = (algo_version == "py-ref-v1")

    hits = 0
    state = rng.state
    has_noise = noise_p > 0.0 and K > 1
    km1 = K - 1
    km1_limit = (4294967296 // km1) * km1 if km1 > 1 else 4294967296

    for _ in range(B):
        # target = rng.next_int(8)  (8 divides 2^32 evenly, so limit == 2^32, single draw)
        state = (state + 0x6D2B79F5) & 0xFFFFFFFF
        t = ((state ^ (state >> 15)) * (1 | state)) & 0xFFFFFFFF
        t = (((t + (((t ^ (t >> 7)) * (61 | t)) & 0xFFFFFFFF)) & 0xFFFFFFFF) ^ t) & 0xFFFFFFFF
        target = ((t ^ (t >> 14)) & 0xFFFFFFFF) & 7

        # sent = rng.sample_categorical(S[target])
        s_row = S[target]
        state = (state + 0x6D2B79F5) & 0xFFFFFFFF
        t = ((state ^ (state >> 15)) * (1 | state)) & 0xFFFFFFFF
        t = (((t + (((t ^ (t >> 7)) * (61 | t)) & 0xFFFFFFFF)) & 0xFFFFFFFF) ^ t) & 0xFFFFFFFF
        u = ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0
        acc = 0.0
        sent = km1
        for k in range(K):
            acc += s_row[k]
            if u < acc:
                sent = k
                break

        # received = apply_channel_noise(...)
        received = sent
        if has_noise:
            state = (state + 0x6D2B79F5) & 0xFFFFFFFF
            t = ((state ^ (state >> 15)) * (1 | state)) & 0xFFFFFFFF
            t = (((t + (((t ^ (t >> 7)) * (61 | t)) & 0xFFFFFFFF)) & 0xFFFFFFFF) ^ t) & 0xFFFFFFFF
            if ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0 < noise_p:
                if km1 == 1:
                    offset = 1
                else:
                    while True:
                        state = (state + 0x6D2B79F5) & 0xFFFFFFFF
                        t = ((state ^ (state >> 15)) * (1 | state)) & 0xFFFFFFFF
                        t = (((t + (((t ^ (t >> 7)) * (61 | t)) & 0xFFFFFFFF)) & 0xFFFFFFFF) ^ t) & 0xFFFFFFFF
                        x = (t ^ (t >> 14)) & 0xFFFFFFFF
                        if x < km1_limit:
                            offset = 1 + (x % km1)
                            break
                received = (sent + offset) % K

        # choice = rng.sample_categorical(R[received])
        r_row = R[received]
        state = (state + 0x6D2B79F5) & 0xFFFFFFFF
        t = ((state ^ (state >> 15)) * (1 | state)) & 0xFFFFFFFF
        t = (((t + (((t ^ (t >> 7)) * (61 | t)) & 0xFFFFFFFF)) & 0xFFFFFFFF) ^ t) & 0xFFFFFFFF
        u = ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0
        acc = 0.0
        choice = 7
        for c in range(8):
            acc += r_row[c]
            if u < acc:
                choice = c
                break

        if choice == target:
            hits += 1
            adv_s = 1.0 - baseline_s
            adv_r = 1.0 - baseline_r
        else:
            adv_s = -baseline_s
            adv_r = -baseline_r

        gs_row = gS[target]
        gr_row = gR[received]
        if use_ref_v1:
            # Canonical py-ref-v1 arithmetic order (matches versions/001 and runs/004 bit-for-bit)
            for k in range(K):
                gs_row[k] += adv_s * ((1.0 if k == sent else 0.0) - s_row[k])
            for c in range(NUM_OBJECTS):
                gr_row[c] += adv_r * ((1.0 if c == choice else 0.0) - r_row[c])
        else:
            # Legacy py-fast-v2 arithmetic order (matches runs/005_full, 006, 007)
            for k in range(K):
                gs_row[k] -= adv_s * s_row[k]
            gs_row[sent] += adv_s
            for c in range(8):
                gr_row[c] -= adv_r * r_row[c]
            gr_row[choice] += adv_r

    rng.state = state

    inv_b = 1.0 / B
    for t in range(NUM_OBJECTS):
        gs_row = gS[t]
        for k in range(K):
            gs_row[k] *= inv_b
    for m in range(K):
        gr_row = gR[m]
        for c in range(NUM_OBJECTS):
            gr_row[c] *= inv_b

    lambda_h = linear_anneal(cfg["entropyStart"], cfg["entropyEnd"], current_episodes, cfg["entropyDecayEpisodes"])
    if lambda_h > 0.0:
        _log = math.log
        scale_s = lambda_h / NUM_OBJECTS
        for t in range(NUM_OBJECTS):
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
            for c in range(NUM_OBJECTS):
                p = p_row[c]
                if p > 0.0:
                    gr_row[c] += scale_r * (-p * (_log(p) + H))

    lambda_m = linear_anneal(
        cfg["marginalEntropyStart"],
        cfg["marginalEntropyEnd"],
        current_episodes,
        cfg["marginalEntropyDecayEpisodes"],
    )
    if lambda_m > 0.0:
        _log = math.log
        u_marg = [0.0] * K
        if use_ref_v1:
            for t in range(NUM_OBJECTS):
                st_r = S[t]
                for k in range(K):
                    u_marg[k] += st_r[k] / NUM_OBJECTS
            log_u = [_log(uk) if uk > 1e-15 else _log(1e-15) for uk in u_marg]
            scale_m = lambda_m / NUM_OBJECTS
            for t in range(NUM_OBJECTS):
                p_row = S[t]
                exp_log_u = sum(p_row[k] * log_u[k] for k in range(K))
                gs_row = gS[t]
                for k in range(K):
                    gs_row[k] += scale_m * (-p_row[k] * (log_u[k] - exp_log_u))
        else:
            for t in range(NUM_OBJECTS):
                st_r = S[t]
                for k in range(K):
                    u_marg[k] += st_r[k] * 0.125
            log_u = [_log(uk) if uk > 1e-15 else _log(1e-15) for uk in u_marg]
            scale_m = lambda_m / NUM_OBJECTS
            for t in range(NUM_OBJECTS):
                p_row = S[t]
                exp_log_u = 0.0
                for k in range(K):
                    exp_log_u += p_row[k] * log_u[k]
                gs_row = gS[t]
                for k in range(K):
                    gs_row[k] += scale_m * (-p_row[k] * (log_u[k] - exp_log_u))

    return {"gS": gS, "gR": gR, "hits": hits, "batchMeanReward": hits / B}


def apply_simultaneous_update(sender_policy: Dict[str, Any], receiver_policy: Dict[str, Any], gS: List[List[float]], gR: List[List[float]], lr: float) -> None:
    K = sender_policy["K"]
    s_log = sender_policy["logits"]
    r_log = receiver_policy["logits"]
    for t in range(NUM_OBJECTS):
        for k in range(K):
            s_log[t][k] += lr * gS[t][k]
    for m in range(K):
        for c in range(NUM_OBJECTS):
            r_log[m][c] += lr * gR[m][c]


def train_batch(pair_state: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, Any]:
    baseline = compute_baseline(pair_state["recentBatchRewards"])
    res = compute_batch_gradients_and_sample(
        pair_state["sender"],
        pair_state["receiver"],
        baseline,
        baseline,
        pair_state["trainRng"],
        cfg,
        pair_state["episodes"],
    )
    apply_simultaneous_update(pair_state["sender"], pair_state["receiver"], res["gS"], res["gR"], cfg["lr"])
    pair_state["episodes"] += cfg["batchSize"]
    pair_state["batches"] += 1
    pair_state["lastBatchMeanReward"] = res["batchMeanReward"]
    rec = list(pair_state["recentBatchRewards"])
    rec.append(res["batchMeanReward"])
    if len(rec) > cfg["baselineWindow"]:
        rec = rec[-cfg["baselineWindow"]:]
    pair_state["recentBatchRewards"] = rec
    return res


def matrix_l2_norm(mat_a: Sequence[Sequence[float]], mat_b: Optional[Sequence[Sequence[float]]] = None) -> float:
    total = 0.0
    for row in mat_a:
        for v in row:
            total += v * v
    if mat_b is not None:
        for row in mat_b:
            for v in row:
                total += v * v
    return math.sqrt(total)


def policy_fingerprint(sender_policy: Dict[str, Any], receiver_policy: Dict[str, Any]) -> str:
    payload = {
        "K": sender_policy["K"],
        "sender": sender_policy["logits"],
        "receiver": receiver_policy["logits"],
    }
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("utf-8")).hexdigest()


def compute_policy_entropy_stats(S: Sequence[Sequence[float]], R: Sequence[Sequence[float]]) -> Dict[str, float]:
    K = len(S[0])
    s_ent = sum(row_entropy_nats(S[t]) for t in range(NUM_OBJECTS)) / NUM_OBJECTS
    r_ent = sum(row_entropy_nats(R[m]) for m in range(K)) / K
    usage = [sum(S[t][m] for t in range(NUM_OBJECTS)) / NUM_OBJECTS for m in range(K)]
    r_ent_weighted = sum(usage[m] * row_entropy_nats(R[m]) for m in range(K))
    return {
        "senderEntropyNats": s_ent,
        "receiverEntropyNats": r_ent,
        "weightedReceiverEntropyNats": r_ent_weighted,
    }


def compute_batch_gradients_instrumented(
    sender_policy: Dict[str, Any],
    receiver_policy: Dict[str, Any],
    baseline_s: float,
    baseline_r: float,
    rng: PRNG,
    cfg: Dict[str, Any],
    current_episodes: int,
) -> Dict[str, Any]:
    """
    Bit-for-bit identical arithmetic order to compute_batch_gradients_and_sample(),
    additionally recording exact L2 norms of:
      - rewardGradNorm: pure REINFORCE reward gradient before entropy regularization
      - entropyGradNorm: combined conditional + marginal entropy regularization gradient
      - totalGradNorm: total gradient applied by the optimizer (before multiplying by lr)
    """
    K = sender_policy["K"]
    B = cfg["batchSize"]
    noise_p = cfg["noiseP"]
    S = softmax_matrix(sender_policy["logits"])
    R = softmax_matrix(receiver_policy["logits"])

    gS = [[0.0] * K for _ in range(NUM_OBJECTS)]
    gR = [[0.0] * NUM_OBJECTS for _ in range(K)]
    entS = [[0.0] * K for _ in range(NUM_OBJECTS)]
    entR = [[0.0] * NUM_OBJECTS for _ in range(K)]

    algo_version = cfg.get("algoVersion", DEFAULT_ALGO_VERSION)
    use_ref_v1 = (algo_version == "py-ref-v1")

    hits = 0
    state = rng.state
    has_noise = noise_p > 0.0 and K > 1
    km1 = K - 1
    km1_limit = (4294967296 // km1) * km1 if km1 > 1 else 4294967296

    for _ in range(B):
        state = (state + 0x6D2B79F5) & 0xFFFFFFFF
        t = ((state ^ (state >> 15)) * (1 | state)) & 0xFFFFFFFF
        t = (((t + (((t ^ (t >> 7)) * (61 | t)) & 0xFFFFFFFF)) & 0xFFFFFFFF) ^ t) & 0xFFFFFFFF
        target = ((t ^ (t >> 14)) & 0xFFFFFFFF) & 7

        s_row = S[target]
        state = (state + 0x6D2B79F5) & 0xFFFFFFFF
        t = ((state ^ (state >> 15)) * (1 | state)) & 0xFFFFFFFF
        t = (((t + (((t ^ (t >> 7)) * (61 | t)) & 0xFFFFFFFF)) & 0xFFFFFFFF) ^ t) & 0xFFFFFFFF
        u = ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0
        acc = 0.0
        sent = km1
        for k in range(K):
            acc += s_row[k]
            if u < acc:
                sent = k
                break

        received = sent
        if has_noise:
            state = (state + 0x6D2B79F5) & 0xFFFFFFFF
            t = ((state ^ (state >> 15)) * (1 | state)) & 0xFFFFFFFF
            t = (((t + (((t ^ (t >> 7)) * (61 | t)) & 0xFFFFFFFF)) & 0xFFFFFFFF) ^ t) & 0xFFFFFFFF
            if ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0 < noise_p:
                if km1 == 1:
                    offset = 1
                else:
                    while True:
                        state = (state + 0x6D2B79F5) & 0xFFFFFFFF
                        t = ((state ^ (state >> 15)) * (1 | state)) & 0xFFFFFFFF
                        t = (((t + (((t ^ (t >> 7)) * (61 | t)) & 0xFFFFFFFF)) & 0xFFFFFFFF) ^ t) & 0xFFFFFFFF
                        x = (t ^ (t >> 14)) & 0xFFFFFFFF
                        if x < km1_limit:
                            offset = 1 + (x % km1)
                            break
                received = (sent + offset) % K

        r_row = R[received]
        state = (state + 0x6D2B79F5) & 0xFFFFFFFF
        t = ((state ^ (state >> 15)) * (1 | state)) & 0xFFFFFFFF
        t = (((t + (((t ^ (t >> 7)) * (61 | t)) & 0xFFFFFFFF)) & 0xFFFFFFFF) ^ t) & 0xFFFFFFFF
        u = ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0
        acc = 0.0
        choice = 7
        for c in range(8):
            acc += r_row[c]
            if u < acc:
                choice = c
                break

        if choice == target:
            hits += 1
            adv_s = 1.0 - baseline_s
            adv_r = 1.0 - baseline_r
        else:
            adv_s = -baseline_s
            adv_r = -baseline_r

        gs_row = gS[target]
        gr_row = gR[received]
        if use_ref_v1:
            for k in range(K):
                gs_row[k] += adv_s * ((1.0 if k == sent else 0.0) - s_row[k])
            for c in range(NUM_OBJECTS):
                gr_row[c] += adv_r * ((1.0 if c == choice else 0.0) - r_row[c])
        else:
            for k in range(K):
                gs_row[k] -= adv_s * s_row[k]
            gs_row[sent] += adv_s
            for c in range(8):
                gr_row[c] -= adv_r * r_row[c]
            gr_row[choice] += adv_r

    rng.state = state

    inv_b = 1.0 / B
    for t in range(NUM_OBJECTS):
        gs_row = gS[t]
        for k in range(K):
            gs_row[k] *= inv_b
    for m in range(K):
        gr_row = gR[m]
        for c in range(NUM_OBJECTS):
            gr_row[c] *= inv_b

    # Measure pure REINFORCE reward gradient L2 norm BEFORE adding entropy terms
    reward_grad_norm = matrix_l2_norm(gS, gR)

    lambda_h = linear_anneal(cfg["entropyStart"], cfg["entropyEnd"], current_episodes, cfg["entropyDecayEpisodes"])
    if lambda_h > 0.0:
        _log = math.log
        scale_s = lambda_h / NUM_OBJECTS
        for t in range(NUM_OBJECTS):
            p_row = S[t]
            H = 0.0
            for p in p_row:
                if p > 0.0:
                    H -= p * _log(p)
            gs_row = gS[t]
            es_row = entS[t]
            for k in range(K):
                p = p_row[k]
                if p > 0.0:
                    term = scale_s * (-p * (_log(p) + H))
                    gs_row[k] += term
                    es_row[k] += term
        scale_r = lambda_h / K
        for m in range(K):
            p_row = R[m]
            H = 0.0
            for p in p_row:
                if p > 0.0:
                    H -= p * _log(p)
            gr_row = gR[m]
            er_row = entR[m]
            for c in range(NUM_OBJECTS):
                p = p_row[c]
                if p > 0.0:
                    term = scale_r * (-p * (_log(p) + H))
                    gr_row[c] += term
                    er_row[c] += term

    lambda_m = linear_anneal(
        cfg["marginalEntropyStart"],
        cfg["marginalEntropyEnd"],
        current_episodes,
        cfg["marginalEntropyDecayEpisodes"],
    )
    if lambda_m > 0.0:
        _log = math.log
        u_marg = [0.0] * K
        if use_ref_v1:
            for t in range(NUM_OBJECTS):
                st_r = S[t]
                for k in range(K):
                    u_marg[k] += st_r[k] / NUM_OBJECTS
            log_u = [_log(uk) if uk > 1e-15 else _log(1e-15) for uk in u_marg]
            scale_m = lambda_m / NUM_OBJECTS
            for t in range(NUM_OBJECTS):
                p_row = S[t]
                exp_log_u = sum(p_row[k] * log_u[k] for k in range(K))
                gs_row = gS[t]
                es_row = entS[t]
                for k in range(K):
                    term = scale_m * (-p_row[k] * (log_u[k] - exp_log_u))
                    gs_row[k] += term
                    es_row[k] += term
        else:
            for t in range(NUM_OBJECTS):
                st_r = S[t]
                for k in range(K):
                    u_marg[k] += st_r[k] * 0.125
            log_u = [_log(uk) if uk > 1e-15 else _log(1e-15) for uk in u_marg]
            scale_m = lambda_m / NUM_OBJECTS
            for t in range(NUM_OBJECTS):
                p_row = S[t]
                exp_log_u = 0.0
                for k in range(K):
                    exp_log_u += p_row[k] * log_u[k]
                gs_row = gS[t]
                es_row = entS[t]
                for k in range(K):
                    term = scale_m * (-p_row[k] * (log_u[k] - exp_log_u))
                    gs_row[k] += term
                    es_row[k] += term

    entropy_grad_norm = matrix_l2_norm(entS, entR)
    total_grad_norm = matrix_l2_norm(gS, gR)
    return {
        "gS": gS,
        "gR": gR,
        "hits": hits,
        "batchMeanReward": hits / B,
        "rewardGradNorm": reward_grad_norm,
        "entropyGradNorm": entropy_grad_norm,
        "totalGradNorm": total_grad_norm,
    }


def train_batch_instrumented(
    pair_state: Dict[str, Any],
    cfg: Dict[str, Any],
    decay_factor: float = 1.0,
    decay_until: int = 0,
) -> Dict[str, Any]:
    decay_sq = 0.0
    if decay_factor < 1.0 and pair_state["episodes"] < decay_until:
        for row in pair_state["sender"]["logits"]:
            for j in range(len(row)):
                old = row[j]
                new = old * decay_factor
                row[j] = new
                d = new - old
                decay_sq += d * d
        for row in pair_state["receiver"]["logits"]:
            for j in range(len(row)):
                old = row[j]
                new = old * decay_factor
                row[j] = new
                d = new - old
                decay_sq += d * d
    decay_delta_norm = math.sqrt(decay_sq)

    baseline = compute_baseline(pair_state["recentBatchRewards"])
    res = compute_batch_gradients_instrumented(
        pair_state["sender"],
        pair_state["receiver"],
        baseline,
        baseline,
        pair_state["trainRng"],
        cfg,
        pair_state["episodes"],
    )
    apply_simultaneous_update(pair_state["sender"], pair_state["receiver"], res["gS"], res["gR"], cfg["lr"])
    pair_state["episodes"] += cfg["batchSize"]
    pair_state["batches"] += 1
    pair_state["lastBatchMeanReward"] = res["batchMeanReward"]
    rec = list(pair_state["recentBatchRewards"])
    rec.append(res["batchMeanReward"])
    if len(rec) > cfg["baselineWindow"]:
        rec = rec[-cfg["baselineWindow"]:]
    pair_state["recentBatchRewards"] = rec
    res["decayDeltaNorm"] = decay_delta_norm
    res["policyStepNorm"] = cfg["lr"] * res["totalGradNorm"]
    return res


def single_policy_fingerprint(policy: Dict[str, Any]) -> str:
    payload = {"role": policy["role"], "K": policy["K"], "logits": policy["logits"]}
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("utf-8")).hexdigest()


def train_batch_selective_instrumented(
    pair_state: Dict[str, Any],
    cfg: Dict[str, Any],
    *,
    decay_factor: float = 1.0,
    decay_until: int = 0,
    update_sender: bool = True,
    update_receiver: bool = True,
) -> Dict[str, Any]:
    """
    Versioned selective-update batch step (v0.6.0-q42) for bilateral or one-side learning arms.
    Consumes the EXACT same trainRng stream as train_batch_instrumented; when update_sender=False
    or update_receiver=False, the frozen partner's logits are NEVER modified (0.0 bit-exact drift).
    """
    decay_sq = 0.0
    if decay_factor < 1.0 and pair_state["episodes"] < decay_until:
        mats = []
        if update_sender:
            mats.append(pair_state["sender"]["logits"])
        if update_receiver:
            mats.append(pair_state["receiver"]["logits"])
        for mat in mats:
            for row in mat:
                for j in range(len(row)):
                    old = row[j]
                    new = old * decay_factor
                    row[j] = new
                    d = new - old
                    decay_sq += d * d
    decay_delta_norm = math.sqrt(decay_sq)

    baseline = compute_baseline(pair_state["recentBatchRewards"])
    res = compute_batch_gradients_instrumented(
        pair_state["sender"],
        pair_state["receiver"],
        baseline,
        baseline,
        pair_state["trainRng"],
        cfg,
        pair_state["episodes"],
    )
    lr = cfg["lr"]
    K = pair_state["sender"]["K"]
    s_params_updated = 0
    r_params_updated = 0
    if update_sender:
        s_log = pair_state["sender"]["logits"]
        gS = res["gS"]
        for t in range(NUM_OBJECTS):
            for k in range(K):
                s_log[t][k] += lr * gS[t][k]
        s_params_updated = NUM_OBJECTS * K
    if update_receiver:
        r_log = pair_state["receiver"]["logits"]
        gR = res["gR"]
        for m in range(K):
            for c in range(NUM_OBJECTS):
                r_log[m][c] += lr * gR[m][c]
        r_params_updated = K * NUM_OBJECTS

    pair_state["episodes"] += cfg["batchSize"]
    pair_state["batches"] += 1
    pair_state["lastBatchMeanReward"] = res["batchMeanReward"]
    rec = list(pair_state["recentBatchRewards"])
    rec.append(res["batchMeanReward"])
    if len(rec) > cfg["baselineWindow"]:
        rec = rec[-cfg["baselineWindow"]:]
    pair_state["recentBatchRewards"] = rec
    res["decayDeltaNorm"] = decay_delta_norm
    res["policyStepNorm"] = lr * res["totalGradNorm"]
    res["senderParamsUpdated"] = s_params_updated
    res["receiverParamsUpdated"] = r_params_updated
    return res


def train_pair_to_episodes(
    pair_state: Dict[str, Any],
    target_episodes: int,
    cfg: Dict[str, Any],
    checkpoint_episodes: Optional[Sequence[int]] = None,
    keep_logits: bool = False,
) -> List[Dict[str, Any]]:
    targets = sorted(checkpoint_episodes) if checkpoint_episodes else []
    recorded: List[Dict[str, Any]] = []
    next_idx = 0

    def maybe_record() -> None:
        nonlocal next_idx
        while next_idx < len(targets) and pair_state["episodes"] >= targets[next_idx]:
            S = softmax_matrix(pair_state["sender"]["logits"])
            R = softmax_matrix(pair_state["receiver"]["logits"])
            diag = compute_protocol_diagnostics(S, R, cfg["noiseP"])
            item = {
                "targetEpisode": targets[next_idx],
                "episodes": pair_state["episodes"],
                "analyticalAccuracy": diag["analyticalAccuracy"],
                "greedyAccuracy": diag["greedyAccuracy"],
                "activeSymbols": diag["activeSymbols"],
                "effectiveSymbols": diag["effectiveSymbols"],
                "mutualInfoBits": diag["mutualInfoBits"],
                "symbolUsage": diag["symbolUsage"],
            }
            if keep_logits:
                item["senderLogits"] = clone_matrix(pair_state["sender"]["logits"])
                item["receiverLogits"] = clone_matrix(pair_state["receiver"]["logits"])
            recorded.append(item)
            next_idx += 1

    maybe_record()
    while pair_state["episodes"] < target_episodes:
        train_batch(pair_state, cfg)
        maybe_record()
    return recorded


def compute_cross_team_matrix(team_a: Dict[str, Any], team_b: Dict[str, Any], noise_p: float = 0.0) -> Dict[str, Any]:
    SA = softmax_matrix(team_a["sender"]["logits"])
    RA = softmax_matrix(team_a["receiver"]["logits"])
    SB = softmax_matrix(team_b["sender"]["logits"])
    RB = softmax_matrix(team_b["receiver"]["logits"])

    aa = compute_analytical_accuracy(SA, RA, noise_p)
    bb = compute_analytical_accuracy(SB, RB, noise_p)
    ab = compute_analytical_accuracy(SA, RB, noise_p)
    ba = compute_analytical_accuracy(SB, RA, noise_p)

    aa_g = compute_greedy_accuracy(SA, RA, noise_p)
    bb_g = compute_greedy_accuracy(SB, RB, noise_p)
    ab_g = compute_greedy_accuracy(SA, RB, noise_p)
    ba_g = compute_greedy_accuracy(SB, RA, noise_p)

    own = (aa + bb) / 2.0
    cross = (ab + ba) / 2.0
    return {
        "AA": aa,
        "BB": bb,
        "AB": ab,
        "BA": ba,
        "greedy": {"AA": aa_g, "BB": bb_g, "AB": ab_g, "BA": ba_g},
        "ownMean": own,
        "crossMean": cross,
        "swapDrop": own - cross,
    }


def find_most_interesting_mistranslation(team_a: Dict[str, Any], team_b: Dict[str, Any]) -> Dict[str, Any]:
    SA = softmax_matrix(team_a["sender"]["logits"])
    RA = softmax_matrix(team_a["receiver"]["logits"])
    SB = softmax_matrix(team_b["sender"]["logits"])
    RB = softmax_matrix(team_b["receiver"]["logits"])
    K = len(SA[0])
    best = None
    for pair, s_team, r_team, S, R_own, R_other, S_other in [
        ("AB", "A", "B", SA, RA, RB, SB),
        ("BA", "B", "A", SB, RB, RA, SA),
    ]:
        for t in range(NUM_OBJECTS):
            for m in range(K):
                p_send = S[t][m]
                p_own = R_own[m][t]
                for c in range(NUM_OBJECTS):
                    if c == t:
                        continue
                    p_wrong = R_other[m][c]
                    score = p_send * p_own * p_wrong
                    if best is None or score > best["score"]:
                        best = {
                            "pair": pair,
                            "senderTeam": s_team,
                            "receiverTeam": r_team,
                            "targetClass": t,
                            "symbolId": m,
                            "wrongChoiceClass": c,
                            "senderProb": p_send,
                            "ownReceiverCorrectProb": p_own,
                            "otherReceiverWrongProb": p_wrong,
                            "otherReceiverTrueTargetProb": R_other[m][t],
                            "otherSenderProbForWrongClass": S_other[c][m],
                            "score": score,
                        }
    return best


def build_bipartite_plan(N: int = 3, degree: int = 2) -> Dict[str, Any]:
    if N < 3 or degree < 2 or degree >= N:
        raise ValueError(f"Require N>=3 and 2<=degree<N, got N={N}, degree={degree}")
    train_edges = []
    held_out = []
    for i in range(N):
        for k in range(N):
            j = (i + k) % N
            if k < degree:
                train_edges.append((i, j))
            else:
                held_out.append((i, j))
    return {"N": N, "degree": degree, "trainEdges": train_edges, "heldOutEdges": held_out}


def create_population(seed: Any, pop_id: str, mode: str, N: int = 3, degree: int = 2, cfg_overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cfg = merge_config(cfg_overrides)
    if mode == "rotating":
        plan = build_bipartite_plan(N, degree)
    else:
        plan = {
            "N": N,
            "degree": 1,
            "trainEdges": [(i, i) for i in range(N)],
            "heldOutEdges": [(i, j) for i in range(N) for j in range(N) if i != j],
        }
    K = cfg["K"]
    senders = []
    receivers = []
    for i in range(N):
        s_rng = PRNG(derive_seed(seed, f"{pop_id}-S{i}-init"))
        r_rng = PRNG(derive_seed(seed, f"{pop_id}-R{i}-init"))
        senders.append({"role": "sender", "id": f"{pop_id}_S{i}", "K": K, "logits": create_random_matrix(NUM_OBJECTS, K, s_rng, cfg["initScale"])})
        receivers.append({"role": "receiver", "id": f"{pop_id}_R{i}", "K": K, "logits": create_random_matrix(K, NUM_OBJECTS, r_rng, cfg["initScale"])})
    return {
        "popId": pop_id,
        "mode": mode,
        "seed": seed,
        "K": K,
        "N": N,
        "degree": plan["degree"],
        "trainEdges": plan["trainEdges"],
        "heldOutEdges": plan["heldOutEdges"],
        "senders": senders,
        "receivers": receivers,
        "senderBaselines": [[] for _ in range(N)],
        "receiverBaselines": [[] for _ in range(N)],
        "senderEpisodes": [0] * N,
        "receiverEpisodes": [0] * N,
        "pairEpisodes": [[0] * N for _ in range(N)],
        "scheduleRng": PRNG(derive_seed(seed, f"{pop_id}-schedule")),
        "trainRng": PRNG(derive_seed(seed, f"{pop_id}-train")),
        "roundsCompleted": 0,
    }


def verify_population_invariants(pop: Dict[str, Any]) -> None:
    expected = pop["senderEpisodes"][0]
    for i in range(pop["N"]):
        if pop["senderEpisodes"][i] != expected or pop["receiverEpisodes"][i] != expected:
            raise AssertionError("Unequal agent episode counts")
    for s_idx, r_idx in pop["heldOutEdges"]:
        if pop["pairEpisodes"][s_idx][r_idx] != 0:
            raise AssertionError(f"Held-out pair ({s_idx},{r_idx}) leaked into training")


def train_population_to_episodes_per_agent(pop: Dict[str, Any], target_ep: int, cfg: Dict[str, Any]) -> int:
    step = pop["degree"] * cfg["batchSize"]
    if target_ep % step != 0:
        raise ValueError(f"target_ep {target_ep} not divisible by degree*batchSize {step}")
    while pop["senderEpisodes"][0] < target_ep:
        order = pop["scheduleRng"].shuffle(pop["trainEdges"])
        for s_idx, r_idx in order:
            sender = pop["senders"][s_idx]
            receiver = pop["receivers"][r_idx]
            b_s = compute_baseline(pop["senderBaselines"][s_idx])
            b_r = compute_baseline(pop["receiverBaselines"][r_idx])
            agent_ep = pop["senderEpisodes"][s_idx]
            res = compute_batch_gradients_and_sample(sender, receiver, b_s, b_r, pop["trainRng"], cfg, agent_ep)
            apply_simultaneous_update(sender, receiver, res["gS"], res["gR"], cfg["lr"])
            pop["senderEpisodes"][s_idx] += cfg["batchSize"]
            pop["receiverEpisodes"][r_idx] += cfg["batchSize"]
            pop["pairEpisodes"][s_idx][r_idx] += cfg["batchSize"]
            pop["senderBaselines"][s_idx] = (pop["senderBaselines"][s_idx] + [res["batchMeanReward"]])[-cfg["baselineWindow"]:]
            pop["receiverBaselines"][r_idx] = (pop["receiverBaselines"][r_idx] + [res["batchMeanReward"]])[-cfg["baselineWindow"]:]
        pop["roundsCompleted"] += 1
        verify_population_invariants(pop)
    return pop["senderEpisodes"][0]


def evaluate_population_group(pop1: Dict[str, Any], pop2: Dict[str, Any], noise_p: float = 0.0) -> Dict[str, Any]:
    def eval_edges(pop: Dict[str, Any], edges: Sequence[Tuple[int, int]]) -> Tuple[float, float]:
        s_a = 0.0
        s_g = 0.0
        for s_idx, r_idx in edges:
            S = softmax_matrix(pop["senders"][s_idx]["logits"])
            R = softmax_matrix(pop["receivers"][r_idx]["logits"])
            s_a += compute_analytical_accuracy(S, R, noise_p)
            s_g += compute_greedy_accuracy(S, R, noise_p)
        return s_a / len(edges), s_g / len(edges)

    s1_a, s1_g = eval_edges(pop1, pop1["trainEdges"])
    s2_a, s2_g = eval_edges(pop2, pop2["trainEdges"])
    h1_a, h1_g = eval_edges(pop1, pop1["heldOutEdges"])
    h2_a, h2_g = eval_edges(pop2, pop2["heldOutEdges"])

    cross_a = 0.0
    cross_g = 0.0
    cross_n = 0
    for i in range(pop1["N"]):
        S1 = softmax_matrix(pop1["senders"][i]["logits"])
        S2 = softmax_matrix(pop2["senders"][i]["logits"])
        for j in range(pop2["N"]):
            R2 = softmax_matrix(pop2["receivers"][j]["logits"])
            R1 = softmax_matrix(pop1["receivers"][j]["logits"])
            cross_a += compute_analytical_accuracy(S1, R2, noise_p) + compute_analytical_accuracy(S2, R1, noise_p)
            cross_g += compute_greedy_accuracy(S1, R2, noise_p) + compute_greedy_accuracy(S2, R1, noise_p)
            cross_n += 2

    seen_a = (s1_a + s2_a) / 2.0
    held_a = (h1_a + h2_a) / 2.0
    cross_mean = cross_a / cross_n
    return {
        "mode": pop1["mode"],
        "N": pop1["N"],
        "degree": pop1["degree"],
        "episodesPerAgent": pop1["senderEpisodes"][0],
        "seenWithin": seen_a,
        "heldOutWithin": held_a,
        "crossPopulation": cross_mean,
        "greedy": {
            "seenWithin": (s1_g + s2_g) / 2.0,
            "heldOutWithin": (h1_g + h2_g) / 2.0,
            "crossPopulation": cross_g / cross_n,
        },
        "withinGeneralizationGap": seen_a - held_a,
        "heldOutOverCrossGain": held_a - cross_mean,
    }


def serialize_pair_state(pair_state: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "teamId": pair_state["teamId"],
        "seed": pair_state["seed"],
        "K": pair_state["K"],
        "senderLogits": clone_matrix(pair_state["sender"]["logits"]),
        "receiverLogits": clone_matrix(pair_state["receiver"]["logits"]),
        "trainRngState": pair_state["trainRng"].get_state(),
        "episodes": pair_state["episodes"],
        "batches": pair_state["batches"],
        "recentBatchRewards": list(pair_state["recentBatchRewards"]),
        "lastBatchMeanReward": pair_state["lastBatchMeanReward"],
    }


def export_experiment_payload(
    seed_a: Any,
    seed_b: Any,
    cfg: Dict[str, Any],
    team_a: Dict[str, Any],
    team_b: Dict[str, Any],
    checkpoints: List[Dict[str, Any]],
    active_pairing: str = "AA",
    meta: Optional[Dict[str, Any]] = None,
    exported_at: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        "schemaVersion": SCHEMA_VERSION,
        "exportedAt": exported_at or "2026-12-22T00:00:00Z",
        "meta": meta or {},
        "seedA": seed_a,
        "seedB": seed_b,
        "config": merge_config(cfg),
        "activePairing": active_pairing,
        "teamA": serialize_pair_state(team_a),
        "teamB": serialize_pair_state(team_b),
        "checkpoints": checkpoints,
    }
