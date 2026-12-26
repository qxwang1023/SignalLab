"""Local interventions for a single switch. No original partner is an input.

The two agents share the episode schedule. Each post-update operation sees
one policy plus any disclosed local memory. Metrics and held-out partners
are accessible only to the observer after the run.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import signallab_py as slp


@dataclass(frozen=True)
class Method:
    lr: float = 10.0
    unilateral: bool = False
    # Each radius is either a public constant or "self" for a local scalar.
    radiusS: float | str = "self"
    radiusR: float | str = "self"
    until: int = 1000
    equalize: bool = False
    balance: float = 0.0
    balanceUntil: int = 0
    floor: float = 0.0
    strength: float = 0.0
    guardUntil: int = 0
    earlyLR: float = 0.0
    earlyUntil: int = 0

    def __post_init__(self):
        if not (0 < self.lr <= 20 and 0 <= self.balance <= 1 and
                0 <= self.floor <= 1 and 0 <= self.strength <= 5 and 0 <= self.earlyLR <= 20):
            raise ValueError("Invalid method range")
        for t in (self.until, self.balanceUntil, self.guardUntil, self.earlyUntil):
            if type(t) is not int or t < 0 or t % 25:
                raise ValueError("Invalid method clock")
        for target in (self.radiusS, self.radiusR):
            if target != "self" and (not self.until or not 0 < target <= 30):
                raise ValueError("Invalid radius")
        if self.unilateral and any((self.until, self.equalize, self.balance, self.strength)):
            raise ValueError("The unilateral control has a frozen receiver")

    def storage(self, role: str, k: int) -> dict:
        radius = self.radiusS if role == "sender" else self.radiusR
        scalars = int(radius == "self" and self.until > 0)
        rows, choices = (8, k) if role == "sender" else (k, 8)
        indices = rows if self.floor and self.strength and self.guardUntil else 0
        return {"float64": scalars, "indices": indices, "bitsIfPacked": 64 * scalars +
                indices * (choices - 1).bit_length()}


CONTROLS = {
    "UL8": Method(lr=8.0, unilateral=True, until=0),
    "UL10": Method(unilateral=True, until=0),
    "P8": Method(lr=8.0, until=0),
    "P10": Method(until=0),
    "N8": Method(lr=8.0),
    "N10": Method(),
}


def norm(rows: list) -> float:
    value = 0.0
    for row in rows:
        avg = sum(row) / len(row)
        for v in row:
            value += (v - avg) * (v - avg)
    return math.sqrt(value)


def set_norm(rows: list, target: float) -> None:
    magnitude = norm(rows)
    if magnitude <= 1e-12:
        return
    scale = target / magnitude
    for row in rows:
        avg = sum(row) / len(row)
        row[:] = [(v - avg) * scale for v in row]


def balance_columns(rows: list, weight: float) -> None:
    """One damped column normalization in log space. Rows use softmax."""
    probs = slp.softmax_matrix(rows)
    ideal = len(rows) / len(rows[0])
    adjustment = [weight * math.log(max(1e-300, sum(col)) / ideal) for col in zip(*probs)]
    for row in rows:
        row[:] = [v - correction for v, correction in zip(row, adjustment)]


@dataclass(frozen=True)
class Memory:
    radius: Optional[float]
    favorites: tuple[int, ...]


def initialize(policy: dict, method: Method) -> Memory:
    rows = policy["logits"]
    sender = policy["role"] == "sender"
    if method.unilateral and not sender:
        return Memory(None, ())
    scale = 0.96**80 if method.unilateral else 0.5
    for row in rows:
        if method.equalize:
            favorite = slp.argmax(row)
            row[:] = [float(i == favorite) for i in range(len(row))]
        else:
            row[:] = [v * scale for v in row]
    target = method.radiusS if sender else method.radiusR
    if target != "self":
        set_norm(rows, target)
    favorites = ()
    if method.strength and method.floor and method.guardUntil:
        favorites = tuple(slp.argmax(row) for row in rows)
    return Memory(norm(rows) if target == "self" and method.until else None, favorites)


def after_update(policy: dict, method: Method, memory: Memory, episode: int) -> None:
    rows = policy["logits"]
    if memory.favorites and episode <= method.guardUntil:
        probs = slp.softmax_matrix(rows)
        retained = sum(p[j] for p, j in zip(probs, memory.favorites)) / len(rows)
        if retained < method.floor:
            step = method.strength * (method.floor - retained)
            for row, p, favorite in zip(rows, probs, memory.favorites):
                row[:] = [v + step * ((j == favorite) - p[j]) for j, v in enumerate(row)]
    if method.balance and episode <= method.balanceUntil:
        balance_columns(rows, method.balance)
    if episode <= method.until:
        target = method.radiusS if policy["role"] == "sender" else method.radiusR
        set_norm(rows, memory.radius if target == "self" else target)


def adapt(sender: dict, receiver: dict, seed: int, tag: str, config: dict,
          method: Method, checkpoints: list, observe) -> dict:
    """Clone the incoming policies and consume exactly the specified training stream."""
    state = slp.create_readapt_state(sender, receiver, seed, tag, rng_tag=tag)
    s_mem = initialize(state["sender"], method)
    r_mem = initialize(state["receiver"], method)
    cfg = dict(config, lr=method.lr)
    hits = 0
    if checkpoints[0] != 0 or any(ep % cfg["batchSize"] for ep in checkpoints):
        raise ValueError("Observer requires a post-intervention zero and full batches")
    for ep in checkpoints:
        while state["episodes"] < ep:
            cfg["lr"] = method.earlyLR if method.earlyLR and state["episodes"] < method.earlyUntil else method.lr
            if method.unilateral:
                slp.train_batch_selective_instrumented(state, cfg, update_receiver=False)
            else:
                slp.train_batch(state, cfg)
                after_update(state["sender"], method, s_mem, state["episodes"])
                after_update(state["receiver"], method, r_mem, state["episodes"])
            hits += round(state["lastBatchMeanReward"] * cfg["batchSize"])
        observe(state, hits)
    return state
