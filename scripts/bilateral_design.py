"""Shared protocol constants and random stream identities. No training or scoring."""
from __future__ import annotations

from pathlib import Path
from study_archive import read

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = read(ROOT / "configs/v080_protocol.json")
DIRS = ("AB", "BA")
PHASES = ("swap", "hop2", "continued") + tuple(
    f"cycle{cycle}-{branch}" for cycle in range(1, 4) for branch in ("S", "R", "new", "stay")
)


def hash32(text) -> int:
    # Independent implementation of the integer seed transformation. The PRNG
    # hashes its constructor argument once more after the stream tag is derived.
    x = 2166136261
    for c in str(text):
        x = ((x ^ ord(c)) * 16777619) % 2**32
    x = ((x ^ (x >> 16)) * 0x85EBCA6B) % 2**32
    x = ((x ^ (x >> 13)) * 0xC2B2AE35) % 2**32
    return x ^ (x >> 16)


def initial_state(seed: int, tag: str) -> int:
    return hash32(hash32(f"{seed}::{tag}"))


def seed_row(block: str, i: int) -> dict:
    cfg = PROTOCOL["seeds"]
    if block == "pilot":
        starts, n = cfg["pilot"], cfg["pilotPairs"]
    else:
        plan = PROTOCOL["blocks"][block]
        base = cfg["base"] + cfg["blockStep"] * (int(block) - cfg["firstBlock"])
        starts = [base + offset for offset in cfg["offsets"][:plan.get("teams", 2)]]
        n = plan["n"]
    if type(i) is not int or not 0 <= i < n:
        raise ValueError("Out-of-range pair index")
    return {name: start + i * cfg["step"] for name, start in zip("ABC", starts)}


def stream(seeds: dict, direction: str, phase: str = "swap") -> tuple[int, str]:
    if direction not in DIRS or phase not in PHASES:
        raise ValueError("Invalid phase or direction")
    a, b = direction
    # No method name, result, or filename in the random stream selection.
    return 31 * seeds[a] + seeds[b], f"bilateral08-{direction}-{phase}"


def checkpoints(block: str) -> list[int]:
    if block == "pilot":
        return [0, 50, 500, 1000, 5000]
    plan = PROTOCOL["blocks"][block]
    key = "screenCheckpoints" if block in ("047", "048") else "defaultCheckpoints"
    return PROTOCOL[key] + plan.get("extraCheckpoints", [])


def trainer(block: str) -> dict:
    cfg = PROTOCOL["base"].copy()
    if block != "pilot":
        plan = PROTOCOL["blocks"][block]
        cfg.update({key: plan[key] for key in ("K", "noiseP") if key in plan})
    return cfg
