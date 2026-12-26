"""Lossless v0.8 study format, provenance checks and safe resume boundaries."""
from __future__ import annotations

import base64
import json
import math
import os
import struct
import tempfile
from pathlib import Path

from bilateral_design import DIRS, PROTOCOL, ROOT, checkpoints, initial_state, seed_row, stream, trainer
from study_archive import digest, file_digest, read

CONFIG = ROOT / "configs/v080"
FORMAT = "signallab-08-f64le"
BASE_FILES = ("signallab_py.py", "bilateral_design.py", "bilateral_io.py", "study_archive.py",
              "bilateral_methods.py", "run_bilateral.py")


def save(path: Path, data, *, pretty: bool = False):
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(data, indent=2 if pretty else None, separators=None if pretty else (",", ":"),
                         ensure_ascii=False, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(mode="wb", delete=False, dir=path.parent, prefix=".writing-") as f:
        tmp = Path(f.name)
        f.write(content.encode("utf-8"))
        f.flush()
        os.fsync(f.fileno())
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def encode(s, r) -> str:
    values = [v for rows in (s, r) for row in rows for v in row]
    if not all(map(math.isfinite, values)):
        raise ValueError("Nonfinite policy")
    return base64.b64encode(struct.pack(f"<{len(values)}d", *values)).decode("ascii")


def decode(payload: str, k: int) -> tuple[list, list]:
    data = base64.b64decode(payload, validate=True)
    if len(data) != k * 128 or base64.b64encode(data).decode("ascii") != payload:
        raise ValueError(f"Invalid binary policy pair for K={k}")
    values = struct.unpack(f"<{16 * k}d", data)
    if not all(math.isfinite(v) and abs(v) < 1e5 for v in values):
        raise ValueError("Invalid logit")
    return ([list(values[j:j + k]) for j in range(0, 8 * k, k)],
            [list(values[j:j + 8]) for j in range(8 * k, 16 * k, 8)])


def sources(block: str) -> dict:
    files = list(BASE_FILES)
    if block in ("053", "054"):
        files.append("bilateral_switches.py")
    if block in ("055", "056", "057"):
        files.append("bilateral_conventions.py")
    return {name: file_digest(ROOT / "scripts" / name) for name in files}


def common(block: str) -> dict:
    b = PROTOCOL["blocks"][block] if block != "pilot" else {"purpose": "pilot", "n": 2}
    return {"block": block, "schema": FORMAT, "protocol": digest(PROTOCOL),
            "purpose": b["purpose"], "n": b["n"], "config": trainer(block),
            "pretrain": PROTOCOL["priorEpisodes"], "steps": checkpoints(block),
            "seeds": [seed_row(block, i) for i in range(b["n"])], "directions": list(DIRS),
            "sourceSha256": sources(block)}


def plan_for(block: str) -> dict:
    if block not in PROTOCOL["blocks"]:
        raise ValueError("Unknown official study")
    plan = read(CONFIG / f"{block}.json")
    check = common(block)
    if digest({k: plan[k] for k in check}) != digest(check):
        raise ValueError(f"{block}: protocol or implementation changed")
    names = plan["arms"]
    if not names or len(names) != len(set(names)) or set(names) != set(plan["methods"]):
        raise ValueError("Invalid arm allocation")
    if block == "046" and names != PROTOCOL["blocks"][block]["arms"]:
        raise ValueError("Invalid replication design")
    if (CONFIG / f"{block}.receipt.json").is_file():
        if read(CONFIG / f"{block}.receipt.json")["plan"] != digest(plan):
            raise ValueError(f"{block}: plan disagrees with archived receipt")
    return plan


def header(plan: dict) -> dict:
    return {"schema": FORMAT, "block": plan["block"], "plan": digest(plan)}


def manifest(plan: dict) -> dict:
    return {**header(plan), "n": plan["n"], "arms": plan["arms"], "steps": plan["steps"],
            "encoding": "base64 little-endian float64. 8 x K sender then K x 8 receiver. Row major.",
            "sourceSha256": plan["sourceSha256"]}


def validate_path(series: list, steps: list, k: int, rng_start: int, noisy: bool) -> list:
    if type(series) is not list or len(series) != len(steps):
        raise ValueError("Missing or surplus checkpoints")
    states, last_hits, last_ep = [], 0, 0
    for point, ep in zip(series, steps):
        if set(point) != {"ep", "hits", "rng", "logits"}:
            raise ValueError("Unexpected checkpoint keys")
        if any(type(point[f]) is not int for f in ("ep", "hits", "rng")):
            raise ValueError("Checkpoint metadata must be integers")
        if point["ep"] != ep or not 0 <= point["hits"] - last_hits <= ep - last_ep:
            raise ValueError("Bad checkpoint clock or reward count")
        last_hits, last_ep = point["hits"], ep
        state = point["rng"]
        if not 0 <= state < 2**32:
            raise ValueError("Invalid PRNG state")
        if not noisy or ep == 0:
            if state != (rng_start + 3 * ep * 0x6D2B79F5) % 2**32:
                raise ValueError("Wrong initial state or clean training stream")
        states.append(state)
        decode(point["logits"], k)
    return states


def validate_row(row: dict, i: int, plan: dict) -> None:
    seeds = plan["seeds"][i]
    k, p = plan["config"]["K"], plan["config"]["noiseP"]
    raw = {k: v for k, v in row.items() if k != "sha256"}
    if row.get("sha256") != digest(raw):
        raise ValueError(f"Row {i} content digest mismatch")
    if set(raw) != {"i", "seeds", "originals", "directions"} or type(row["i"]) is not int or row["i"] != i:
        raise ValueError("Unexpected fields or out-of-order pair")
    if digest(row["seeds"]) != digest(seeds) or set(row["originals"]) != set(seeds):
        raise ValueError("Wrong team seeds")
    if set(row["directions"]) != set(DIRS):
        raise ValueError("Missing or extra direction")
    for payload in row["originals"].values():
        decode(payload, k)
    for d in DIRS:
        streams = row["directions"][d]
        if set(streams) != set(plan["arms"]):
            raise ValueError("Wrong arm identities")
        initial = initial_state(*stream(seeds, d))
        reference = None
        for name in plan["arms"]:
            run = streams[name]
            if plan["block"] in ("053", "054"):
                from bilateral_switches import check_series
                states = check_series(run, plan, seeds, d)
            elif plan["block"] in ("055", "056", "057"):
                from bilateral_conventions import check_series
                states = check_series(run, plan, seeds, d, name)
            else:
                states = validate_path(run, plan["steps"], k, initial, p > 0)
            if reference is not None and states != reference:
                raise ValueError("Training streams are not paired")
            reference = states


def validate(data: dict, plan: dict, *, partial=False) -> None:
    h = {k: v for k, v in data.items() if k != "records"}
    if digest(h) != digest(header(plan)):
        raise ValueError("Data belongs to a different study")
    records = data["records"]
    if type(records) is not list or len(records) > plan["n"] or (not partial and len(records) != plan["n"]):
        raise ValueError("Unexpected number of pairs")
    receipt = CONFIG / f"{plan['block']}.receipt.json"
    pins = None if not receipt.exists() else read(receipt)
    if pins and (pins["plan"] != digest(plan) or len(pins["rows"]) != plan["n"]):
        raise ValueError("Archive index does not match this plan")
    for i, row in enumerate(records):
        validate_row(row, i, plan)
        if pins and pins["rows"][i] != row["sha256"]:
            raise ValueError(f"Archived record mismatch at pair {i}")


def load(folder: Path, plan: dict, *, partial=False) -> dict:
    if digest(read(folder / "config_used.json")) != digest(plan):
        raise ValueError("Frozen configuration mismatch")
    if digest(read(folder / "run_manifest.json")) != digest(manifest(plan)):
        raise ValueError("Run manifest mismatch")
    data = read(folder / "results.json")
    validate(data, plan, partial=partial)
    return data
