"""Run one frozen bilateral study for a bounded time, one complete pair at a time."""
from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path
import sys
import time

import signallab_py as slp
from bilateral_design import DIRS, ROOT, stream
import bilateral_io as store
from bilateral_methods import CONTROLS, Method, adapt
from study_archive import digest


def pilot_plan() -> dict:
    return {**store.common("pilot"), "arms": list(CONTROLS),
            "methods": {k: dataclasses.asdict(v) for k, v in CONTROLS.items()}}


def record_point(state: dict, hits: int) -> dict:
    return {"ep": state["episodes"], "hits": hits, "rng": state["trainRng"].state,
            "logits": store.encode(state["sender"]["logits"], state["receiver"]["logits"])}


def standard_run(plan: dict, sender: dict, receiver: dict, seeds: dict, d: str, arm: str) -> list:
    result = []
    params = Method(**plan["methods"][arm])
    adapt(sender, receiver, *stream(seeds, d), plan["config"], params,
          plan["steps"], lambda state, hits: result.append(record_point(state, hits)))
    return result


def run_pair(plan: dict, i: int) -> dict:
    seeds = plan["seeds"][i]
    teams = {}
    originals = {}
    for name, seed in seeds.items():
        team = slp.create_pair_state(seed, name, plan["config"])
        slp.train_pair_to_episodes(team, plan["pretrain"], plan["config"])
        teams[name] = team
        originals[name] = store.encode(team["sender"]["logits"], team["receiver"]["logits"])
    directions = {}
    for d in DIRS:
        runs = {}
        for arm in plan["arms"]:
            sender, receiver = teams[d[0]]["sender"], teams[d[1]]["receiver"]
            if plan["block"] in ("053", "054"):
                from bilateral_switches import run_series
                runs[arm] = run_series(plan, teams, seeds, d, arm)
            elif plan["block"] in ("055", "056", "057"):
                from bilateral_conventions import run_series
                runs[arm] = run_series(plan, sender, receiver, seeds, d, arm)
            else:
                runs[arm] = standard_run(plan, sender, receiver, seeds, d, arm)
        directions[d] = runs
    for name, team in teams.items():
        if originals[name] != store.encode(team["sender"]["logits"], team["receiver"]["logits"]):
            raise RuntimeError("Original policy mutated during an intervention")
    row = {"i": i, "seeds": seeds, "originals": originals, "directions": directions}
    row["sha256"] = digest(row)
    store.validate_row(row, i, plan)
    return row


def execute(folder: Path, plan: dict, *, resume=False, seconds=125, max_pairs=None,
            stop: Path = ROOT / "STOP_REQUESTED") -> int:
    if not 0 < seconds <= 150 or (max_pairs is not None and max_pairs < 1):
        raise ValueError("Use 0 < seconds <= 150, max-pairs >= 1")
    start = time.monotonic()
    if stop.exists():
        raise InterruptedError("STOP_REQUESTED")
    if folder.exists() and any(folder.iterdir()):
        if not resume:
            raise ValueError("Nonempty study directory. Use --resume after checking its contents")
        data = store.load(folder, plan, partial=True)
    else:
        if resume:
            raise ValueError("Nothing to resume. Start a fresh run without --resume")
        data = {**store.header(plan), "records": []}
        store.save(folder / "config_used.json", plan, pretty=True)
        store.save(folder / "run_manifest.json", store.manifest(plan), pretty=True)
        store.save(folder / "results.json", data)
    rows, block, n = data["records"], plan["block"], plan["n"]
    first = len(rows)
    while len(rows) < n:
        if stop.exists():
            raise InterruptedError("STOP_REQUESTED")
        now = time.monotonic()
        if now - start >= seconds or (max_pairs is not None and len(rows) - first >= max_pairs):
            break
        row = run_pair(plan, len(rows))
        rows.append(row)
        store.save(folder / "results.json", data)
        print(f"{block} {len(rows)}/{n}  {time.monotonic()-now:.2f}s  {row['sha256'][:12]}", flush=True)
        if stop.exists():
            raise InterruptedError("STOP_REQUESTED after saving a complete pair")
    store.load(folder, plan, partial=len(rows) != n)
    status = "complete" if len(rows) == n else "partial"
    print(f"[{status}] {block} {len(rows)}/{n} pairs, {time.monotonic()-start:.2f}s")
    return len(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("block", help="A registered number such as 046, or pilot")
    p.add_argument("--run-dir", type=Path, help="Use a separate directory for all replays")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seconds", type=float, default=125)
    p.add_argument("--max-pairs", type=int)
    a = p.parse_args()
    if a.block == "pilot" and not a.run_dir:
        p.error("The pilot always needs a separate --run-dir")
    plan = pilot_plan() if a.block == "pilot" else store.plan_for(a.block)
    folder = (a.run_dir or ROOT / "runs" / a.block).resolve()
    runs_dir = (ROOT / "runs").resolve()
    if folder.is_relative_to(runs_dir) and (folder != runs_dir / a.block or a.block == "pilot"):
        p.error("Reserved canonical directory")
    if folder.is_relative_to((ROOT / "versions").resolve()):
        p.error("Cannot write a replay into an archive")
    execute(folder, plan, resume=a.resume, max_pairs=a.max_pairs, seconds=a.seconds)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        raise SystemExit(2)
