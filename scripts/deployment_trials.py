"""One-swap deployment study. Evaluators never enter the actors' training state."""
from __future__ import annotations

import signallab_py as lab
from bilateral_conventions import run_series
from bilateral_design import DIRS, initial_state, stream
from bilateral_io import decode, encode, validate_path
from study_archive import digest


def simulate(plan, i):
    sample = plan["samples"][i]
    seeds = sample["teams"]
    local = dict(plan, config=dict(plan["config"], noiseP=sample["noiseP"]))
    teams, originals = {}, {}
    for label, seed in seeds.items():
        team = lab.create_pair_state(seed, label, local["config"])
        lab.train_pair_to_episodes(team, plan["pretrain"], local["config"])
        teams[label] = team
        originals[label] = encode(team["sender"]["logits"], team["receiver"]["logits"])
    rows = {}
    for d in DIRS:
        trials, shared_trace = {}, None
        for arm in plan["arms"]:
            result = run_series(local, teams[d[0]]["sender"], teams[d[1]]["receiver"], seeds, d, arm)
            trials[arm] = {"final": result["series"][-1]}
            if "probe" in result:
                proof = result["probe"]
                actual = proof.pop("trace")
                if shared_trace is not None and shared_trace != actual:
                    raise ValueError("Different demonstrations for the matched schedules")
                shared_trace = actual
                trials[arm]["probe"] = proof
        rows[d] = dict(arms=trials, trace=shared_trace)
    for role, team in teams.items():
        if originals[role] != encode(team["sender"]["logits"], team["receiver"]["logits"]):
            raise ValueError("An original role was updated")
    row = dict(i=i, seeds=seeds, noiseP=sample["noiseP"], originals=originals, directions=rows)
    row["sha256"] = digest(row)
    validate(plan, row, i)
    return row


def validate(plan, row, i):
    from base64 import b64decode
    expected = plan["samples"][i]
    if set(row) != {"i", "seeds", "noiseP", "originals", "directions", "sha256"}:
        raise ValueError("Unexpected deployment fields")
    identity = dict(teams=row["seeds"], noiseP=row["noiseP"])
    if (type(row["i"]) is not int or row["i"] != i or digest(identity) != digest(expected)
            or digest({k: v for k, v in row.items() if k != "sha256"}) != row["sha256"]):
        raise ValueError("Wrong sample, noise or row digest")
    if set(row["originals"]) != {"A", "B"} or set(row["directions"]) != set(DIRS):
        raise ValueError("Wrong roles")
    for policy in row["originals"].values():
        decode(policy, 8)
    for d, result in row["directions"].items():
        if set(result) != {"arms", "trace"} or set(result["arms"]) != set(plan["arms"]):
            raise ValueError("Missing or extra comparison")
        if len(b64decode(result["trace"], validate=True)) != 6400:
            raise ValueError("Incomplete demonstrations")
        rng = set()
        for name, arm in result["arms"].items():
            probe = name in plan["details"]["players"]
            if set(arm) != ({"probe", "final"} if probe else {"final"}):
                raise ValueError("Unexpected probe information")
            validate_path([arm["final"]], [5000], 8, initial_state(*stream(row["seeds"], d)), row["noiseP"] > 0)
            rng.add(arm["final"]["rng"])
            if probe:
                proof = arm["probe"]
                if set(proof) != {"afterProbe", "unresolved", "hitsAfter", "rngAfter"}:
                    raise ValueError("Invalid probe handoff")
                decode(proof["afterProbe"], 8)
                if (type(proof["hitsAfter"]) is not int or not 0 <= proof["hitsAfter"] <= 1600 or
                        not 0 <= arm["final"]["hits"] - proof["hitsAfter"] <= 3400):
                    raise ValueError("Impossible training hit count")
        if len(rng) != 1:
            raise ValueError("Methods used different training streams")
