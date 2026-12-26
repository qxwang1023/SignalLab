"""Training and typed per-sample storage. Actors never receive the record or a score."""
from __future__ import annotations

from base64 import b64decode
import hashlib

from bilateral_conventions import run_series
from bilateral_design import initial_state, stream
from bilateral_io import decode, encode, validate_path
from compact_probes import actions, play
import signallab_py as lab
from study_archive import digest

ARMS = ("Full","Stop800","Short")


def simulate(plan, i):
    sample = plan["samples"][i]
    seeds, p = sample["teams"], sample["noiseP"]
    local = dict(plan, config=dict(plan["config"], noiseP=p))
    teams, originals = {}, {}
    for label, seed in seeds.items():
        team = lab.create_pair_state(seed, label, local["config"])
        lab.train_pair_to_episodes(team, plan["pretrain"], local["config"])
        teams[label] = team
        originals[label] = encode(team["sender"]["logits"], team["receiver"]["logits"])
    results = {}
    for d in ("AB","BA"):
        full = run_series(local, teams[d[0]]["sender"], teams[d[1]]["receiver"], seeds, d, "Split800")
        proof = full["probe"]
        proof["traceDigest"] = hashlib.sha256(b64decode(proof.pop("trace"),validate=True)).hexdigest()
        data = {"Full":dict(probe=proof, final=full["series"][-1])}
        a, b = actions(originals[d[0]])[0], actions(originals[d[1]])[1]
        for arm, length in plan["lengths"].items():
            data[arm] = play(seeds, d, a, b, p, length)
        results[d] = data
    for label, team in teams.items():
        if encode(team["sender"]["logits"], team["receiver"]["logits"]) != originals[label]:
            raise ValueError("Pretraining altered")
    row = dict(i=i, seeds=seeds, noiseP=p, originals=originals, directions=results)
    row["sha256"] = digest(row)
    validate(plan,row,i)
    return row


def integer(value, upper):
    return type(value) is int and 0 <= value <= upper


def hexstr(value,n):
    return type(value) is str and len(value)==n and all(c in "0123456789abcdef" for c in value)


def validate(plan,row,i):
    sample = plan["samples"][i]
    if (set(row) != {"i","seeds","noiseP","originals","directions","sha256"}
            or not integer(row["i"],239) or row["i"]!=i
            or digest(dict(teams=row["seeds"],noiseP=row["noiseP"])) != digest(sample)
            or row["sha256"] != digest({k:v for k,v in row.items() if k!="sha256"})
            or set(row["originals"]) != {"A","B"} or set(row["directions"]) != {"AB","BA"}):
        raise ValueError("Invalid compact sample")
    for raw in row["originals"].values():
        decode(raw,8)
    for d, data in row["directions"].items():
        if set(data) != set(ARMS) or set(data["Full"]) != {"probe","final"}:
            raise ValueError("Missing comparison")
        final, proof = data["Full"]["final"], data["Full"]["probe"]
        validate_path([final], [5000], 8, initial_state(*stream(row["seeds"],d)), row["noiseP"]>0)
        if (set(proof)!={"afterProbe","traceDigest","unresolved","hitsAfter","rngAfter"}
                or not integer(proof["hitsAfter"],1600) or not 0<=final["hits"]-proof["hitsAfter"]<=3400
                or not integer(proof["rngAfter"],2**32-1) or not hexstr(proof["traceDigest"],64)
                or not isinstance(proof["unresolved"],list) or len(proof["unresolved"])!=2
                or not all(integer(v,8) for v in proof["unresolved"])):
            raise ValueError("Invalid full handoff")
        decode(proof["afterProbe"],8)
        for arm,length in plan["lengths"].items():
            state = data[arm]
            width = 6+(2*length).bit_length()
            if (set(state)!={"packed","actions","hitsProbe","stateProbe","traceProbe",
                             "hits1600","hits","state","trace"}
                    or not integer(state["stateProbe"],2**32-1) or not integer(state["state"],2**32-1)
                    or state["state"]!=final["rng"] or not integer(state["hitsProbe"],2*length)
                    or not integer(state["hits1600"],1600) or not integer(state["hits"],5000)
                    or not 0<=state["hits1600"]-state["hitsProbe"]<=1600-2*length
                    or not 0<=state["hits"]-state["hits1600"]<=3400
                    or not all(hexstr(state[k],64) for k in ("trace","traceProbe"))
                    or not isinstance(state["packed"],list) or len(state["packed"])!=2
                    or not all(hexstr(v,2*width) for v in state["packed"])
                    or not isinstance(state["actions"],list) or len(state["actions"])!=2
                    or not all(type(a) is list and all(integer(x,7) for x in a)
                               and sorted(a)==list(range(8)) for a in state["actions"])):
                raise ValueError("Bad compact play")
        ref=data["Stop800"]
        if (ref["hitsProbe"]!=proof["hitsAfter"] or ref["stateProbe"]!=proof["rngAfter"]
                or ref["traceProbe"]!=proof["traceDigest"]
                or ref["actions"]!=list(map(list, actions(proof["afterProbe"])))):
            raise ValueError("Compact state is not equivalent to Full probes")
