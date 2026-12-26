"""Prospective role-schedule experiment on disjoint reserved pairs."""
from __future__ import annotations

import argparse

from bilateral_io import CONFIG, ROOT
from bilateral_methods import CONTROLS, Method
from register_bilateral import build, register
from study_archive import read, digest, file_digest


def select(plan, outcome):
    scores = outcome["steps"]["5000"]
    reference = scores["Keep65"]
    table = []
    for name, spec in plan["details"]["players"].items():
        if spec["rule"] != "split":
            continue
        m = scores[name]
        ok = {"N": m["N"] - reference["N"] >= -.01, "W": m["W"] - reference["W"] >= .015,
              "success": m["success"] >= reference["success"],
              "lowPairs": m["anyLowPairs"] <= reference["anyLowPairs"],
              "lowDirections": m["lowDirections"] <= reference["lowDirections"]}
        table.append(dict(arm=name, length=spec["length"], tests=ok, eligible=all(ok.values())))
    table.sort(key=lambda a: (not a["eligible"], -scores[a["arm"]]["success"],
                               -scores[a["arm"]]["W"], -scores[a["arm"]]["N"], a["length"]))
    return {"all": table, "winner": next((a["arm"] for a in table if a["eligible"]), None)}


def define(block):
    earlier = read(CONFIG / "059.json")
    prior = {"acceleration": digest(read(CONFIG / "059.receipt.json"))}
    arms = {"UL10": CONTROLS["UL10"], "N10": CONTROLS["N10"],
            "Keep65": Method(**earlier["methods"]["Keep65"]), "Ease16": Method(**earlier["methods"]["Ease16"])}
    if block == "055":
        lengths, control_length, candidate, tests = [50, 100, 150, 200, 300, 400, 800], 200, None, []
    else:
        lock = read(CONFIG / "055.convention.json")
        if digest(read(CONFIG / "055.json")) != lock["plan"]:
            raise ValueError("Wrong schedule development plan")
        prior["selection"] = digest(lock)
        candidate = lock["selection"]["winner"] or "Split200"
        control_length = int(candidate[5:])
        lengths = [control_length]
        if block == "057":
            lengths.append(800 if control_length != 800 else 1200)
        tests = [[candidate, key, "matchedGate"] for key in ("Keep65", "Ease16", "N10", "Whole", "Sender")]
        if block == "057":
            tests.extend([[f"Split{lengths[1]}", key, "matchedGate"] for key in ("Keep65", candidate)])
    players = {f"Split{n}": dict(length=n, rule="split") for n in lengths}
    players["Whole"] = dict(length=control_length, rule="whole")
    players["Sender"] = dict(length=control_length, rule="sender")
    for name in players:
        arms[name] = Method(until=0)
    plan = build(block, arms, candidate, [], tests, "Does reward-only scheduled probing improve simultaneous retention and cumulative payoff?",
                 prior, {"protocolHash": file_digest(CONFIG / "conventions.md"), "players": players,
                         "sharedSchedule": True, "gap": 5.0, "counter": [2,-1]})
    for name in players:
        plan["memory"][name] = {role: dict(float64=0, indices=8, int16=64, bitsIfPacked=1048)
                                for role in ("sender", "receiver")}
    plan["analysisAtRegistration"].update({name: file_digest(ROOT / "scripts" / name)
                                           for name in ("register_conventions.py", "verify_conventions.py")})
    return plan


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("block", choices=["055", "056", "057"])
    register(define(p.parse_args().block))
