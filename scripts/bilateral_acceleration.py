"""Freeze and evaluate the separate experiment on early reward costs."""
from __future__ import annotations

from dataclasses import replace
import argparse

from bilateral_io import CONFIG
from bilateral_methods import CONTROLS, Method
from register_bilateral import register, build
from pathlib import Path
from study_archive import digest, read, file_digest


def options(keep):
    def fast(rate, finish=1500, **other):
        return replace(keep, earlyLR=float(rate), earlyUntil=finish, **other)
    return {
        "Fast12": fast(12), "Fast14": fast(14), "Fast16": fast(16), "Fast18": fast(18),
        "Pulse14": fast(14, 1000), "Pulse16": fast(16, 1000),
        "Ease14": fast(14, guardUntil=1250), "Ease16": fast(16, guardUntil=1250),
        "Quick14": fast(14, 1000, guardUntil=1000),
        "Quick16": fast(16, 1000, guardUntil=1000),
        "Small14": fast(14, radiusS=10., radiusR=10.),
        "Small16": fast(16, radiusS=10., radiusR=10.),
        "Wide14": fast(14, radiusS=12., radiusR=12.),
        "MoreCol14": fast(14, balance=.5),
        "MoreCol16": fast(16, balance=.5),
        "MoreCol18": fast(18, balance=.5),
    }


def choose(plan, result):
    stats = result["steps"]["5000"]
    keep, ref = stats["Keep65"], stats["N10"]
    ranked = []
    for i, name in enumerate(plan["details"]["screen"]):
        v = stats[name]
        meets = {"successKeep": v["success"] - keep["success"] >= .015,
                 "successN10": v["success"] - ref["success"] >= .0025,
                 "N": v["N"] - keep["N"] >= -.005, "W": v["W"] - keep["W"] >= -.0175,
                 "lowDirections": v["lowDirections"] <= keep["lowDirections"] + 1,
                 "anyLowPairs": v["anyLowPairs"] <= keep["anyLowPairs"] + 1}
        ranked.append({"arm": name, "eligible": all(meets.values()), "tests": meets, "order": i})
    ranked.sort(key=lambda x: (not x["eligible"], -stats[x["arm"]]["success"], -stats[x["arm"]]["W"],
                               -stats[x["arm"]]["N"], stats[x["arm"]]["lowDirections"], x["order"]))
    return {"all": ranked, "winner": next((x["arm"] for x in ranked if x["eligible"]), None)}


def decision(plan, result):
    name = plan["candidate"]
    if name == "Keep65":
        return {"fallback": True}
    tests = {}
    for other, condition in (("Keep65", {"success": .01, "N": -.01, "W": -.02}),
                             ("N10", {"success": 0., "N": -.01, "W": .02})):
        delta = result["comparisons"]["5000"][name+"-"+other]["paired"]
        tests[other] = {m: delta[m]["lo"] > cutoff for m, cutoff in condition.items()}
    return {"tests": tests, "passed": all(all(values.values()) for values in tests.values())}


def define(block):
    prior = read(CONFIG / "049.receipt.json")
    keep = Method(**read(CONFIG / "049.json")["methods"]["Keep65"])
    methods = {**{k: CONTROLS[k] for k in ("UL10", "P10", "N10")}, "Keep65": keep}
    if block == "058":
        choices = options(keep)
        return build(block, {**methods, **choices}, None, [], [],
                     "Recover early rewards without losing retention. Development only.",
                     {"confirmation049": digest(prior)}, {"screen": list(choices), "protocol": "acceleration.md"})
    screen = read(CONFIG / "058.acceleration.json")
    source = read(CONFIG / "058.json")
    if screen["plan"] != digest(source):
        raise ValueError("Wrong prior screen")
    name = screen["selection"]["winner"] or "Keep65"
    comparisons = [[name, "N10", "matchedGate"], [name, "P10", "matchedGate"], [name, "UL10", "unilateralGate"]]
    if name != "Keep65":
        chosen = Method(**source["methods"][name])
        methods[name] = chosen
        methods["N10Schedule"] = replace(CONTROLS["N10"], earlyLR=chosen.earlyLR, earlyUntil=chosen.earlyUntil)
        comparisons.extend([[name, "Keep65", "matchedGate"], [name, "N10Schedule", "matchedGate"]])
    return build(block, methods, name, [], comparisons, "Test the fixed 058 choice against both reference methods.",
                 {"acceleration058": digest(screen)}, {"protocol": "acceleration.md"})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("block", choices=["058", "059"])
    plan = define(p.parse_args().block)
    plan["analysisAtRegistration"]["bilateral_acceleration.py"] = file_digest(Path(__file__))
    plan["details"]["protocolHash"] = file_digest(CONFIG / "acceleration.md")
    register(plan)
