"""Create a new study definition before training. Existing registrations are immutable."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json

from bilateral_io import CONFIG, ROOT, common
from bilateral_methods import CONTROLS, Method
from study_archive import digest, file_digest, read


SCREEN = {
    "Fixed11": Method(radiusS=11., radiusR=11.),
    "Reset11": Method(radiusS=11., radiusR=11., equalize=True),
    "TiltS": Method(radiusS=11.2, radiusR=10.8),
    "TiltR": Method(radiusS=10.8, radiusR=11.2),
    "Bal25": Method(balance=0.25, balanceUntil=1500),
    "Bal100": Method(balance=1., balanceUntil=1500),
    "BalFree": Method(until=0, balance=0.25, balanceUntil=1500),
    "ResetBal": Method(radiusS=11., radiusR=11., equalize=True, balance=0.25, balanceUntil=1500),
    "Guard35": Method(floor=0.35, strength=1.5, guardUntil=1500),
    "Guard45": Method(floor=0.45, strength=1.5, guardUntil=1500),
    "GuardBal": Method(floor=0.45, strength=1.5, guardUntil=1500, balance=0.25, balanceUntil=1500),
    "First8": Method(earlyLR=8., earlyUntil=1000),
    "First12": Method(earlyLR=12., earlyUntil=1000),
}


def build(block, methods, candidate, candidates, comparisons, hypothesis, prior=None, details=None):
    plan = common(block)
    k = plan["config"]["K"]
    if len(set(methods)) != len(methods) or not set(candidates).issubset(methods):
        raise ValueError("Invalid method set")
    if any(c not in methods or r not in methods or c == r for c, r, gate in comparisons):
        raise ValueError("Invalid comparison")
    if candidate and candidate not in methods:
        raise ValueError("Invalid main candidate")
    if any(name in CONTROLS and m != CONTROLS[name] for name, m in methods.items()):
        raise ValueError("Control redefined")
    plan.update(
        registeredUtc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        hypothesis=hypothesis, prior=prior, details=details,
        analysisAtRegistration={name: file_digest(ROOT / "scripts" / name) for name in
                                ("analyze_bilateral.py", "verify_bilateral.py")},
        arms=list(methods), candidate=candidate, candidates=candidates, comparisons=comparisons,
        methods={name: asdict(m) for name, m in methods.items()},
        memory={name: {role: m.storage(role, k) for role in ("sender", "receiver")}
                for name, m in methods.items()})
    return plan


def register(plan):
    block = plan["block"]
    if (ROOT / "STOP_REQUESTED").exists():
        raise InterruptedError("STOP_REQUESTED")
    if (ROOT / "runs" / block).exists():
        raise ValueError("Cannot register after a study has started")
    CONFIG.mkdir(parents=True, exist_ok=True)
    path = CONFIG / f"{block}.json"
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(plan, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(plan["registeredUtc"], block, "registered", digest(plan))


def make_initial(block):
    if block == "046":
        return build(block, CONTROLS, "N10", [], [
            ["N10", "P10", "matchedGate"], ["N10", "P8", "originalP50Gate"],
            ["N10", "UL10", "unilateralGate"], ["N10", "UL8", "unilateralGate"],
            ["N8", "P8", "matchedGate"]],
            "Primary: at 5k N10 minus P10 clears both lower CI bounds. Compare learning rate and projection independently.")
    if block == "047":
        methods = {label: CONTROLS[label] for label in ("UL10", "P10", "N10")}
        return build(block, {**methods, **SCREEN}, None, list(SCREEN), [],
                     "Development only. Seek fewer low directions without a material loss in new-team accuracy.")
    if block in ("049", "050", "051", "052"):
        lock = read(CONFIG / "048.selection.json")
        source = read(CONFIG / "048.json")
        if lock["plan"] != digest(source):
            raise ValueError("Screen lock does not match the registered screen")
        choice = lock["selection"]["winner"]
        methods = {label: CONTROLS[label] for label in ("UL10", "P8", "P10", "N10")}
        if choice:
            methods[choice] = Method(**source["methods"][choice])
        cand = choice or "N10"
        controls = ([["N10", "matchedGate"]] if choice else []) + [
            ["P10", "matchedGate"], ["P8", "originalP50Gate"], ["UL10", "unilateralGate"]]
        return build(block, methods, cand, [], [[cand, key, rule] for key, rule in controls],
                     "Evaluate the single frozen local method vs N10, or replicate N10 vs P10 if none qualified. Only 049 is confirmatory.",
                     {"selection048": digest(lock), "fallback": not bool(choice)})
    raise ValueError("This stage requires a separately specified prospective design")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("block", choices=["046", "047", "049", "050", "051", "052"])
    register(make_initial(ap.parse_args().block))
