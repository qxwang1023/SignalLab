"""Prospective second screen after the first local development sample."""
from dataclasses import replace

from bilateral_io import CONFIG
from bilateral_methods import CONTROLS
from register_bilateral import SCREEN, build, register
from study_archive import digest, read


def refinement():
    prior = read(CONFIG / "047.selection.json")
    if prior["selection"]["winner"] != "ResetBal" or prior["plan"] != digest(read(CONFIG / "047.json")):
        raise ValueError("This refinement requires the original first-screen outcome")
    base = SCREEN["ResetBal"]
    guarded = replace(base, floor=.50, strength=1.5, guardUntil=1500)
    candidates = {
        "ResetBal": base,
        "GuardBal": SCREEN["GuardBal"],
        "Keep45": replace(guarded, floor=.45),
        "Keep50": guarded,
        "Keep55": replace(guarded, floor=.55),
        "Keep60": replace(guarded, floor=.60),
        "Keep65": replace(guarded, floor=.65),
        "Light50": replace(guarded, strength=.6),
        "Strong50": replace(guarded, strength=3.),
        "Long50": replace(guarded, guardUntil=2250, balanceUntil=2250),
        "Short55": replace(guarded, floor=.55, guardUntil=750),
        "SoftCol50": replace(guarded, balance=.1),
        "FullCol50": replace(guarded, balance=.5),
        "Low50": replace(guarded, radiusS=10., radiusR=10.),
        "High50": replace(guarded, radiusS=12., radiusR=12.),
        "Fixed50": replace(guarded, equalize=False),
    }
    controls = {name: CONTROLS[name] for name in ("UL10", "P10", "N10")}
    return build("048", {**controls, **candidates}, None, list(candidates), [],
                 "Test whether a local top-action floor adds to equal initial confidence and balanced columns. Only eligible 048 scores enter the rank.",
                 {"selection047": digest(prior), "winner": "ResetBal"})


if __name__ == "__main__":
    register(refinement())
