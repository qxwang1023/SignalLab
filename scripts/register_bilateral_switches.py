"""Designs for paired switching and revisits, separate from the main confirmation."""
import argparse
from dataclasses import asdict

from bilateral_io import CONFIG, ROOT
from bilateral_methods import CONTROLS, Method
from register_bilateral import register, build
from study_archive import read, digest, file_digest


def define(block):
    selection = read(CONFIG / "048.selection.json")
    if selection["selection"]["winner"] != "Keep65":
        raise ValueError("Expected the frozen second-screen selection")
    local = Method(**read(CONFIG / "048.json")["methods"]["Keep65"])
    p8, p10, n10 = (CONTROLS[key] for key in ("P8", "P10", "N10"))
    if block == "053":
        modes = {
            "P8": (p8, p8, "local"), "P8Match": (p8, p8, "cross_norm"),
            "P10": (p10, p10, "local"), "P10N10": (p10, n10, "local"),
            "P10Keep": (p10, local, "local"), "N10": (n10, n10, "local"),
            "Keep65": (local, local, "local"),
        }
        hypothesis = ("Given a common P10 first hop, does Keep65 on hop two improve the worse of the previous "
                      "and fresh partnerships? Also compare original A, all three and the privileged historical control.")
        detail = {"primary": ["P10Keep", "P10N10"], "secondary": [["P8Match", "P8"], ["Keep65", "N10"]],
                  "budget": [5000, 5000], "roles": "AB keeps sender A, BA keeps receiver A, second partner is C.",
                  "access": "P8Match alone uses the other role's scalar norm at the second switch."}
    else:
        modes = {
            "P10": (p10, p10, "reapply"),
            "N10": (n10, n10, "reapply"),
            "Keep65": (local, local, "reapply"),
            "Plain": (local, local, "plain"),
            "OnlyNew": (local, local, "onlyNew"),
            "Recall": (local, local, "recall"),
        }
        hypothesis = ("With the same 5k Keep65 start, separate immediate use, relearning, and explicit restoration. "
                      "Compare each switching branch with the same active-update schedule on the new partnership.")
        detail = {"primary": ["Keep65", "Plain"], "secondary": [["Recall", "Keep65"], ["Keep65", "N10"]],
                  "initialEpisodes": 5000, "cycles": 3, "episodeBudgetPerCycle": 4000,
                  "updatesPerRolePerCycle": 3000, "clock": "Reset recent baseline and episode counters per segment.",
                  "segments": ["1000 sender only", "1000 receiver only", "2000 bilateral"],
                  "laterSteps": {"singleRole": [0, 200, 1000], "bilateral": [0, 200, 2000]},
                  "access": "Recall uses a known switch cue and two private top-action vectors per agent. Other arms do not load snapshots."}
    detail["modes"] = {a: {"first": asdict(x), "style": style} for a, (x, _, style) in modes.items()}
    plan = build(block, {a: m for a, (_, m, _) in modes.items()}, detail["primary"][0], [], [], hypothesis,
                 {"selection048": digest(selection)}, detail)
    plan["analysisAtRegistration"] = {name: file_digest(ROOT / "scripts" / name)
                                      for name in ("analyze_switches.py", "verify_switches.py")}
    if block == "054":
        for role in ("sender", "receiver"):
            plan["memory"]["Recall"][role] = {"indices": 16, "float64": 0, "bitsIfPacked": 48}
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("block", choices=["053", "054"])
    register(define(parser.parse_args().block))
