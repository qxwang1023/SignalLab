"""Count overlapping gains within the same pair, using the published full-precision CSVs.

These descriptive counts are not tests of a population mean. One observation
averages both directions after taking the minimum S and R in each direction.
"""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOL = 1e-8  # one unit of the compact viewer's eight decimal places
EXAMPLES = (
    ("046", 5000, "N10", "P10"),
    ("049", 5000, "Keep65", "N10"),
    ("050", 15000, "Keep65", "N10"),
    ("051", 5000, "Keep65", "N10"),
    ("056", 5000, "Split800", "Keep65"),
    ("059", 5000, "Ease16", "Keep65"),
    ("067", 5000, "Restore", "N10"),
    ("068", 5000, "Restore", "N10"),
    ("069", 5000, "Restore", "Keep65"),
)


def joint_counts(n, read):
    """Return the nonexclusive subsets of pair indices for a contrast."""
    if n < 1:
        raise ValueError("Empty group")
    groups = {k: [] for k in ("both", "roles", "earned", "limits", "trade", "loss")}
    for i in range(n):
        metrics = {k: [] for k in ("N", "S", "R", "W", "success")}
        for d in ("AB", "BA"):
            both = read(i, d)
            if len(both) != 2:
                raise ValueError("Expected two methods per direction")
            for j, row in enumerate(both):
                scores = {k: float(row[k]) for k in metrics}
                if not all(0 <= x <= 1 for x in scores.values()):
                    raise ValueError("Invalid probability")
                if abs(min(scores["S"], scores["R"]) - scores["W"]) > 1e-12:
                    raise ValueError("W must be the directional minimum")
                for key in metrics:
                    metrics[key].append((1 if j == 0 else -1) * scores[key])
        delta = {k: sum(v)/2 for k, v in metrics.items()}
        if delta["N"] > -.01 + TOL and delta["W"] > .02 + TOL:
            groups["limits"].append(i)
        if delta["W"] < -TOL:
            groups["loss"].append(i)
        if delta["W"] <= TOL:
            continue
        if delta["N"] < -TOL:
            groups["trade"].append(i)
        if delta["N"] > TOL:
            groups["both"].append(i)
            if delta["S"] > TOL and delta["R"] > TOL:
                groups["roles"].append(i)
            if delta["success"] > TOL:
                groups["earned"].append(i)
    return groups


def example_counts():
    rows = {}
    for file in ("v080_directions.csv", "v080_selective.csv"):
        with (ROOT / "reports" / file).open(encoding="utf8", newline="") as f:
            for r in csv.DictReader(f):
                if r["block"] == "060" and file == "v080_selective.csv":
                    continue  # the selection screen reuses the same sample
                key = r["block"], int(r.get("ep", 5000)), int(r["i"]), r["direction"], r["arm"]
                if key in rows:
                    raise ValueError("Duplicate direction")
                rows[key] = r
    for block, ep, a, b in EXAMPLES:
        ids = {key[2] for key in rows if key[:2] == (block, ep)}
        if ids != set(range(len(ids))):
            raise ValueError("Missing pair")
        groups = joint_counts(len(ids), lambda i, d: [rows[block, ep, i, d, m] for m in (a, b)])
        yield block, ep, a, b, len(ids), {key: len(v) for key, v in groups.items()}


if __name__ == "__main__":
    for item in example_counts():
        print(*item)
