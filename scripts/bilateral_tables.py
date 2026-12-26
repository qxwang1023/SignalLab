"""Build compact offline observations and lossless endpoint tables for the v0.8 viewer."""
from __future__ import annotations

import csv
from io import StringIO

from bilateral_design import DIRS

FIELDS = ["N", "S", "R", "success"]
ENDPOINT = ["block", "i", "seedA", "seedB", "direction", "arm", "ep", "N", "S", "R", "M", "W",
            "Ng", "Sg", "Rg", "Wg", "success", "cross", "initial"]


def csv_text(fields, rows):
    out = StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def compact(value):
    return round(value, 8) if value is not None else None


def to_viewer(plan, summary, rows, records):
    """One index per seed; directions and clocks keep their explicit order."""
    switch = plan["block"] in ("053", "054")
    names = list(plan["arms"])
    keys = FIELDS if not switch else [k for k in rows[0] if k not in ("i", "direction", "arm", "time", "A", "B", "C")]
    steps = [int(x) for x in summary["steps"]]
    cols = "time" if switch else "ep"
    lookup = {(r["i"], r["direction"], r["arm"], r[cols]): r for r in rows}
    if len(lookup) != len(rows) or len(rows) != plan["n"]*2*len(names)*len(steps):
        raise ValueError("Unexpected row count")
    points = []
    for i in range(plan["n"]):
        directions = []
        for d in DIRS:
            values = []
            for a in names:
                values.append([[compact(lookup[(i,d,a,t)][k]) for k in keys] for t in steps])
            directions.append(values)
        points.append(directions)
    item = {"fields": keys, "steps": steps, "seeds": plan["seeds"], "points": points,
            "memory": plan["memory"], "methods": plan["methods"], "config": plan["config"]}
    if plan["block"] in ("046", "049", "050", "051", "052", "059", "061"):
        item["originals"] = [r["originals"] for r in records]
    return item


def endpoint_rows(block, rows):
    return [dict(block=block, **r) for r in rows if r["ep"] in (5000, 15000)]


def switch_rows(block, rows):
    return [dict(block=block, **r) for r in rows]
