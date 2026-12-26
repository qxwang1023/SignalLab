"""Independent probability and budget checks for every three-team and return row."""
from __future__ import annotations

from math import fsum

from bilateral_io import load
from verify_bilateral import Compare, ci, correct, require, unpack


def check_cycles(row, d, raw, label, table, test):
    old = {t: unpack(r, 8) for t, r in row["originals"].items()}
    def state(series, k=-1):
        return unpack(series[k]["logits"], 8)
    def old_min(s, r):
        return min(correct(s, old[d[0]][1], 0), correct(old[d[1]][0], r, 0))
    count = counter = raw["first"][-1]["hits"]
    preceding = raw["first"][-1]
    for no, c in enumerate(raw["cycles"], 1):
        key = (row["i"], d, label, no)
        values = table[key]
        s, r = state([preceding])
        test.number(values["oldBefore"], old_min(s, r), key)
        test.number(values["newBefore"], correct(s, r, 0), key)
        for j, field in enumerate(("oldReady", "old200", "old1000")):
            left, frozen_r = state(c["returnS"], j)
            frozen_s, right = state(c["returnR"], j)
            require(frozen_r == old[d[0]][1] and frozen_s == old[d[1]][0], f"Old policies drifted {key}")
            test.number(values[field], old_min(left, right), key)
            if j == 2:
                test.number(values["newAfterVisit"], correct(left, right, 0), key)
        for k, field in enumerate(("newReady", "new200", "endN")):
            test.number(values[field], correct(*state(c["new"], k), 0), key)
        test.number(values["endW"], old_min(*state(c["new"])), key)
        test.number(values["stayN"], correct(*state(c["stayNew"]), 0), key)
        test.number(values["stayW"], old_min(*state(c["stayNew"])), key)
        require(c["stayS"][-1]["logits"] == c["stayR"][0]["logits"] and
                c["stayR"][-1]["logits"] == c["stayNew"][0]["logits"], "Broken stay continuation")
        for stage, inactive in (("stayS", 1), ("stayR", 0)):
            source = state(c[stage], 0)[inactive]
            for j in (1, 2):
                require(state(c[stage], j)[inactive] == source, "Control's inactive policy moved")
        a, b, both = (c[x][-1]["hits"] for x in ("returnS", "returnR", "new"))
        inc = a + b + both
        ctrl = sum(c[x][-1]["hits"] for x in ("stayS", "stayR", "stayNew"))
        test.number(values["minSegment"], min(2*a, 2*b, both)/2000, key)
        test.number(values["cycleSuccess"], inc/4000, key)
        test.number(values["staySuccess"], ctrl/4000, key)
        count += inc
        counter += ctrl
        test.number(values["cumulative"], count/(5000 + 4000*no), key)
        test.number(values["stayCumulative"], counter/(5000 + 4000*no), key)
        preceding = c["new"][-1]


def check_chain(row, d, raw, label, table, test):
    original = {t: unpack(r, 8) for t, r in row["originals"].items()}
    s1, r1 = unpack(raw["first"][-1]["logits"], 8)
    for point in raw["second"]:
        key = (row["i"], d, label, point["ep"])
        got = table[key]
        s2, r2 = unpack(point["logits"], 8)
        recent = correct(s2, r1, 0) if d == "AB" else correct(s1, r2, 0)
        earliest = correct(s2, original["A"][1], 0) if d == "AB" else correct(original["A"][0], r2, 0)
        fresh = correct(original["C"][0], r2, 0) if d == "AB" else correct(s2, original["C"][1], 0)
        values = {"N1": correct(s1, r1, 0),
                  "W1": min(correct(s1, original[d[0]][1], 0), correct(original[d[1]][0], r1, 0)),
                  "N2": correct(s2, r2, 0), "originalA": earliest, "previousB": recent, "freshC": fresh,
                  "Wrecent": min(recent, fresh), "Wearliest": min(earliest, fresh),
                  "Wall": min(recent, earliest, fresh),
                  "cumulative": (raw["first"][-1]["hits"]+point["hits"])/(5000+point["ep"])}
        for m, value in values.items():
            test.number(got[m], value, key)


def verify(plan, folder, report, rows):
    data = load(folder, plan)
    test = Compare()
    table = {(x["i"], x["direction"], x["arm"], x["time"]): x for x in rows}
    chain = plan["block"] == "053"
    require(len(rows) == len(table) == 2 * plan["n"] * len(plan["arms"]) * (len(plan["steps"]) if chain else 3),
            "Wrong switch observations")
    for row in data["records"]:
        for d in ("AB", "BA"):
            arms = row["directions"][d]
            same_first = {}
            for a, raw in arms.items():
                k = str(sorted(plan["details"]["modes"][a]["first"].items()))
                require(raw["first"] == same_first.setdefault(k, raw["first"]), "Mismatched starting branch")
                (check_chain if chain else check_cycles)(row, d, raw, a, table, test)
            if not chain:
                for a, raw in arms.items():
                    last = raw["first"][-1]
                    for c in raw["cycles"]:
                        require(c["stayS"][0]["logits"] == last["logits"], "Stay path restarted")
                        last = c["stayNew"][-1]
    n = plan["n"]
    for step, by_arm in report["steps"].items():
        def units(a, m):
            return [fsum(table[i, d, a, int(step)][m] for d in ("AB", "BA"))/2 for i in range(n)]
        def compare_ci(got, x, y):
            vals = [a-b for a,b in zip(x,y)]
            for field, expected in zip(("mean", "lo", "hi"), ci(vals)):
                test.number(got[field], expected, field)
        for arm, values in by_arm.items():
            for m, v in values.items():
                if m.endswith("MinusStay"):
                    k = m[:-9]
                    ref = {"endN": "stayN", "endW": "stayW", "cycleSuccess": "staySuccess"}[k]
                    compare_ci(v, units(arm, k), units(arm, ref))
                else:
                    test.number(v, fsum(units(arm, m))/n, (step, arm, m))
        for name, group in report["differences"][step].items():
            a, b = name.split("-")
            for m, v in group.items():
                compare_ci(v, units(a, m), units(b, m))
    return {"block": plan["block"], "directionalRows": len(rows),
            "compared": test.count, "maxAbsDifference": test.largest}
