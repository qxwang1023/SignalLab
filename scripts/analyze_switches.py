"""Report two-hop results and equal-budget returns without mixing their endpoints."""
from __future__ import annotations

from collections import defaultdict
from statistics import mean

from analyze_bilateral import interval, score, unpack
from bilateral_design import DIRS
from bilateral_io import load
import signallab_py as lab


def acc(s, r):
    return lab.compute_analytical_accuracy(s, r, 0.0)


def at(series, index=-1):
    return unpack(series[index]["logits"], 8)


def chain_points(original, direction, run):
    s1, r1 = at(run["first"])
    a, b = direction
    previous = score(s1, r1, original[b][0], original[a][1], 0.0, run["first"][-1]["hits"], 5000)
    cs, cr = original["C"]
    for point in run["second"]:
        s2, r2 = unpack(point["logits"], 8)
        if direction == "AB":
            earliest, recent, fresh = acc(s2, original["A"][1]), acc(s2, r1), acc(cs, r2)
        else:
            earliest, recent, fresh = acc(original["A"][0], r2), acc(s1, r2), acc(s2, cr)
        yield point["ep"], dict(N1=previous["N"], W1=previous["W"], N2=acc(s2, r2),
                                originalA=earliest, previousB=recent, freshC=fresh,
                                Wrecent=min(recent, fresh), Wearliest=min(earliest, fresh),
                                Wall=min(earliest, recent, fresh),
                                cumulative=(run["first"][-1]["hits"]+point["hits"])/(5000+point["ep"]))


def cycles_points(original, direction, run):
    a, b = direction
    s0, r0 = original[b][0], original[a][1]
    active = at(run["first"])
    hits = stay_hits = run["first"][-1]["hits"]
    def measure(s, r):
        return acc(s, r), min(acc(s, r0), acc(s0, r))
    for number, cycle in enumerate(run["cycles"], 1):
        new_before, old_before = measure(*active)
        visited = [measure(at(cycle["returnS"], j)[0], at(cycle["returnR"], j)[1]) for j in range(3)]
        active = at(cycle["new"])
        end_n, end_w = measure(*active)
        control_n, control_w = measure(*at(cycle["stayNew"]))
        played = [cycle[k][-1]["hits"] for k in ("returnS", "returnR", "new")]
        played_stay = [cycle[k][-1]["hits"] for k in ("stayS", "stayR", "stayNew")]
        hits += sum(played)
        stay_hits += sum(played_stay)
        yield number, dict(newBefore=new_before, oldBefore=old_before,
                           oldReady=visited[0][1], old200=visited[1][1], old1000=visited[2][1],
                           newAfterVisit=visited[2][0], newReady=acc(*at(cycle["new"], 0)),
                           new200=acc(*at(cycle["new"], 1)), endN=end_n, endW=end_w,
                           stayN=control_n, stayW=control_w, cycleSuccess=sum(played)/4000,
                           staySuccess=sum(played_stay)/4000, minSegment=min(played[0]/1000, played[1]/1000, played[2]/2000),
                           cumulative=hits/(5000+number*4000), stayCumulative=stay_hits/(5000+number*4000))


def analyze(plan, folder):
    data = load(folder, plan)
    is_chain = plan["block"] == "053"
    measure = chain_points if is_chain else cycles_points
    table, group = [], defaultdict(lambda: defaultdict(list))
    for row in data["records"]:
        original = {label: unpack(raw, 8) for label, raw in row["originals"].items()}
        for direction in DIRS:
            for name in plan["arms"]:
                for t, values in measure(original, direction, row["directions"][direction][name]):
                    table.append(dict(i=row["i"], direction=direction, arm=name, time=t, **row["seeds"], **values))
                    group[t][name].append(values)
    out = {"block": plan["block"], "n": plan["n"], "arms": plan["arms"], "steps": {}, "differences": {}}
    comparisons = [plan["details"]["primary"], *plan["details"]["secondary"]]
    for t, arms in group.items():
        unit, averages = {}, {}
        for name, values in arms.items():
            unit[name] = {k: [(x[k]+y[k])/2 for x, y in zip(values[::2], values[1::2])] for k in values[0]}
            averages[name] = {k: mean(v) for k, v in unit[name].items()}
            if not is_chain:
                for x, y in [("endN", "stayN"), ("endW", "stayW"), ("cycleSuccess", "staySuccess")]:
                    averages[name][x+"MinusStay"] = interval([a-b for a,b in zip(unit[name][x], unit[name][y])])
        out["steps"][str(t)] = averages
        out["differences"][str(t)] = {
            f"{c}-{r}": {m: interval([x-y for x, y in zip(unit[c][m], unit[r][m])]) for m in unit[c]}
            for c, r in comparisons}
    return out, table
