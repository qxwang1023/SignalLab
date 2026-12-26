"""Reconstruct the two private learners and every scheduled action from logged play."""
from __future__ import annotations

from base64 import b64decode
import struct

from bilateral_io import decode
from bilateral_design import stream, initial_state
from verify_bilateral import require

SIZE = 8


def fix(values):
    spare = iter(sorted(set(range(SIZE)) - set(values)))
    return [x if values.index(x) == i else next(spare) for i, x in enumerate(values)]


def inverse(v):
    return [v.index(i) for i in range(SIZE)]


def top(rows):
    return [v.index(max(v)) for v in rows]


def convention(a, decoder, rule):
    if rule == "sender":
        return a[:]
    b = inverse(decoder)
    # Graph of assignments. Edges start at a target and end at the current
    # owner of its preferred receiver symbol. Fixed points require no edits.
    edge = [a.index(x) for x in b]
    cycles, visited = [], set()
    for start in range(SIZE):
        chain = []
        current = start
        while current not in visited:
            visited.add(current)
            chain.append(current)
            current = edge[current]
        if len(chain) >= 2:
            cycles.append(chain)
    output = a[:]
    budget = sum(map(len, cycles))//2
    for number, cycle in enumerate(cycles):
        n = (len(cycle) if number % 2 == 0 else 0) if rule == "whole" else min(len(cycle), budget)
        for idx in cycle[:n]:
            output[idx] = b[idx]
        if 0 < n < len(cycle):
            output[cycle[n]] = a[cycle[0]]
        if rule == "split":
            budget -= n
    return output


class Stream:
    def __init__(self, state):
        self.state = state

    def draw(self):
        self.state = (self.state + 1831565813) % 2**32
        v = self.state
        v = ((v ^ (v >> 15))*(v | 1)) % 2**32
        v ^= (v + (v ^ (v >> 7))*(v | 61)) % 2**32
        return v ^ (v >> 14)

    def episode(self, sent, p):
        target = self.draw() % 8
        self.draw()
        delivered = sent
        if p and self.draw() < p*2**32:
            x = self.draw()
            while x >= (2**32 // 7)*7:
                x = self.draw()
            delivered = (sent + 1 + (x%7)) % 8
        self.draw()
        return target, delivered


def best(scores, row):
    priority = scores[row][row:]+scores[row][:row]
    return (row + priority.index(max(priority))) % SIZE


def verify_trace(row, d, play, settings, p):
    phase = settings["length"]
    rng = Stream(initial_state(*stream(row["seeds"], d)))
    own_a = fix(top(decode(row["originals"][d[0]], 8)[0]))
    own_r = fix(top(decode(row["originals"][d[1]], 8)[1]))
    sender, receiver = [[0]*8 for _ in range(8)], [[0]*8 for _ in range(8)]
    proof = play["probe"]
    records = {v["ep"]: v for v in play["series"]}
    trace = b64decode(proof["trace"], validate=True)
    require(len(trace) == 8*phase, "Wrong play budget")
    hits = 0
    for i, (goal, signal, seen, choice) in enumerate(struct.iter_unpack("4B", trace)):
        if i in records:
            saved = records[i]
            require(saved["rng"] == rng.state and saved["hits"] == hits, "Wrong probe clock")
            observed_s, observed_r = decode(saved["logits"], 8)
            for pos in range(SIZE):
                expect_s = own_a[pos] if i < phase else best(sender, pos)
                expect_r = best(receiver, pos) if i < phase else own_r[pos]
                require(top([observed_s[pos], observed_r[pos]]) == [expect_s, expect_r], "Bad probe policies")
        # The sender cannot condition its action on delivery, receiver choice or reward.
        require(rng.episode(signal, p) == (goal, seen), "Incorrect environment draw")
        expected_send = own_a[goal] if i < phase else best(sender, goal)
        expected_choice = best(receiver, seen) if i < phase else own_r[seen]
        require(signal == expected_send and choice == expected_choice, "Action violates the local information rule")
        reward = int(goal == choice)
        hits += reward
        if i < phase:
            receiver[seen][choice] += 3*reward-1
        else:
            sender[goal][signal] += 3*reward-1
    unresolved = [sum(max(v) <= 0 for v in table) for table in (sender, receiver)]
    require(unresolved == proof["unresolved"] and hits == proof["hitsAfter"]
            and rng.state == proof["rngAfter"], "Inconsistent probe totals")
    def estimate(table):
        return fix([best(table, j) for j in range(SIZE)])
    inferred_a, inferred_r = inverse(estimate(receiver)), inverse(estimate(sender))
    expected_s = convention(own_a, inferred_r, settings["rule"])
    expected_r = inverse(convention(inferred_a, own_r, settings["rule"]))
    actual_s, actual_r = decode(proof["afterProbe"], 8)
    for action, v in zip(expected_s+expected_r, actual_s+actual_r):
        require(v == [5.0*int(j == action) for j in range(SIZE)], "Policy used a nonlocal assignment")
    if 2*phase in records:
        require(records[2*phase]["logits"] == proof["afterProbe"], "Handoff mismatch")
    return {"incomplete": int(any(unresolved)), "wrongEstimate": int(inferred_a != own_a or inferred_r != own_r),
            "disagreement": int(expected_s != inverse(expected_r)), "interactions": 2*phase}


def verify_probes(plan, records):
    stats = {}
    for arm, spec in plan["details"]["players"].items():
        summary = {"directions": 0, "interactions": 0, "incomplete": 0, "wrongEstimate": 0, "disagreement": 0}
        for row in records:
            for d in ("AB", "BA"):
                p = verify_trace(row, d, row["directions"][d][arm], spec, plan["config"]["noiseP"])
                summary["directions"] += 1
                for k, v in p.items():
                    summary[k] += v
        stats[arm] = summary
    return stats
