"""Unannounced partner task. Only the evaluator sees the hidden schedule."""
from __future__ import annotations

import base64
from itertools import accumulate
from bisect import bisect_right

from bilateral_design import DIRS, stream
from bilateral_io import decode, encode
from bilateral_methods import Method, adapt
from return_controller import Player
from run_bilateral import record_point
import signallab_py as lab
from study_archive import digest


def stream_id(seeds, direction, name):
    return stream(seeds, direction)[0], f"unannounced-{direction}-{name}"


def rng(seeds, d, name):
    return lab.PRNG(lab.derive_seed(*stream_id(seeds, d, name)))


def schedule(seeds, d, lengths):
    g = rng(seeds, d, "schedule")
    first = g.next_int(2)
    lo,hi = lengths
    return [[first ^ (i % 2), lo + g.next_int(hi-lo+1)] for i in range(12)]


def inputs(seeds, d, prob, segments):
    """Eight independent draws (plus rejection draws if needed) per tick, also drawn for inactive branches."""
    gen = rng(seeds, d, "task")
    for current, n in segments:
        for _ in range(n):
            goal = gen.next_int(8)
            goal_r = gen.next_int(8)
            send = gen.next_float()
            reply = gen.next_float()
            a = gen.next_float() < prob
            offset = gen.next_int(7) + 1
            b = gen.next_float() < prob
            offset_r = gen.next_int(7) + 1
            yield current,goal,goal_r,send,reply,offset if a else 0,offset_r if b else 0


def banks(old, direction, trained):
    first = decode(old[direction[0]], 8)
    second = decode(old[direction[1]], 8)
    new = decode(trained["logits"], 8)
    def favorite(matrix):
        return tuple(map(lab.argmax, matrix))
    codes = ((favorite(first[0]), favorite(new[0])), (favorite(second[1]), favorite(new[1])))
    def cdf(matrix):
        return tuple(tuple(accumulate(p)) for p in lab.softmax_matrix(matrix))
    return codes, (cdf(second[0]), cdf(first[1]))


def trial(rule, codes, frozen, tape):
    # The fixed and ID controls are external branches. All candidate choices
    # are made in Player with no access to this function's local variables.
    adaptive = "sender" in rule
    if adaptive:
        s, r = (Player(codes[0], rule, "sender"), Player(codes[1], rule, "receiver"))
    trace = bytearray((len(tape)+1)//2)
    for i, (current, goal, goal_r, u, v, noise, noise_r) in enumerate(tape):
        if adaptive:
            left, right = s.bank, r.bank
            symbol = s.act(goal)
        else:
            left = right = current if rule.get("identity") else rule["fixed"]
            symbol = codes[0][left][goal]
        channel = (symbol + noise) % 8
        if current:
            received = channel
        else:
            frozen_symbol = min(7, bisect_right(frozen[0][goal_r], u))
            received = (frozen_symbol + noise_r) % 8
        guess = r.act(received) if adaptive else codes[1][right][received]
        if current:
            hit_s = hit_r = (guess == goal)
        else:
            hit_s = min(7, bisect_right(frozen[1][channel], v)) == goal
            hit_r = guess == goal_r
        trace[i//2] |= (left | right << 1 | hit_s << 2 | hit_r << 3) << (4*(i%2))
        if adaptive:
            s.observe(goal, hit_s)
            r.observe(received, hit_r)
    return base64.b64encode(trace).decode("ascii")


def run_pair(plan, i):
    entry = plan["samples"][i]
    seeds, noise = entry["teams"], entry["noiseP"]
    config = {**plan["config"],"noiseP":noise}
    original, teams, directions = {}, {}, {}
    for t, seed in seeds.items():
        pair = lab.create_pair_state(seed, t, config)
        lab.train_pair_to_episodes(pair, 15000, config)
        original[t] = encode(pair["sender"]["logits"], pair["receiver"]["logits"])
        teams[t] = pair
    for d in DIRS:
        saved = []
        adapt(teams[d[0]]["sender"], teams[d[1]]["receiver"], *stream(seeds, d), config,
              Method(**plan["adaptation"]), [0,5000], lambda s,h: saved.append(record_point(s,h)))
        codes, frozen = banks(original, d, saved[-1])
        segments = schedule(seeds, d, plan["lengths"])
        tape = list(inputs(seeds, d, noise, segments))
        traces = {name:trial(spec, codes, frozen, tape) for name,spec in plan["methods"].items()}
        directions[d] = {"final":saved[-1], "schedule":segments, "traces":traces}
    for t, team in teams.items():
        if encode(team["sender"]["logits"], team["receiver"]["logits"]) != original[t]:
            raise RuntimeError("Original team changed")
    row = {"i":i, **entry, "originals":original,"directions":directions}
    row["sha256"] = digest(row)
    return row
