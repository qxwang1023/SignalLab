"""Public role schedule, private reward tables. No evaluator or peer state in LocalPlayer."""
from __future__ import annotations

import base64
from dataclasses import dataclass, field

from bilateral_design import initial_state, stream
from bilateral_io import encode, validate_path
from run_bilateral import standard_run
import signallab_py as slp

N = 8


def repair(x):
    """Keep first occurrences and fill surplus rows in ascending unused order."""
    available = sorted(set(range(N)).difference(x))
    assigned, values = set(), []
    for v in x:
        if v in assigned:
            v = available.pop(0)
        assigned.add(v)
        values.append(v)
    return tuple(values)


def invert(x):
    return tuple(x.index(i) for i in range(N))


def agreed_map(sender, decoder, rule):
    """Local deterministic rule for two *estimates*. It never searches a score table of solutions."""
    if rule == "sender":
        return sender
    other = invert(decoder)
    order = []
    pending = set(range(N))
    while pending:
        idx = min(pending)
        ring = []
        while idx in pending:
            pending.remove(idx)
            ring.append(idx)
            idx = sender.index(other[idx])
        if len(ring) > 1:
            order.append(ring)
    if rule == "whole":
        picks = {t for group in order[::2] for t in group}
    elif rule == "split":
        disputed = [x for group in order for x in group]
        picks = set(disputed[:len(disputed)//2])
    else:
        raise ValueError("Invalid coordination rule")
    # Reserve the second party's prefix. Among the other assignments at
    # most one position conflicts with the prefix at the cut of a cycle.
    out = [other[i] if i in picks else sender[i] for i in range(N)]
    missing = sorted(set(range(N)) - set(out))
    if missing:
        used = {out[i] for i in picks}
        for i in range(N):
            if i not in picks and out[i] in used:
                out[i] = missing[0]
                break
    if len(set(out)) != N:
        raise RuntimeError("Invalid local convention")
    return tuple(out)


@dataclass
class LocalPlayer:
    role: str
    original: tuple
    counters: list = field(default_factory=lambda: [[0]*N for _ in range(N)])

    def action(self, row):
        return max(((row+i) % N for i in range(N)), key=self.counters[row].__getitem__)

    def learn(self, row, choice, reward):
        self.counters[row][choice] += 2 if reward else -1

    def guess(self):
        return tuple(self.action(row) for row in range(N))

    def result(self, rule):
        # A successful guess estimates the inverse of the peer's function.
        # A sender probes symbol by target, a receiver probes target by symbol.
        belief = invert(repair(self.guess()))
        if self.role == "sender":
            return agreed_map(self.original, belief, rule)
        return invert(agreed_map(belief, self.original, rule))

    def unresolved(self):
        return sum(max(row) <= 0 for row in self.counters)


def template(actions, gap):
    return [[float(gap) if col == v else 0.0 for col in range(N)] for v in actions]


def run_series(plan, sender, receiver, seeds, d, name):
    spec = plan["details"]["players"].get(name)
    if spec is None:
        return {"series": standard_run(plan, sender, receiver, seeds, d, name)}
    if plan["config"]["K"] != N:
        raise ValueError("Scheduled probes assume eight symbols")
    length, rule = spec["length"], spec["rule"]
    s = LocalPlayer("sender", repair(tuple(slp.argmax(row) for row in sender["logits"])))
    r = LocalPlayer("receiver", repair(tuple(slp.argmax(row) for row in receiver["logits"])))
    seed, tag = stream(seeds, d)
    cfg = dict(plan["config"], lr=10.0)
    state = slp.create_readapt_state(sender, receiver, seed, tag, rng_tag=tag)
    rng = state["trainRng"]
    hits, records = 0, []
    trace = bytearray()
    for t in range(length * 2):
        send_first = t < length
        if t in plan["steps"]:
            sx = s.original if send_first else s.guess()
            rx = r.guess() if send_first else r.original
            records.append(dict(ep=t, hits=hits, rng=rng.state, logits=encode(template(sx, 1000), template(rx, 1000))))
        # Environment only. Both actors consume their usual action uniform even
        # though this phase uses deterministic actions. No extra symbol is sent.
        goal = rng.next_int(N)
        rng.next_float()
        symbol = s.original[goal] if send_first else s.action(goal)
        delivered = slp.apply_channel_noise(symbol, N, cfg["noiseP"], rng)
        rng.next_float()
        choice = r.action(delivered) if send_first else r.original[delivered]
        reward = int(choice == goal)
        hits += reward
        if send_first:
            r.learn(delivered, choice, reward)
        else:
            s.learn(goal, symbol, reward)
        trace.extend((goal, symbol, delivered, choice))
    sender_code, receiver_code = s.result(rule), r.result(rule)
    proof = {"trace": base64.b64encode(trace).decode("ascii"), "unresolved": [s.unresolved(), r.unresolved()],
             "afterProbe": encode(template(sender_code, 5), template(receiver_code, 5)), "rngAfter": rng.state,
             "hitsAfter": hits}
    state["sender"]["logits"] = template(sender_code, 5)
    state["receiver"]["logits"] = template(receiver_code, 5)
    # The active learner never sees the combined audit log.
    del s, r, trace, sender_code, receiver_code
    for ep in plan["steps"]:
        if ep < 2*length:
            continue
        while state["episodes"] < ep - 2*length:
            slp.train_batch(state, cfg)
            hits += round(state["lastBatchMeanReward"] * cfg["batchSize"])
        records.append(dict(ep=ep, hits=hits, rng=rng.state,
                            logits=encode(state["sender"]["logits"], state["receiver"]["logits"])))
    return {"series": records, "probe": proof}


def check_series(run, plan, seeds, d, name):
    spec = plan["details"]["players"].get(name)
    if spec is not None:
        if set(run) != {"series", "probe"}:
            raise ValueError("Missing coordination proof")
        proof = run["probe"]
        if len(base64.b64decode(proof["trace"], validate=True)) != 8 * spec["length"]:
            raise ValueError("Missing or extra probe interaction")
        if len(base64.b64decode(proof["afterProbe"], validate=True)) != 1024:
            raise ValueError("Bad post-probe policy length")
    elif set(run) != {"series"}:
        raise ValueError("Control cannot see probe evidence")
    return validate_path(run["series"], plan["steps"], 8, initial_state(*stream(seeds, d)),
                         plan["config"]["noiseP"] > 0)
