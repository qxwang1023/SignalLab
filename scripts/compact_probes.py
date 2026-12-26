"""Private, exact cyclic counters for scheduled partner demonstrations."""
from __future__ import annotations

import hashlib

from bilateral_conventions import agreed_map, invert, repair
from bilateral_design import stream
from bilateral_io import decode
from signallab_py import PRNG, apply_channel_noise, argmax, derive_seed


def actions(payload):
    return tuple(tuple(map(argmax, matrix)) for matrix in decode(payload, 8))


class CompactPlayer:
    """One packed integer contains all eight rows of persistent probe state.

    A row is [credit, current action, original action], from high to low
    bits. Only the current action can beat the next untried action. The
    discarded common score offset never affects the next choice.
    """
    __slots__ = ("sender", "width", "state")

    def __init__(self, sender, own_actions, length):
        self.sender = sender
        self.width = 6 + (2*length).bit_length()
        self.state = sum((v | (i << 3)) << (self.width*i)
                         for i,v in enumerate(repair(own_actions)))

    def own(self, i):
        return (self.state >> (self.width*i)) & 7

    def action(self, i):
        return (self.state >> (self.width*i + 3)) & 7

    def learn(self, i, hit):
        pos = self.width*i + 3
        mask = (1 << (self.width-3))-1
        value = (self.state >> pos) & mask
        if hit:
            value += 16
        elif value >= 8:
            value -= 8
        else:
            value = (value+1) % 8
        if value > mask:
            raise OverflowError("More updates than allowed for this probe schedule")
        self.state = (self.state & ~(mask << pos)) | (value << pos)

    def packed(self):
        return self.state.to_bytes(self.width, "little").hex()

    def estimate(self):
        return invert(repair(tuple(self.action(i) for i in range(8))))

    def settle(self):
        own = tuple(self.own(i) for i in range(8))
        if self.sender:
            return agreed_map(own, self.estimate(), "split")
        return invert(agreed_map(self.estimate(), own, "split"))


def play(seeds, direction, old_s, old_r, p, length, *, full_horizon=True):
    """The environment owns the random stream and audit log, never a player."""
    if not 1 <= length <= 800:
        raise ValueError("Invalid probe length")
    s = CompactPlayer(True, old_s, length)
    r = CompactPlayer(False, old_r, length)
    rng = PRNG(derive_seed(*stream(seeds, direction)))
    trace = bytearray()
    hits = 0
    for t in range(2*length):
        goal = rng.next_int(8)
        rng.next_float()
        sent = s.own(goal) if t < length else s.action(goal)
        seen = apply_channel_noise(sent, 8, p, rng)
        rng.next_float()
        chosen = r.action(seen) if t < length else r.own(seen)
        hit = int(chosen == goal)
        if t < length:
            r.learn(seen, hit)
        else:
            s.learn(goal, hit)
        hits += hit
        trace.extend((goal, sent, seen, chosen))
    a, b = s.settle(), r.settle()
    proof = dict(packed=[s.packed(), r.packed()], actions=[list(a), list(b)],
                 hitsProbe=hits, stateProbe=rng.state, traceProbe=hashlib.sha256(trace).hexdigest())
    if not full_horizon:
        return proof, (s.estimate(), r.estimate())
    del s, r
    mid = hits
    for t in range(2*length, 5000):
        goal = rng.next_int(8)
        rng.next_float()
        sent = a[goal]
        seen = apply_channel_noise(sent, 8, p, rng)
        rng.next_float()
        chosen = b[seen]
        hits += int(chosen == goal)
        trace.extend((goal, sent, seen, chosen))
        if t == 1599:
            mid = hits
    return dict(proof, hits1600=mid, hits=hits, state=rng.state, trace=hashlib.sha256(trace).hexdigest())
