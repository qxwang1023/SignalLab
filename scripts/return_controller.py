"""Local feedback controllers for the unannounced-return task.

An active role receives one local input and the outcome of its own action.
The environment never passes the other player's observation or context ID here.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Rule:
    # Thresholds per role, in the order old bank, current bank.
    sender: tuple = (1, 1)
    receiver: tuple = (1, 1)
    skip_equal: bool = False
    consecutive: bool = True

    def __post_init__(self):
        for pair in (self.sender, self.receiver):
            if len(pair) != 2 or any(type(v) is not int or not 1 <= v <= 8 for v in pair):
                raise ValueError("Invalid patience")
        if not all(type(v) is bool for v in (self.skip_equal, self.consecutive)):
            raise ValueError("Invalid rule")

    def packed(self):
        return [48 + 1 + (max(pair)-1).bit_length() for pair in (self.sender, self.receiver)]

    def snapshot(self):
        return {**asdict(self), "sender":list(self.sender), "receiver":list(self.receiver),
                "bits":self.packed()}


class Player:
    __slots__ = ("banks", "threshold", "skip_equal", "consecutive", "counter", "bank")

    def __init__(self, banks, rule, role):
        if role not in ("sender", "receiver") or len(banks) != 2 or any(
                len(code) != 8 or any(type(x) is not int or not 0 <= x < 8 for x in code) for code in banks):
            raise ValueError("Invalid role or local code")
        self.banks = tuple(map(tuple, banks))
        self.threshold = tuple(rule[role])
        self.skip_equal = rule["skip_equal"]
        self.consecutive = rule["consecutive"]
        self.bank = 1
        self.counter = 0

    def act(self, local_input):
        return self.banks[self.bank][local_input]

    def observe(self, local_input, hit):
        if self.skip_equal and self.banks[0][local_input] == self.banks[1][local_input]:
            return
        if hit:
            self.counter = 0 if self.consecutive else max(0, self.counter-1)
        else:
            self.counter += 1
            if self.counter == self.threshold[self.bank]:
                self.counter = 0
                self.bank ^= 1


def controls():
    return {"Current":{"fixed":1,"bits":[24,24]}, "Original":{"fixed":0,"bits":[24,24]},
            "Known":{"identity":True,"bits":[48,48]}, "Toggle":Rule().snapshot()}


def grid():
    result = {}
    for count in (2,3,4):
        t = (count,count)
        result[f"Miss{count}"] = Rule(t,t)
        result[f"Conflict{count}"] = Rule(t,t,True)
        result[f"Vote{count}"] = Rule(t,t,True,False)
        result[f"AllVote{count}"] = Rule(t,t,False,False)
    for a,b in ((2,3),(3,2),(3,4),(4,3)):
        result[f"Roles{a}{b}"] = Rule((a,a),(b,b),True,False)
        result[f"Banks{a}{b}"] = Rule((a,b),(a,b),True,False)
    return {k:rule.snapshot() for k,rule in result.items()}
