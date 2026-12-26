"""A local estimate of how quickly to switch banks after feedback.

Training outcomes are common to both active agents. Only old and new favorite
actions, the bit obtained from those outcomes, and local interactions reach the
adaptive controller. The surrounding trial function owns the hidden schedule.
"""
from __future__ import annotations

import base64
from bisect import bisect_right

from bilateral_design import DIRS, stream
from bilateral_io import encode
from bilateral_methods import Method, adapt
from return_trials import banks, inputs, schedule, trial
from run_bilateral import record_point
import signallab_py as lab
from study_archive import digest


class Tracker:
    """52 bits for the fixed logic, with eight additional bits for the monitor."""
    def __init__(self, codes, fast):
        self.codes=tuple(tuple(row) for row in codes)
        self.fast=fast
        self.bank=1
        self.streak=0
        self.count=0
        self.errors=0

    def choose(self, x):
        return self.codes[self.bank][x]

    def feedback(self, x, hit):
        agreement=self.codes[0][x]==self.codes[1][x]
        if self.fast:
            if not hit:
                self.bank^=1
        elif not agreement:
            self.streak=0 if hit else self.streak+1
            if self.streak==3:
                self.bank^=1
                self.streak=0
        if agreement:
            self.count+=1
            self.errors=min(4,self.errors+int(not hit))
            if self.count==32:
                mode=self.errors<4
                if mode!=self.fast:
                    self.streak=0
                self.fast=mode
                self.count=0
                self.errors=0


def tracked_sequence(codes, frozen, tape, fast):
    sender=Tracker(codes[0],fast)
    receiver=Tracker(codes[1],fast)
    result=bytearray((len(tape)+1)//2)
    for j,(together,goal,separate,u,v,left_noise,right_noise) in enumerate(tape):
        sent=sender.choose(goal)
        channel=(sent+left_noise)%8
        if together:
            observed=channel
            left=right=(receiver.choose(observed)==goal)
        else:
            original_symbol=min(7,bisect_right(frozen[0][separate],u))
            observed=(original_symbol+right_noise)%8
            left=(min(7,bisect_right(frozen[1][channel],v))==goal)
            right=(receiver.choose(observed)==separate)
        event=sender.bank+2*receiver.bank+4*left+8*right
        result[j//2]|=event<<(4*(j%2))
        sender.feedback(goal,left)
        receiver.feedback(observed,right)
    return base64.b64encode(result).decode("ascii")


def window_fast(previous, final):
    delta=final["hits"]-previous["hits"]
    if not 0<=delta<=1000:
        raise ValueError("Invalid final training window")
    return delta>=900


def simulate(plan, i):
    entry=plan["samples"][i]
    seeds=entry["teams"]
    cfg={**plan["config"],"noiseP":entry["noiseP"]}
    teams={}
    originals={}
    for team,seed in seeds.items():
        state=lab.create_pair_state(seed,team,cfg)
        lab.train_pair_to_episodes(state,15000,cfg)
        originals[team]=encode(state["sender"]["logits"],state["receiver"]["logits"])
        teams[team]=state
    directions={}
    for d in DIRS:
        logs=[]
        adapt(teams[d[0]]["sender"],teams[d[1]]["receiver"],*stream(seeds,d),cfg,
              Method(**plan["adaptation"]),[0,4000,5000],lambda s,h:logs.append(record_point(s,h)))
        previous,final=logs[-2:]
        fast=window_fast(previous,final)
        codes,frozen=banks(originals,d,final)
        branches={}
        for key,case in plan["cases"].items():
            if case["train"]!=entry["noiseP"]:
                continue
            segments=schedule(seeds,d,case["lengths"])
            tape=list(inputs(seeds,d,case["test"],segments))
            traces={a:trial(rule,codes,frozen,tape) for a,rule in plan["controls"].items()}
            traces["Cal1"]=trial(plan["controls"]["Toggle" if fast else "Conflict3"],codes,frozen,tape)
            traces["Track"]=tracked_sequence(codes,frozen,tape,fast)
            branches[key]={"schedule":segments,"traces":traces}
        directions[d]={"previous":previous,"final":final,"fast":fast,"branches":branches}
    for team,state in teams.items():
        if originals[team]!=encode(state["sender"]["logits"],state["receiver"]["logits"]):
            raise ValueError("Active adaptation changed an original team")
    row={"i":i,**entry,"originals":originals,"directions":directions}
    row["sha256"]=digest(row)
    return row
