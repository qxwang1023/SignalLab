"""Matched two-hop and repeated-switch trajectories for studies 053 and 054."""
from __future__ import annotations

from copy import deepcopy

import signallab_py as slp
from bilateral_design import initial_state, stream
from bilateral_io import validate_path
from bilateral_methods import Method, adapt, after_update, initialize, norm
from run_bilateral import record_point

FIRST = [0, 50, 200, 500, 1000, 2000, 3000, 5000]
HOP = FIRST
RETURN = [0, 200, 1000]
BACK = [0, 200, 2000]


def check_series(run, plan, seeds, direction):
    def check(points, epochs, phase):
        return validate_path(points, epochs, 8, initial_state(*stream(seeds, direction, phase)), False)
    all_states = [check(run["first"], FIRST, "swap")]
    if plan["block"] == "053":
        if set(run) != {"first", "second"}:
            raise ValueError("Incomplete chain")
        all_states.append(check(run["second"], HOP, "hop2"))
    else:
        if set(run) != {"first", "cycles"} or len(run["cycles"]) != 3:
            raise ValueError("Expected three cycles")
        for i, cycle in enumerate(run["cycles"], 1):
            if set(cycle) != {"returnS", "returnR", "new", "stayS", "stayR", "stayNew"}:
                raise ValueError("Missing phase")
            for key, phase in [("returnS", "S"), ("returnR", "R"), ("new", "new"),
                               ("stayS", "S"), ("stayR", "R"), ("stayNew", "new")]:
                all_states.append(check(cycle[key], BACK if phase == "new" else RETURN, f"cycle{i}-{phase}"))
    return all_states


def chain(first, c, plan, seeds, d, method, style):
    # Direction AB keeps sender A active. Direction BA keeps receiver A.
    sender = first["sender"] if d == "AB" else c["sender"]
    receiver = c["receiver"] if d == "AB" else first["receiver"]
    if style == "cross_norm":
        # Privileged historical control. Only this mode reads a partner scalar.
        fresh, veteran = (receiver, sender) if d == "AB" else (sender, receiver)
        scaled = deepcopy(fresh)
        ratio = norm(veteran["logits"]) / norm(fresh["logits"])
        for row in scaled["logits"]:
            row[:] = [v * ratio for v in row]
        if d == "AB":
            receiver = scaled
        else:
            sender = scaled
    points = []
    adapt(sender, receiver, *stream(seeds, d, "hop2"), plan["config"], method, HOP,
          lambda p, count: points.append(record_point(p, count)))
    return points


def favorites(policy):
    return [slp.argmax(row) for row in policy["logits"]]


def restore(policy, codes):
    for row, code in zip(policy["logits"], codes):
        row[:] = [8.0 if i == code else 0.0 for i in range(len(row))]


def branch(sender, receiver, seed, tag, cfg, steps, *, learn_s=True, learn_r=True,
           reset=None, remember=None):
    state = slp.create_readapt_state(sender, receiver, seed, tag, rng_tag=tag)
    learners = [state[key] for key, active in (("sender", learn_s), ("receiver", learn_r)) if active]
    memories = []
    for policy in learners:
        if remember is not None:
            restore(policy, remember[policy["role"]])
        elif reset:
            memories.append(initialize(policy, reset))
    hits, points = 0, []
    for ep in steps:
        while state["episodes"] < ep:
            slp.train_batch_selective_instrumented(state, cfg, update_sender=learn_s, update_receiver=learn_r)
            if reset:
                for policy, local in zip(learners, memories):
                    after_update(policy, reset, local, state["episodes"])
            hits += round(cfg["batchSize"] * state["lastBatchMeanReward"])
        points.append(record_point(state, hits))
    if not learn_s and state["sender"]["logits"] != sender["logits"]:
        raise ValueError("Frozen sender drifted")
    if not learn_r and state["receiver"]["logits"] != receiver["logits"]:
        raise ValueError("Frozen receiver drifted")
    return state, points


def repeated(first, teams, plan, seeds, d, method, style):
    old_sender, old_receiver = teams[d[1]]["sender"], teams[d[0]]["receiver"]
    remembered_old = remembered_new = None
    if style == "recall":
        # At each switch each party uses only its own earlier preferred actions.
        remembered_old = {"sender": favorites(teams[d[0]]["sender"]),
                          "receiver": favorites(teams[d[1]]["receiver"])}
        remembered_new = {k: favorites(first[k]) for k in ("sender", "receiver")}
    reset = method if style == "reapply" else None
    new_reset = method if style in ("reapply", "onlyNew") else None
    cfg = dict(plan["config"], lr=method.lr)
    active, stay = first, first
    cycles = []
    for i in range(1, 4):
        seed_s = stream(seeds, d, f"cycle{i}-S")
        seed_r = stream(seeds, d, f"cycle{i}-R")
        seed_n = stream(seeds, d, f"cycle{i}-new")
        s, ps = branch(active["sender"], old_receiver, *seed_s, cfg, RETURN,
                       learn_r=False, reset=reset, remember=remembered_old)
        r, pr = branch(old_sender, active["receiver"], *seed_r, cfg, RETURN,
                       learn_s=False, reset=reset, remember=remembered_old)
        active, pn = branch(s["sender"], r["receiver"], *seed_n, cfg, BACK,
                            reset=new_reset, remember=remembered_new)
        # Same three clocks, random streams, interactions AND active updates.
        # Keep the current new partner throughout this counterfactual branch.
        stay, cs = branch(stay["sender"], stay["receiver"], *seed_s, cfg, RETURN, learn_r=False)
        stay, cr = branch(stay["sender"], stay["receiver"], *seed_r, cfg, RETURN, learn_s=False)
        stay, cn = branch(stay["sender"], stay["receiver"], *seed_n, cfg, BACK)
        cycles.append(dict(returnS=ps, returnR=pr, new=pn, stayS=cs, stayR=cr, stayNew=cn))
    return cycles


def run_series(plan, teams, seeds, direction, name):
    config = plan["details"]["modes"][name]
    first = []
    original = Method(**config["first"])
    method = Method(**plan["methods"][name])
    start = adapt(teams[direction[0]]["sender"], teams[direction[1]]["receiver"],
                  *stream(seeds, direction), plan["config"], original, FIRST,
                  lambda p, hits: first.append(record_point(p, hits)))
    if plan["block"] == "053":
        second = chain(start, teams["C"], plan, seeds, direction, method, config["style"])
        return {"first": first, "second": second}
    cycles = repeated(start, teams, plan, seeds, direction, method, config["style"])
    return {"first": first, "cycles": cycles}
