# Unannounced returns after learning two codes

This prospective follow-up responds to the visible-identity result in study 054. It cannot change any 046–061 decision. All effects in 062–066 refer to **realized interactions using two frozen banks of greedy actions** after a common 5,000-trial adaptation, distinct from a one-shot soft policy score or fresh learning with a stranger. It is a closed, two-context task.

## Conditions and boundaries

Use fresh K=8 samples. Each team learns for 15,000 trials with its own partner. Swap twice in isolation, AB and BA. The active roles use Ease16 for 5,000 trials. Store each active role's preferred actions at the end of pretraining and adaptation. At test time the two active players either work together (new) or each returns to their own original frozen stochastic partner (old). The role that stayed behind has only its original policy. No gradient updates occur at test time. At each local tick each active role plays once. A new tick therefore costs one joint interaction and an old tick costs two separate interactions. Every method sees the same schedule, target draws, channel draws and frozen-partner uniforms within the same direction. Noise replaces a signal with a uniformly chosen different signal. A wrong signal can still result in success.

There are 12 alternating segments with an independently randomized first context. Lengths are independent discrete uniforms on 64 through 192 local ticks in the main task, or 8 through 24 in the stress test. The agent observes neither boundaries, elapsed time, which environment it is in, the partner’s selected bank, a role's training seed, the partner's private information nor the number of simultaneous interactions. It knows its own two banks, role and decision rule. Its input is its local target (sender) or received symbol (receiver) and a success bit after each action. Both active roles change context together. They can synchronize through the shared reward when together. This assumption does not cover independently arriving strangers.

## Predeclared samples

|Study|Pairs|Noise|Lengths|Purpose|
|---|---:|---:|---|---|
|062|24 + 24|0 then 0.2|64–192|Select once across both development halves|
|063|80|0|64–192|Primary validation|
|064|80|0.2|64–192|Noise replication|
|065|40|0|8–24|Short-visit stress|
|066|40|0.2|8–24|Short noisy visits|

Use team A seeds starting at 300001, 310001, 320001, 330001 and 340001 respectively. Increase by ten per pair. Team B adds 2,000. Reserve and check team seeds, directional seeds, training states and test streams against the earlier studies and recorded pilot seeds. Keep every failure. Do not pool validation and stress samples.

## Decisions and controls

Current and Original choose one fixed bank throughout. Known reads the true context before every action (positive control with additional information). Toggle reverses its bank after every loss. All feedback methods start on the current bank. Only Known gets a context bit. Both banks require 48 packed bits per active agent, 8 indices of 3 bits per bank. Controllers add one bank bit and an optional small local evidence counter. Constants and the current local input are excluded. A single bank takes 24 bits.

The registered candidate grid compares consecutive misses to a bounded counter (increment on failure, decrement on success, floor at zero), with and without counting only inputs where the two stored choices differ. After hitting the threshold the controller toggles its bank and resets the counter to zero. A few candidates have different thresholds for the two roles or active banks. The full grid and order are part of the registration. No externally timed probe or random tie-breaking is used.

For eligibility in 062, require both development halves to improve overall hit rate by at least 10 percentage points relative to Current. The mean of the per-direction minimum of all three contexts must be within 8 points of Known on clean trials and within 15 points on noisy trials. Rank eligible candidates by the smaller of their two mean overall differences against Known, then by the sum of those differences, then smaller maximum stored bits and then registration order. If no method qualifies, select Toggle for descriptive follow-ups only. Save the ranking and one winner before opening any other study. Confirmations always retain all four controls. 

## Units, thresholds and limits

Each direction has separate hit rates for N (active pair), S and R (each active role with its own frozen partner), W = min(S,R), floor = min(N,S,R), and total = all successes / all actual interactions. Count the first eight ticks of each segment after a change, excluding the initial segment, using the same interaction weighting. Report first-tick and remaining-tick performance separately. The observed fraction of time using the identity-matched bank is a diagnostic. Two banks can choose identical actions. Count false toggles per 100 local role decisions when the selected bank was correct and the next tick stays in the same segment. Count their events over all adjacent within-segment role decisions. The remaining-tick rate uses ticks after the eighth in segments following a change.

Average AB and BA within each pair before forming paired differences. Use two-sided 95% t intervals on independent pairs. For 063 require the unrounded lower limits on overall success versus Current and W versus Current each to exceed +10 percentage points. Against Known the lower limits for N, W and overall success must each exceed −5 points. Test all five conditions together. For 064 use the same thresholds except that the three margins versus Known are −8 points. Report the difference versus Toggle separately. 065 and 066 are descriptive only. No post hoc expansion or relaxed criteria. In particular a high steady-state rate does not establish immediate memory on the first interaction.

## Audit

Store both sets of learned logits, expert policies, random stream labels, ordered segments and a packed per-tick trace. The low nibble comes first. Within a nibble bits 0 and 1 record the selected sender and receiver bank (one means new), bits 2 and 3 their binary rewards. A fresh interpreter must replay the schedule, choices, channel and rewards from the saved policies and fixed seeds. Compare every nibble and recompute paired results independently. Check a fresh training rerun against each receipt. Use single-process, resumable rows with a root stop marker. Cap the additional run data at 22 MB, and exit on a validation or resource failure. Dates document local sequencing only.
