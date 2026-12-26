# 071 · Deployment after scheduled probes

This independent follow-up was motivated by 056 and 057. In particular, 056 had no pair with a strict gain in both sampled N and W for Split800 versus Keep65, even though both reached 100% new-team accuracy with top choices. The existing all-greedy W also changes both original teammates. Here they always keep the original randomized policies.

## Lock before collection

Use 160 previously unused pairs at K = 8. The first 80 have a clean channel throughout and the other 80 have 20% channel noise throughout. No optional extension. Pretrain each team for 15,000 interactions. Train each swap direction separately for 5,000 interactions. Use the same task, channel and sampling inputs by direction for every method. Random draws for deterministic actions are consumed without use. Save the original tables, both final policies, realized hits, random states and both probe handoffs. Store one shared probe trace per direction after asserting exact equality between the two scheduled methods.

Use the settings of 056. The scheduled methods each spend 800 steps demonstrating per side, followed by 3,400 steps of adaptation. Split800 divides conflicting cycles. Whole keeps entire cycles together. Each uses its own 64 signed 16-bit counters and eight old actions, 1,048 additional packed bits per role. Probe timing and the assignment rule are agreed beforehand. Ease16, Keep65 and N10 do not have that probe schedule. Private counters are not copied across roles. No learner sees the policies or identities of its partners.

## Endpoint

All readouts use the same saved endpoint. The sampled readout keeps both active distributions. The sender-only and receiver-only readouts use the first maximum for that role. The both-top readout uses the first maximum of each active row. An active role follows the same rule on return, with no further adaptation. The original teammate in each return keeps its unmodified sampled policy. Use the same noisy channel for all three expectations. W is min(S, R) before averaging the two directions of a pair. Training success is the original realized hits divided by 5,000, including every probe. Deployment does not change the training history.

## Decisions

The independent unit is one seed pair. Compute two-sided paired 95% t intervals separately within each 80-pair cohort. Do not pool the two cohorts, change the sample size or exclude unsuccessful outcomes. The following claims each require all their conditions across both cohorts. Thresholds are in percentage points and apply strictly to the unrounded lower limit. Keep both decisions even on failure.

1. **Across methods.** Compare Split800 with Ease16, both using the both-top readout. In each cohort the N lower limit must exceed −1, the W lower limit +2 and the training-success lower limit +10. Additionally require no increase in any of the three low counts in either cohort for a recommendation.
2. **Readout only.** Compare both-top with sampled within Split800. In each cohort the N lower limit must exceed +1 and the W lower limit −1. Again require no increase in all three low counts for a recommendation.

Report each risk separately. Count directions with W ≤ 12.5%, pairs with any such direction and pairs with mean W ≤ 12.5%. The counts describe observed risk only. Keep comparisons with Whole, N10 and Keep65, changes to one role, per-pair overlap and all other contrasts descriptive. The three-count rule checks absolute counts on matched samples, without a population tail guarantee. Do not present the longer probe schedule as free or the same-budget result as evidence for purely spontaneous coordination.

## Verification

Check against available historical seeds and random-state identities before registration. Require identical final random states across arms and re-run every row from seeds before sealing. Independently reconstruct both local probe choices and all analytical scores, including channel noise, original teammates and the order of averaging. Record separate row digests before resuming and bind the final receipt to all input, program and output identities. A second browser implementation may display or inspect the held-out analysis, with no role in the decision.
