# 072 · How much practice is necessary after a swap?

This follow-up was designed after inspecting 071. In all 320 sampled directions the Split800 top choices immediately after the 1,600 demonstrations were identical to those after another 3,400 updates. This observation motivated the study. The 071 pairs will never count as new data.

## Private state and information

Use the same 8 targets, 8 symbols, symmetric channel, original roles, per-role action order, reward, split assignment and uniform draws as in 071. The schedule is agreed in advance. It is a different information condition from unassisted policy-gradient adaptation. No identity, other role's counters, evaluation or joint history enters the two learners. Ties in a probe start at the input row and proceed cyclically. After demonstrations each role builds its own compromise from its own previously preferred permutation and the inverse of its local guesses.

For each of eight input rows, keep the original action (3 bits), current preferred action (3 bits) and nonnegative credit (ceil(log2(2L+1)) bits). This is a packed persistent state during the probes. Temporary arithmetic, common program, public clock and existing pretraining policy are excluded. The final fixed map alone takes 24 bits. No saturation. In cyclic order, the uncompressed scores have earlier cells at b−1, the selected cell at b+h and later cells at b for some hidden level b. A hit adds 2 to h. A miss subtracts 1 when h is positive. Otherwise advance one cell with zero credit. On wrapping, all scores equal b−1. This preserves the original choices exactly, including ties. It need not preserve the absolute level, which the assignment never uses.

## Screen once, then confirm on new pairs

Freeze this text, the screen implementation and the existing 071 receipt before evaluating candidate lengths. On the 071 development set only, try L = 50, 75, 100, 125, 150, 175, 200, 225, 250, 300, 350, 400, 500, 600, 800 per role. Use the original stream from the beginning for 2L consecutive interactions, with the second role taking over at L. Do not splice two prefixes at their old absolute times. Compare against the archived full probes and their top choices. A length is clean for screening if every direction of both cohorts reconstructs both repaired original codes and the two assigned maps exactly match the 800-step handoff. Choose the smallest listed length for which it and every longer listed length are clean. If none qualifies, keep 800 for a diagnostic study without a shortening claim. Retain every failed length. Verify that compact probes at L = 800 reproduce every archived action and reward. Verify the selected length and both 800-step policies on unseen pairs.

## Frozen comparison

Register one sample of 240 fresh team pairs, 120 clean, 120 with 20% noise throughout. Team pretraining is 15,000 episodes each. Each direction and arm restarts from the same two team policies with the same stream, including draws consumed by deterministic actions. No optional sample enlargement. Each arm has 5,000 real interactions.

- **Full** is 071 Split800 with 800 demonstrations per role, then 3,400 policy-gradient updates in the original batch schedule. At the endpoint both active roles take their top actions. Original partners always sample.
- **Stop800** uses compact probes for 800 demonstrations per role, then immediately acts with its two fixed maps for the remaining interactions. It makes no further updates.
- **Short** uses the selected compact length L per role, then the fixed maps. Include even unsuccessful negotiations. No repair using test outcomes.

Measure actual hits over the entire 5,000 interactions. Also show hits before freezing (different denominators), hits at the common checkpoint 1,600, and all endpoint expectations N, S, R and W with the channel fixed. W is the within-direction minimum before averaging AB and BA. The full baseline's first 1,600 hits and handoff must match Stop800. For every deterministic segment, reconstruct the observation stream and local actions independently with the full 8×8 counters. Bind the complete per-step observation logs by digest and retain the seeds, original matrices, decisions, handoffs and counts. Verify Full by retraining from seeds before sealing. Recompute the scores and tests with another implementation. Mark the 071 selection as exploratory.

## Decision

The primary comparison is Short minus Full. All six one-sided requirements on the unrounded lower limits of two-sided 95% paired t intervals must hold. In each cohort separately, N and W must each exceed −0.5 percentage point and the 5,000-step hit rate must exceed +1 percentage point. Also require L < 800, a clean screen, and no increase in any of the three observed low counts in either cohort for a recommendation. Report directions with W ≤ 12.5%, pairs with at least one such direction, and pairs with mean W ≤ 12.5% separately. Report failures of perfect decoding and disagreement counts even if the average clears its threshold. This does not promise that a rare failure is impossible. No joint guarantee across studies.

Report Stop800 minus Full and Short minus Stop800 as descriptive decompositions only. Compare the first step of fixed operation with the endpoint via actual choice maps, not apparent equality after rounding. Do not equate fewer adaptive interactions with fewer total test trials, or theoretical packed bytes with total program memory.
