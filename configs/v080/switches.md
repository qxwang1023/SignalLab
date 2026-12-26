# Two-hop and revisit designs

The two follow-up studies are descriptive tests on disjoint new samples. Their outcomes do not change the registered 049 decision. Lower and upper limits are 95% t intervals of the 40 within-pair or within-triple differences after averaging both directions. All policies used solely for evaluation remain frozen. No clock or random stream includes the method's name.

## 053 · Which partnership survives a second change?

Pretrain A, B and C for 15,000 interactions each. First pair A with B in both directions for 5,000 interactions. Keep A's live sender for AC and A's live receiver for CA, then train with fresh C for 5,000 more. Compare P10Keep to P10N10 on the exact same P10 states. Report new performance N2, A's immediate cooperation with its first teammate, A's cooperation with the teammate it just left in B, and C's cooperation with its original counterpart. Compute Wrecent against B and C, Wearliest against A's original and C, and Wall across all three before averaging directions. The predeclared primary contrast is Wrecent at the second 5,000 endpoint. Check Wall and N2 before describing any broader effect.

The P8Match control rescales the fresh role to the experienced role's centered norm before halving both. It reads a partner scalar and is separately labeled. P8 uses the same first and second training streams. P10, N10 and Keep65 repeated on both hops give end-to-end context.

## 054 · Can partners switch back and forth?

After 5,000 episodes together, branch each method to three cycles. Each cycle spends 1,000 interactions on sender-only updates with the original frozen receiver and 1,000 on receiver-only updates with the original frozen sender. Reunite the two current policies and train both for 2,000 more interactions. The matched stay branch keeps the current partnership throughout with exactly the same role schedule, resets, training streams and budgets. Each branch uses 17,000 interactions in total, including the initial 5,000. After that initial stage there are 9,000 interactions updating each role, equivalent to 360 mini-batch updates per role. Evaluation consumes no training draws.

P10, N10 and Keep65 reapply their own intervention at each change. Plain, OnlyNew and Recall share the initial Keep65 trajectory. Plain continues without intervention. OnlyNew reapplies Keep65 only on reuniting the new pair. Recall uses partner identity and restores a high-confidence template from two sets of the agent's own top actions, at a theoretical packed cost of 48 bits per agent for K=8.

Compare the third cycle's immediate W before switching, W immediately after intervention, W at 200 and 1,000 old-partner interactions, N before and after the switch to the new partner, N at 200 and 2,000 new interactions, the weakest segment's reward rate and cumulative realized reward. The main contrast is Keep65 minus Plain. Score the switch branch against its own stay control. A good readout after training measures relearning. A good readout after explicit loading measures restoration. Only the unmodified incoming policies measure immediate retention.
