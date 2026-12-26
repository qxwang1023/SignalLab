# Selective sender recall at deployment

## Question and scope

An eight-target game with four symbols can communicate at most four targets perfectly on a single use. Some trained sender rows might stay uncertain because they rarely earn a reward. Could the sender safely restore its own old favorite only on these rows? This is selective recall using local memory. It does not change learning or use an old partner's identity, messages, feedback or policy at deployment. It cannot turn a 50% channel into an eight-target perfect code.

## Rule and budgets

A sender privately stores its old top symbol for every target, ties to the first index. This requires 8 log2(K) packed bits in these power-of-two channels. With the trained sender projected to probabilities, replace a row with a deterministic choice of that stored favorite exactly when the row's largest probability is strictly below a common threshold. The receiver is unmodified. Use the same deployed policy with old and new partners. Compare the learned policy before that operation, after it, and a negative control applying the identical mask but choosing the stored symbol plus one modulo K. Training success is identical for those three evaluations. No additional interaction, gradient or feedback is used for this readout. Report how many of eight rows were restored, plus how many changed their top action.

Pretraining uses 15,000 trials per team. Adapt AB and BA separately for 5,000 trials using one shared input stream per direction across the three training conditions UL10, N10 and Keep65, with the same code and parameters as 049. The policy prior to recall, all hits and all random states are saved at 0, 500, 2,000 and 5,000. The deployment decision is evaluated only at 5,000.

## Development, frozen before selection

Reuse only the 24 already open pairs in study 060 to screen 21 combinations, without counting them as additional pairs or changing 060. Cross UL10, N10 and Keep65 with cutoffs 0.45, 0.55, 0.65, 0.75, 0.85, 0.90 and 0.95. Require mean N within 0.5 percentage points of both N10 and the same learner before recall, a gain in W over N10 of at least 1.5 pp, and no additional low directions or any-low pairs against N10. Rank eligible choices by higher W, higher N, fewer restored rows, then earlier grid position. Lock a single winner and all scores before collecting fresh pairs. If nothing qualifies, report a descriptive UL10 readout at 0.75 with no confirmatory claim. Retain every failure.

## Independent evidence

|Study|Pairs|Team A start|K|Noise|Interpretation|
|---|---:|---:|---:|---:|---|
|067|120|410001|4|0|Primary|
|068|40|420001|4|0.20|Noisy transfer, 40% ceiling|
|069|40|430001|8|0|Specificity check, no retuning|

Team B adds 2,000. Increase seeds by ten per pair. Check all team seeds, directional seeds and initialized streams including those of the time-hidden studies before training. Never pool regimes. Use the underlying v0.8 design for direction, chance, and role definitions. Average the direction-level lesser score W within each pair before making paired contrasts with two-sided 95% t intervals. Test all four lower limits jointly in 067. Require N above −1 pp and W above +2 pp versus N10, and N above −0.5 pp and W above +2 pp against the underlying learner before recall. If those learners coincide, keep the stricter N condition. Count W ≤ 12.5% directions, pairs with either direction low, and pairs with mean W low. Require none of those counts to increase against N10 to recommend switching. The rotated mapping, other two learners, 068 and 069 are diagnostics. A statistically useful average with increased rare losses requires a separate warning.

Check every readout and contrast independently and retrain every held-out sample against its receipt. Stop on a root stop request between complete pairs, any discrepancy, or 12 MB of new raw archived files in 067–069. These tests do not alter the earlier 046–066 decisions.
