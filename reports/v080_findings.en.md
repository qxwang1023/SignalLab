# Do old signals survive a partner swap?

[中文版](v080_findings.md) · [Inspect individual swaps](../partners.html?lang=en) · [Pick an action rule](../partners.html?lang=en#deployment) · [Short schedules](../partners.html?lang=en#compact) · [Replay hidden returns](../returns.html?lang=en) · [Training lab](../index.html)

## Practical choice

With eight targets, eight symbols and no shared probe schedule, **Keep65** is the best-supported reference for retaining both old partnerships. In 120 new pairs, new accuracy rose from 97.42% to 97.76%. The weaker old role improved from 34.31% to 42.62%. Actual success during the first 5,000 trials fell by 1.37 percentage points. If early rewards matter, **Ease16** is a promising choice. It raised training success from 74.61% to 79.92% on another 40 pairs, with about 42.67% for the weaker role at the endpoint.

If both players can follow a common probing schedule, **Split800** reached 45.69% for the weaker role, 97.44% with the new partner and 95.33% during training on 80 independent pairs. It uses private counters and a shared coordination rule. In 071, switching both active roles from sampling to top actions lifted N and W in every pair on average over directions. Comparing methods at the same top-action setting, Split800 raised W by 5.77 points over Ease16 in the clean cohort and by 3.66 under noise. N was at or near capacity for both. Four symbols and repeated revisits require separate decisions.

**If both roles can agree on a demonstration schedule, use the short version from 072.** Freeze after 350 demonstrations per role. Across 240 fresh pairs and 480 directions this produced exactly the same final actions as full training. The weaker returning side averaged 46.76% without noise and 38.29% at 20% noise. Counting every failure, actual success improved by 3.58 and 3.99 percentage points. Almost all of the gain came from switching to fixed actions after demonstrations. Shortening the demonstration phase allowed learning to end earlier and used only 16 packed bytes per role during that phase.

**Use a different method with four signals.** Study 067 validated UL10@90 on 120 new pairs. N was 49.54%, W 30.90%, with 1/240 low directions. This did not transfer to eight signals. When switching between two familiar contexts without an identity cue, past success can guide switching speed. Study 070 found that continuing to monitor feedback helped on long visits when noise changed.

![Paired differences and confidence intervals](charts/v080_partner_tradeoff_en.svg)

## Reading the evidence

Two teams train independently for 15,000 episodes each. AB joins sender A and receiver B. BA reverses the teams. Each direction starts separately from the original policies. Unless noted, outcomes are measured 5,000 trials after the swap. Each episode uses a uniform target, one message and one shared binary reward. Chance is 12.5% for eight targets.

|Measure|Definition|Interpretation|
|---|---|---|
|N|Expected accuracy of the current pair|A high endpoint can follow costly early adaptation|
|S and R|Immediate accuracy of the active sender or receiver with its own frozen original partner|No extra learning or restoration before evaluation|
|M and W|Average both roles for M. Take min(S,R) inside each direction for W|An average can hide a severe loss for one role|
|Training success|Cumulative hits divided by actual interactions, including probes|Captures the path to the endpoint|
|Low outcomes|Count directions with W ≤ 12.5%, pairs with either direction low, and pairs with their two-direction mean low|These counts answer different questions|

Average AB and BA before forming paired differences across independent pairs. Intervals are two-sided 95% paired t intervals. The primary rule requires lower limits strictly above −1 pp for N and +2 pp for W. Also check that none of the three low counts increases. Screening, confirmation, boundary and supplemental contrasts stay separate. Decisions use unrounded values. Rounding can change differences of displayed means by 0.01 pp. Local registrations document sequencing without external timestamp certification.

## What held up from the previous round

The earlier 043 method halves both players' initial policy scores and then holds each player's centered strength fixed for the first 1,000 episodes. We call the rate-10 version **N10**, the rate-10 half-scale control **P10** and the rate-8 half-scale control **P8**. **UL10** updates only the sender. The 043 contrast against P8 changed both rate and norm control. Using P10, the W difference was +3.58 [0.55, 6.61] pp. Its lower limit missed +2.

**046** repeated this comparison on 80 fresh pairs. N10 minus P10 was −0.393 [−0.775, −0.012] pp on N and +4.312 [1.882, 6.742] pp on W. Again the W lower limit missed +2. Low directions dropped from 18/160 to 5/160, with a minimum of 0.20%. Dropping one pair changed the joint decision in 9/80 leave-one-out calculations. All observations remain included.

Two seed pairs in 036 came from an earlier pilot. Removing them changes N and W means by at most 0.746 and 0.667 pp across the reported regimes. Some random stream labels in 039 and 045 included a method name, which complicates attribution. New comparisons align training draws by direction and stage. The historical seed audit is limited to recoverable inputs and stream identifiers.

## Selecting Keep65

- **047** tested 13 candidates and three controls on 24 pairs. Six qualified. ResetBal scored 40.35% on W against 34.44% for N10.
- **048** tested 16 candidates and three controls on 24 new pairs. ResetBal fell to 32.60% against 34.63% for N10. Nine qualified. Keep65 won the second screen at 41.37%. One method and the full ranking were locked before 049.
- **049** used 120 new pairs. Keep65 starts both roles at the same strength, maintains a centered norm of 11 for 1,000 episodes and applies damped column balancing and favorite-action protection for 1,500 episodes. For each player, the guard activates across rows if the average probability of its previous favorites falls below 0.65. Each agent stores just its own eight preferred actions, 24 packed bits. It needs no partner weights or full policy backup.

|049 method|New N|Sender S|Receiver R|Mean M|Weaker W|Training success|Low directions|
|---|---:|---:|---:|---:|---:|---:|---:|
|UL10|98.83%|12.49%|99.43%|55.96%|12.49%|91.72%|135/240|
|P8|96.87%|50.56%|49.69%|50.12%|30.74%|69.34%|22/240|
|P10|97.62%|49.33%|49.92%|49.63%|30.58%|74.45%|20/240|
|N10|97.42%|52.02%|47.18%|49.60%|34.31%|75.15%|5/240|
|Keep65|97.76%|51.81%|51.05%|51.43%|42.62%|73.78%|0/240|

Keep65 minus N10 was **+0.336 [0.003, 0.670]** on N and **+8.315 [6.552, 10.079]** on W in pp, meeting both criteria. W rose on 95 pairs and fell on 25. Both gates held in all 120 leave-one-out checks. A paired bootstrap with 8,192 resamples gave [6.61, 10.03] pp for W. M gained 1.83 pp. By role, S changed by −0.21 [−3.06, 2.65] and R by +3.88 [1.18, 6.58]. Gains across every individual or both role means are unsupported.

The minimum W, 12.64% on displayed pair 120 BA, was only about 0.14 pp above chance. Low directions and any-low pairs both fell from five to zero. Low pair means were zero for both methods. An exact two-sided paired test of the five discordant any-low pairs gives p = 0.0625. The sample cannot rule out rare failures. Greedy play with the new partner fell short of perfection in 5/240 directions.

## Improving early rewards

**058** tested 16 speed variants on 40 pairs. Fourteen qualified. The selected **Ease16** uses Keep65 with rate 16 for 1,500 episodes and rate 10 thereafter, ending favorite protection after 1,250 episodes.

**059** used another 40 pairs. Ease16 scored 98.05% N, 42.67% W and 0/80 low directions. Against Keep65 it gained 5.310 [4.660, 5.959] pp on training success. Differences were +0.042 [−0.287, 0.372] on N and −0.008 [−1.595, 1.579] on W. All six acceleration checks against Keep65 and N10 passed. Superiority on W over Keep65 is unresolved. Compared with the equally accelerated N10Schedule, W was up 7.91 pp while training success was down 1.94 pp.

### When the players can agree on probing

**055** selected a probe length on 24 pairs. Six of seven lengths qualified. Each player demonstrates its old preferences for 800 episodes under Split800, updates private counters using binary feedback, and applies a common conflict rule before training continues. The budget stays at 5,000 interactions. Each player needs 64 signed 16-bit counters and eight preferred actions, 1,048 packed bits or about 131 bytes. The policy snapshot during probes and the actual probing actions are different measurements.

**056** validated the rule on 80 pairs. Split800 reached 97.44% N, 45.69% W, 95.33% training success and 0/160 low directions. Against Keep65 the N difference was −0.582 pp, W +5.563 [4.076, 7.050] and training success about +22.18. With the same probe time, allocating only entire conflict cycles (Whole) gave 29.11% W and 33 low directions. Favoring the sender (Sender) gave 9.99% W and 94 low directions. All three trained at roughly 95.3% success, hiding major differences in how retention was shared.

A separate combinatorial check requires bijective original codes and perfect greedy play by the new pair. In 056 Split800 reached the exact maximum weaker-side greedy accuracy on 154 of 156 eligible directions. The bound does not cover stochastic policies or imperfect new greedy play.

**057** added 20% channel noise on 40 pairs. Split800 scored 76.58% N, 38.66% W and 74.57% training success. Both gates still passed against Keep65. Against Ease16, N changed by −0.906 [−1.171, −0.641] pp, missing the −1 lower limit. Longer probes of 1,200 each reduced N to 75.47%, with W at 38.41%.

## Limits of transfer

|Study and independent sample|Contrast|Finding|
|---|---|---|
|050 · 40 pairs, 15,000 episodes|Keep65 minus N10|N about 99.70% for both. W 42.38% vs 35.86%, +6.52 [3.35, 9.70] pp. Training success still about 0.69 pp lower|
|051 · 40 pairs, 20% noise|Keep65 minus N10|Ceiling 80%. N 77.02%, W 33.89%, W difference +5.695 [3.465, 7.925] pp|
|052 · 40 pairs, four symbols|Keep65 minus N10|Ceiling 50%. N 48.04%, W 24.98%, W down 0.66 pp. Low directions went from zero to four|
|060 · 24 pairs, four symbols|16 new candidates|None qualified. Even K4Own45 at 27.58% W missed the required gain over N10|
|061 · 80 pairs, four symbols|Fallback N10 minus Keep65|W 24.75% vs 24.34%, +0.408 [−1.201, 2.017] pp. Low directions 6 vs 9, any-low pairs 6 vs 9 and low pair means 2 vs 1. Keep N10 as a reference. No clear winner|

**053 · A third team.** On 40 triples with the same initial P10 adaptation, using Keep65 instead of N10 on the second switch brought the weaker of the two recent relationships from 22.10% to 43.68%, +21.58 [18.81, 24.35] pp. The difference favored Keep65 on 39/40 triples. The minimum across three relationships went from 14.45% to 26.68%. New accuracy changed by +0.35 [−0.09, 0.79] pp. Overall training success across both hops fell by 2.56 pp. The earliest relationship remained fragile.

**054 · Repeated returns.** Forty pairs first adapted for 5,000 interactions. In each of three cycles each active role returned to its original teammate for 1,000 interactions. The current pair then reunited for 2,000. Each branch used 17,000 interactions. The stay control used the same per-role updates and training streams. Below are cycle-three results. Plain, Keep65, OnlyNew and Recall had the same initial adaptation.

|Method|W before visit|W after reset|W after practice|Reunion N|Cycle success|Overall success|
|---|---:|---:|---:|---:|---:|---:|
|Plain, no further intervention|44.10%|44.10%|58.17%|97.57%|75.34%|75.22%|
|Keep65 at every change|45.14%|41.67%|73.93%|82.80%|57.46%|62.16%|
|OnlyNew, intervene at reunion|39.24%|39.24%|75.87%|85.83%|63.27%|67.58%|
|Recall, load two preferred-action maps|44.20%|98.92%|98.90%|99.50%|99.40%|92.22%|
|N10 at every change|11.88%|12.26%|28.99%|25.38%|21.32%|45.61%|
|P10 at every change|32.41%|25.49%|92.83%|73.80%|60.65%|64.96%|

Reapplying Keep65 instead of Plain improved practiced return W by 15.76 [12.37, 19.15] pp. Reunion N fell by 14.76 pp, with all 40 pairs declining. Cycle success was 57.46% against 98.64% for its matched stay control. Only the pre-visit reading measures immediate retention. Recall benefits from known identity and two saved maps, 48 packed bits per agent.

## What works with four signals?

**067.** Under a four-signal limit, train only the sender with UL10. After 5,000 adaptation trials, replace a row by its original favorite with certainty if and only if the largest trained probability for that target is below 90%. All other rows retain their full trained probabilities. Both partners see the same deployed policy. The sender needs just its own eight old favorites, 16 packed bits. No additional interaction, partner identity or access to the receiver’s strategy is involved. This readout is **UL10@90**.

Development reused the 24 previously opened pairs in 060. Thirteen of 21 combinations met the selection criteria. UL10@90 and UL10@95 tied on that set. The registered order chose 90%. The independent test used 120 fresh pairs. Rotate replaces the same rows but shifts the stored signal by one modulo the alphabet size.

|067 · 120 new pairs|N|Returning S|Returning R|W|Training hit rate|Low directions|
|---|---:|---:|---:|---:|---:|---:|
|N10|47.95%|29.90%|33.28%|24.82%|40.95%|16/240|
|Keep65|47.97%|32.86%|28.35%|24.84%|39.19%|6/240|
|UL10 before recall|49.54%|12.88%|49.80%|12.88%|47.56%|122/240|
|UL10@90|49.54%|30.90%|49.80%|30.90%|47.56%|1/240|
|Rotate|49.54%|6.73%|49.80%|6.73%|47.56%|214/240|

Against N10, **N gained 1.591 pp [1.516, 1.667] and W gained 6.081 [4.574, 7.589]**. Compared with the same trained UL10 before recall, differences were −0.004 [−0.011, 0.003] in N and +18.018 [16.734, 19.303] in W. All four registered lower limits passed. None of the three low-score counts increased. The additional comparison with Keep65 showed W up 6.055 [4.566, 7.545] and S down 1.96 pp. Improving the weaker role still involves tradeoffs.

Relative to N10, W improved on 86 pairs and declined on 34. Low directions fell from 16 to one, pairs with any low direction from 14 to one, and low pair means from six to zero. The remaining low direction is **pair 86 AB**, seeds 410851 / 412851, W 12.4883%. Compared with UL10 before recall, W improved on every pair. Deployment cannot change past training outcomes.

**Post hoc target analysis.** Out of 1,920 target rows, 960 were never the new receiver’s top guess for any signal. All 958 restored rows fell in that set. No row in the other half was touched. Of those 958, 721 changed their top signal. Remaining rows concentrated probability on the already favored action. The original receiver’s top guess after recall was correct on 465 of the restored rows. Rotating the signal barely changed N but left W at 6.73%. The target split helps interpret this task. Only the sender’s own probabilities were used at decision time.

**068.** With four signals and 20% noise, 40 independent pairs, 40% ceiling, UL10@90 achieved N 39.45%, W 27.73%, and 0/80 low directions. Relative to N10 this was +3.208 [3.016, 3.400] on N and +5.830 [3.736, 7.924] on W. All 320 restored targets were absent from the receiver’s top replies.

**069.** On another 40 pairs with eight signals, only one of 640 targets was absent from the top replies. The rule restored two rows. UL10@90 reached N 98.65%, W 13.76% and 35/80 low directions. Keep65 on these pairs had N 97.75%, W 43.55% and 0/80 low directions. W under UL10@90 trailed N10 by 21.83 pp and was lower in every pair. Both transfer studies are diagnostic. The four-signal result has a clear boundary.

[Try individual targets](../partners.html?lang=en#confidence) · [Design](../configs/v080/selective_recall.md) · [Directions](v080_selective.csv) · [Statistics and target split](v080_selective.json)


## Unannounced returns

**062–066.** After Ease16 adaptation, each active player stores the old and new favorite actions. Both change contexts together, without notice, across 12 alternating visits. Each receives only its own target or symbol and a binary reward. No learning updates, clock or identity hint are available. A tick with the new partner is one joint interaction. A return to each player’s own frozen partner counts as two interactions. These are realized test rates excluding the cost of learning both codes. They are distinct from instant policy expectations after training.

**062** used separate clean and noisy development halves of 24 pairs each. Seventeen of 20 candidates qualified. The locked selection was Conflict3. It ignores inputs where the banks agree. For other inputs, a hit clears its counter and three successive misses trigger a switch. Two banks, the current bank and the counter need 51 packed bits per role. First-tick, first-eight and later rates use the 11 changes only. Full rates include the initial segment. Compute rates within direction before averaging both directions within the pair.

|Fresh pairs|Visit length, noise|Overall|First tick|First eight|After eight|N|W|Flip on any miss, overall|Known identity, overall|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|063 · 80|64–192, clean|96.80%|39.72%|57.47%|99.31%|95.96%|96.84%|98.41%|99.69%|
|064 · 80|64–192, 20%|76.40%|32.64%|49.21%|78.17%|75.29%|75.63%|66.19%|79.53%|
|065 · 40|8–24, clean|77.96%|37.71%|58.29%|96.32%|70.07%|80.39%|93.22%|99.65%|
|066 · 40|8–24, 20%|63.07%|34.15%|50.14%|75.09%|57.50%|62.65%|64.27%|79.04%|

Both long-visit studies cleared all five locally registered tests. Compared with Current, overall success rose 28.84 [27.80, 29.89] pp in 063 and 21.66 [20.67, 22.65] pp in 064. Corresponding gains in W were 53.92 [52.21, 55.63] and 42.04 [40.05, 44.03] pp. Lower limits on total and W differences from Current exceeded +10 pp. Lower limits on total, N and W differences from Known exceeded −5 pp when clean and −8 pp with noise. The high overall rates hide a large first-tick cost.

In 064, Toggle mistakenly left a correct bank 17.64 times per 100 adjacent within-segment role actions, against 0.33 for Conflict3. Requiring three informative misses filtered noise but delayed the switch. Toggle had the higher observed overall rate on both short-visit stress tests. These two stress studies were descriptive. The task covers two familiar contexts with synchronized changes. It gives no direct evidence for strangers or independent arrivals.

[Inspect every tick and the first eight rates](../returns.html?lang=en) · [Design](../configs/v080/returns.md) · [Directional records](v080_returns.csv) · [Intervals and decisions](v080_returns.json)

## How long should a player wait?

**070.** A separately locked follow-up to the speed tradeoff in 063–065 used 80 fresh pairs. Forty trained without noise and 40 at 20% noise. Every pair restarted from the same adapted policies in four tests spanning long and short visits and two test noise levels. Each row below has 40 pairs. Conditions sharing training noise reuse the same pairs. The total remains 80.

- **Cal1** remembers whether at least 900 of the last 1,000 adaptation trials succeeded. If so, use Toggle. Otherwise, use Conflict3. Maximum test state is 52 packed bits per player, plus a temporary 10-bit counter during calibration. All 80 clean-trained directions chose the fast rule and all 80 noisy-trained directions chose the slow rule.
- **Track** starts the same way. Each player counts outcomes on inputs where both of its own banks choose the same action. Every 32 such observations, use slow mode for four or more misses and fast mode otherwise. The maximum is 60 bits per player. A partner’s mistakes can be mistaken for noise.

|Long visits of 64–192 ticks|Cal1 overall|Track overall|Track minus Cal1, pp and 95% CI|Track N|Track W|
|---|---:|---:|---:|---:|---:|
|Train 0% → test 0%|98.79%|98.90%|+0.111 [0.011, 0.212]|99.11%|98.59%|
|Train 0% → test 20%|66.60%|75.78%|+9.183 [8.654, 9.712]|74.13%|75.60%|
|Train 20% → test 0%|96.15%|97.47%|+1.323 [0.995, 1.650]|98.46%|95.24%|
|Train 20% → test 20%|76.26%|75.48%|−0.775 [−0.878, −0.672]|74.92%|74.01%|

**Stable conditions.** Cal1 passed nine joint criteria. In clean visits, overall success exceeded Conflict3 by 1.76 pp and first-eight success by 29.48 pp. In noisy visits it exceeded Toggle by 10.35 pp overall. In these samples Cal1 exactly reproduced the respective specialized controls Toggle and Conflict3, hence the zero differences against those references.

**Changes in noise.** Track passed all four long-visit criteria. Stable conditions allowed a lower bound above −1 pp. With persistent noise it did lose about 0.78 pp. When noise rose from zero to 20%, Track’s overall advantage came with a first-eight cost of 13.36 pp. Fixed Conflict3 reached 76.82% in that branch versus 75.78% for Track.

**Short visits.** For visits lasting 8–24 ticks with noise at test, Conflict2 reached 67.33% and 67.24% versus 64.10% and 63.46% for Track. When noise disappeared, Toggle reached 92.20% and Track 83.41%. Thirty-two observations take time to collect. These are descriptive checks only. This experiment used two noise rates and a single change between training and testing. Other environments remain open.

[Explore the noise settings and intervals](../returns.html?lang=en#calibration) · [Registered design](../configs/v080/calibration.md) · [Raw traces](../runs/070/results.json)

## How many individual pairs improved on both measures?

Rows compare the first method with the second. Compute W within a direction and average AB and BA for each pair. All rows use 5,000 episodes except 050 at 15,000. The numbers are counts of pairs. Columns four and five show two overlapping subsets of column three. The last column allows a loss of less than 1 pp in N and requires more than 2 pp of improvement in W in that pair. This descriptive count is separate from the confidence-limit tests of the mean. Values within 0.000001 pp of a cutoff count as equal.

|Study and methods|Pairs|N and W up|Of these, S and R also up|Of these, training also up|W up, N down|W down|N change > −1, W change > +2 pp|
|---|---:|---:|---:|---:|---:|---:|---:|
|046 · N10 − P10|80|27|4|20|28|25|37|
|049 · Keep65 − N10|120|59|11|29|36|25|81|
|050 · Keep65 − N10|40|20|2|5|9|11|21|
|051 · Keep65 − N10|40|19|2|10|13|8|26|
|056 · Split800 − Keep65|80|0|0|0|53|27|47|
|059 · Ease16 − Keep65|40|16|2|16|6|18|7|
|067 · UL10@90 − N10|120|86|66|86|0|34|72|
|068 · UL10@90 − N10|40|32|23|32|0|8|27|
|069 · UL10@90 − Keep65|40|0|0|0|0|40|0|

In 049, 95 pairs improved W, **59 of 120** improved both N and W, and 11 of those improved both returning roles as well. The other 36 W gains came with lower N. In 056, W rose substantially on average, but no pair improved both measures. In 067 with four signals, **86 of 120** pairs gained on both measures and 66 of those gained on both S and R too. Each row uses its own sample. These counts do not rank methods across different conditions.

[Inspect the cases under the pair chart](../partners.html?lang=en#examples) · [Full-precision recount](../scripts/joint_outcomes.py) · [Four-signal and transfer data](v080_selective.csv)

## 071 · Should trained players keep sampling?

In 056, Split800 and Keep65 both achieved perfect N with top actions. The old top-action evaluation also changed the original teammates. Study 071 used **160 fresh pairs** split into two independent cohorts of 80, with zero or 20% noise throughout. Each method trained once per pair and direction. Four readouts then used that same endpoint. The original partners always sampled. The detailed table also covers one-sided changes to action selection.

Each test required success in both cohorts. The first compared Split800 with Ease16, both using top actions. The unrounded paired lower limits had to exceed −1 pp for N, +2 pp for W and +10 pp for training success. The second compared both top actions with both sampling on the same Split800 endpoint, requiring lower limits above +1 pp for N and −1 pp for W. A recommendation also required no increase in any of three low counts. The last column uses top actions for both active players.

|Noise|Method|N sampled|N top|W sampled|W top|Training hits|Low directions, top|
|---|---|---:|---:|---:|---:|---:|---:|
|0%|Split800|97.44%|100.00%|46.64%|47.19%|95.28%|0/160|
|0%|Ease16|98.22%|100.00%|41.23%|41.42%|79.52%|1/160|
|0%|Keep65|97.72%|99.69%|42.29%|42.50%|74.22%|1/160|
|0%|N10|97.78%|99.84%|33.85%|34.01%|75.83%|14/160|
|0%|Whole|97.44%|100.00%|30.79%|31.06%|95.27%|29/160|
|20%|Split800|76.43%|80.00%|38.77%|39.55%|74.57%|0/160|
|20%|Ease16|77.52%|79.94%|35.56%|35.88%|60.25%|0/160|
|20%|Keep65|77.06%|79.88%|35.04%|35.29%|55.68%|2/160|
|20%|N10|76.68%|79.76%|29.52%|29.75%|55.92%|11/160|
|20%|Whole|76.41%|80.00%|29.93%|30.41%|74.57%|24/160|

**Change only action selection.** Switching both active roles from sampling to top actions on the same Split800 endpoint raised N by **2.56** [2.49, 2.63] and W by **0.55** [0.51, 0.59] pp without noise. Under noise the gains were **3.57** [3.47, 3.66] and **0.77** [0.70, 0.85] pp. All four conditions passed. Training histories were identical. Averaging the two directions, **80/80 pairs** in each cohort improved N and W, and both S and R. There was one exception among the 320 individual directions. Clean pair 46 BA dropped from 37.585% to 37.431% on W. Pair averages can hide a loss in one direction.

**Change the training method while both take top actions.** For Split800 versus Ease16 without noise, N was 100% for both, W rose by **5.77** [4.61, 6.93] pp and training success rose by **15.77** [15.12, 16.41] pp. At 20% noise, the changes in N, W and training success were **+0.06** [−0.06, 0.18], **+3.66** [2.45, 4.88] and **+14.32** [13.61, 15.03] pp. All six conditions passed. Count low directions, pairs with at least one low direction and low pair means, in that order. Under clean conditions Ease16 recorded 1, 1, 0 and Split800 recorded 0, 0, 0. Under noise all six counts were zero. The lowest Split800 W was 37.40% and 22.12% respectively. Rare losses remain possible.

Compared with Ease16 using the same top-action rule, **64/80 and 50/80** pairs retained or improved N while increasing W. Another 16 and 22 lost W. No pair in either cohort strictly increased both N and W. N was already close to its ceiling. Without noise, sender return S fell from 51.94% to 48.21%, while receiver return R rose from 49.53% to 54.51%. A better weaker-role score need not help both roles.

**Why split cycles?** Whole and Split800 shared 512,000 demonstration inputs and achieved similar training success. Allocating each conflict cycle as a unit lowered W by 16.13 and 9.14 pp and left 29 and 24 low directions. Both methods require an agreed schedule and allocation rule. The 6,400 evaluations come from 160 pairs, two directions, five methods and four readouts.

### How much retention is possible at maximum new accuracy?

These are post-hoc diagnostics. With probability p the channel substitutes a uniformly chosen different signal. For fixed policies and clean accuracy x, the expected accuracy is `(1−p)x + p(1−x)/7`. Targets are uniform and receiver rows sum to one, so the seven wrong deliveries contribute 1−x in total. For p below 7/8 the transformation preserves rankings, including for W. Changing only evaluation noise from zero to 20% on the clean Split800 cohort projects N from 100% to 80% and W from 47.19% to **39.26%**. The separate noisy-training cohort scored 39.55% on W. Its different seeds prevent attributing the difference to training alone.

Reaching 100% or 80% on N requires a one-to-one code for these eight targets and eight signals. An evaluator with both original policies can maximize W over all such codes. The page checks all 40,320 possibilities. A second algorithm merges subproblems by unused symbols. Both agreed across all 320 directions and five methods. The 13 method-direction cases below maximum N are reported separately without a gap.

- Split800 attained maximum N in both cohorts. Without noise the average W bound was **47.66%**, the observed mean was **47.19%**, and 154/160 directions were within 1 pp. Under noise the corresponding values were **40.12%**, **39.55%** and 152/160.
- There were large exceptions. Clean pair 58 AB was 12.47 pp short. Noisy pair 98 AB scored 22.12% against a possible 41.33%, a **19.21** pp gap. Inspect individual cases in the page. Actual learners do not have the policy information used by the evaluator.

[Inspect action selection, noise and per-direction bounds](../partners.html?lang=en#deployment) · [Registered design](../configs/v080/deployment.md) · [Direction data](v080_deployment.csv) · [Independent bound](../scripts/deployment_limits.py)

## 072 · Can learning stop at 700 interactions?

In all 320 directions of 071 the top actions immediately after demonstrations were the same as after 3,400 further training interactions. That observation led to a screen on those same pairs. Try 15 lengths from 50 to 800 trials per role, starting each time from the beginning and moving the handoff accordingly. With 200 demonstrations per role the clean group recovered the original conventions but the noisy group still made 15 estimation errors in 160 directions. At 300 per role one noisy direction remained wrong. The shortest schedule with correct estimates and the same allocation as 800, across both cohorts and every longer listed length, used **350 trials per role**. These are development observations only.

The fresh test used 240 pairs, 120 per noise setting. **Full** runs the original Split800, with 800 demonstrations per side followed by 3,400 interactions with stochastic training. **Stop800** freezes the top actions immediately after those demonstrations. **Short** freezes after 350 trials per role. The fixed policies keep playing. Every schedule runs for 5,000 interactions and pays for every probe failure. Both active players use top actions at the endpoint and original partners keep sampling.

For Short minus Full, each cohort must have paired lower limits above −0.5 pp for both N and W and above +1 pp for actual success over 5,000 trials. The recommendation also requires a shorter schedule, a clean screen and no increase in any of the three low counts. A low direction means W ≤ 12.5%.

|Noise|Schedule|Adaptive trials|Probe bytes per role|First 1,600|Overall|New N|Old W|N below ceiling|Low directions|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|0%|Full|5,000|131|96.51%|95.31%|100.00%|46.76%|0/240|0/240|
|0%|Stop800|1,600|17|96.51%|98.88%|100.00%|46.76%|0/240|0/240|
|0%|Short|700|16|96.51%|98.88%|100.00%|46.76%|0/240|0/240|
|20%|Full|5,000|131|75.61%|74.64%|80.00%|38.29%|0/240|0/240|
|20%|Stop800|1,600|17|75.61%|78.61%|80.00%|38.29%|0/240|0/240|
|20%|Short|700|16|75.69%|78.64%|80.00%|38.29%|0/240|0/240|

**All three criteria passed.** In all 480 directions, the final actions agreed across all three schedules. Both demonstration lengths recovered both repaired original codes. In each cohort the paired Short minus Full differences in N and W and their 95% intervals were **0.00 [0.00, 0.00]** pp. Differences in actual success were **+3.577 [3.557, 3.598]** pp without noise and **+3.991 [3.942, 4.041]** pp at 20% noise. All 120 pairs in each group improved. That amounts to about 179 and 200 extra successes per 5,000 interactions on average.

**Where did the gain come from?** Keep 800 demonstrations per side but switch from stochastic training to fixed actions afterward. That accounts for **3.577** and **3.965** pp of the improvement. Shortening the schedule to 350 per side then left total hits unchanged for every clean pair. In noise the extra difference was only **+0.026 [−0.010, 0.063]** pp, with 65 pairs up, 53 down and two tied. The evidence for an improvement from shortening alone is inconclusive. It does move the last decision from interaction 1,600 to 700. Longer demonstrations include more practiced trials, hence the common 1,600 checkpoint in the table.

**Check the worst returning partner.** All three low counts were zero in every arm. The lowest W was 24.98% in the clean cohort and just **12.77%** in noise, close to chance at 12.50%. Exact agreement on these pairs leaves room for rare errors on new teams. The roles must agree in advance on the schedule, handoff and conflict rule. Changing channels mid-session, fewer symbols or a partner who ignores the schedule require separate tests.

### Why do 16 bytes suffice?

The original rule stores eight scores per row. A hit adds two, a miss subtracts one. Ties use a cyclic order starting at the input row. The same action stays selected until its score falls below the next one. Each row needs only its original favorite (3 bits), current action (3 bits) and credit against consecutive misses (10 bits). A hit adds two credits. A miss consumes one credit if available and advances to the next action otherwise.

At most 350 demonstrations can involve any one row, so 10 bits cover the maximum credit of 700. Eight rows need 128 bits or **16 bytes**. With 800 demonstrations per player, credit needs 11 bits and the total rises to 17 bytes. The original 64 signed 16-bit counters plus 24 bits of favorites took 131 packed bytes. These are persistent bits during the probes. Code, temporary workspace and the common clock are excluded. The final fixed eight-action map fits in three bytes.

A separate implementation with full score tables reconstructed the environment, actions, feedback and handoffs from the seeds across 4,800,000 interactions of the two freeze schedules. Stop800 shared 768,000 probe interactions with Full. Neither the two directions, the repeated environment streams nor the three schedules add independent samples.

[Inspect the schedules and try a counter](../partners.html?lang=en#compact) · [Protocol](../configs/v080/compact.md) · [Screen](../configs/v080/compact.selected.json) · [All directions](v080_compact.csv) · [Confirmation](../runs/072/results.json)

## A follow-up on which symbols to give up

In direction AB of pair 58 in 071, the two conventions disagree along three cycles of lengths 2, 4 and 2. Choosing the first half in order breaks the middle cycle. Taking that cycle alone gives each side exactly four matches. I therefore checked a limited change. Each active player works from its own estimates. If the original compromise misses an even split and a subset of whole cycles achieves it, use the first such subset. Otherwise keep the original assignment.

Assume correctly estimated one-to-one codes and count matches with the original top actions. Among all **40,320** relative permutations, this improves the smaller count by one in **420** cases and leaves it unchanged elsewhere. Every improvement has the cycle pattern 2, 4, 2. The empirical tests allow stochastic original partners and duplicate original choices, beyond the scope of that idealized result.

- **071** changed 3/320 directions. For pair 58, W rose from 37.44% to 49.91% in AB and from 37.46% to 49.89% in BA. With noise, pair 98 AB went from 22.12% to 31.72%, still below the full-information value of 41.33%.
- **072** changed 3/480 directions. Pair 25 went from 37.44% to 49.90% in AB and from 37.48% to 49.91% in BA. Noisy pair 156 AB rose from **12.77% to 22.40%**. Both schedules affected the same three directions. They count once.
- N was unchanged across all 800 directions. Each of the six affected directions gained in W, largely through sender retention. Receiver retention edged down in four directions with a maximum loss of 0.035 pp. Across all 072 directions, W rose just **0.104** pp without noise and **0.040** pp with noise.

This rule was proposed after viewing 071 and after collection had begun in 072. It changes only the evaluated endpoint actions from saved handoffs. There is no separate confirmatory sample or new training success measurement. Keep it as a candidate for rare conflicts. The main tables retain the original assignment.

[Supplement](../configs/v080/balance.md) · [Recompute each change](../scripts/balance_codes.py)

## Checking the evidence

**Browser replay.** On this machine Chrome 159.0.8154.113 started from the saved pre-swap policies. The check covered all 4,480 supported trajectories across 046, 049, 050, 051, 052, 059 and 061. Each trajectory is one method in one direction of one team pair. Eight differed by more than 0.005 pp in at least one checkpoint value of N, S, R, W or training success. Six of those had different cumulative hit counts. The largest discrepancy was [050](../partners.html?study=050&lang=en#examples), pair 15 AB, Keep65 at episode 10,000. The recorded N was 99.30605% and the replay yielded 87.7397%, a gap of 11.5664 pp. The local replay panel can jump to the largest discrepancy that your browser observes.

Recomputing 33 paired contrasts with this replay's endpoints, including both the 5,000 and 15,000 endpoints of 050, changed the mean contrasts by at most 0.00732 pp on N or W and 0.02134 pp on training success. No lower-bound decision for N or W changed. Neither did the decision about increases in any low count. This observation applies to this browser run. To repeat the audit use `python scripts/audit_partner_chrome.py` with local Chrome and the browser test dependencies.

**Counts.** Studies 046–072 have 1,744 new sample records. Study 053 contributes 40 triples, the rest are pairs, for 3,528 team seeds. Rescreening 060 or 071, testing four branches in 070, or applying four readouts in 071 adds no sample units. Neither do the two directions, checkpoints or methods. Some controls can read identity or use a shared schedule. Interpret them under those conditions. Intervals describe the paired comparison in the specified sample. There is no simultaneous coverage adjustment across all 27 blocks. Exploratory contrasts remain exploratory.

**Inputs.** The [core design](../configs/protocol_v080.md) and the subsequent designs were locked separately before their respective samples. Inspect the [049 settings](../configs/v080/049.json), [raw data](../runs/049/results.json), [verification receipt](../configs/v080/049.receipt.json), [core analysis](v080_bilateral.json), [directional rows](v080_directions.csv) and [switching records](v080_switches.csv). The independent interpreter checked 9,964,449 method-specific and branch-specific ticks in 062–066 and 070. Many share identical inputs. This count is distinct from sample size.

**Recomputation.** From the project root, the four builders recompute and compare 14 study outputs. A second interpreter reproduces the return actions and rewards. The selective study reconstructs deployment scores from the saved policies. Documentation tests compare the main bilingual tables and relative links. The normal `python report.py` command verifies the fixed inventory and contents before replacing a complete set of outputs. For an alternate location use `python report.py --out-dir .tmp/check/reports --data-dir .tmp/check/data`.
~~~text
python -S scripts/build_bilateral_release.py --verify
python -S scripts/build_returns.py --verify
python -S scripts/build_selective.py --verify
python -S scripts/build_deployment.py --verify
python -S scripts/joint_outcomes.py
python -S scripts/deployment_limits.py
python -S scripts/balance_codes.py
python -S -m unittest tests/test_partner_docs.py
python -S scripts/verify_historical_hashes.py
~~~

**Training from seeds.** These commands take longer. Use fresh temporary paths for the first two. To resume after interruption, append `--resume` to the corresponding command. The first replays 024–045, allowing only createdAt, startedAt, finishedAt, updatedAt and elapsedSeconds as timing exceptions. The second covers 046–061. The final five commands illustrate 062–066, 067–069, 070, 071 and 072 respectively. Change the numeric argument to replay each remaining block separately. Run them sequentially. A project-root `STOP_REQUESTED` asks for a stop between units.
~~~text
python -S -u scripts/retrain_v070.py --work-dir .tmp/fresh-legacy
python -S -u scripts/replay_bilateral.py --out .tmp/fresh-partners.json
python -S -u scripts/return_studies.py replay 063
python -S -u scripts/selective_studies.py replay 067
python -S -u scripts/calibration_study.py replay
python -S -u scripts/deployment_study.py replay
python -S -u scripts/compact_study.py replay
~~~

Bitwise training agreement depends on the numerical environment. The reference system used Windows and CPython 3.14.6. Small floating-point differences can change future samples. Recomputing scores from stored policies, retraining from seeds and running a browser replay are three distinct checks. Locked records help detect local changes. They do not provide external preregistration or independent replication by another group.
