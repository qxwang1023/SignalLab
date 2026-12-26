# SignalLab · What Secret Code Do Two Agents Invent?

[中文说明 (README.zh-CN.md)](README.zh-CN.md) · [Interactive App (index.html)](index.html) · [Offline Browser Tests](tests/browser-tests.html) · [Changelog](CHANGELOG.md)

**SignalLab** is a zero-dependency, offline-first interactive multi-agent reinforcement learning (MARL) experiment deployable directly to GitHub Pages. Two tabular softmax agents learn to communicate over a discrete symbol channel to identify 1 of 8 textured geometric objects. Visitors can watch teams train from scratch, inspect dynamic codebooks, **swap partners** between two independently trained teams, **re-adapt** a swapped clone while originals remain frozen, and play as the receiver in **"I Guess"** mode.

> **Research Question:** Does learning to communicate accurately with a familiar partner transfer to an unfamiliar partner?
>
> **Scope Boundary:** SignalLab studies **discrete signaling protocol learning** in a finite 8-object referential game. High accuracy reflects arbitrary convention coordination under shared binary reward, and must **not** be interpreted as natural language understanding.

---

## 0.8 · Can both players still work with their old teammates?

[Open the partner studies](partners.html?lang=en) · [Replay hidden switches](returns.html?lang=en) · [Findings and trade-offs](reports/v080_findings.en.md) · [Protocol](configs/protocol_v080.md)

Open either HTML page from disk or choose a situation in the [training lab](index.html?lang=en&guide=072#partner-guide) under **v0.8.0 Partner choices**. Start with 049 and then select 059 to compare final performance with actual hits during learning. Choose a bar to inspect a pair that lost ground, its seeds, directions and the separate roles.

|Use case|Evidence and choice|
|---|---|
|Eight symbols, both old roles matter|In 049, on 120 new pairs Keep65 improved weaker-role retention from 34.31% to 42.62% and new accuracy from 97.42% to 97.76% vs N10. Training success fell by 1.37 pp|
|Early rewards matter|In 059, on another 40 pairs Ease16 gained 5.31 pp in training success vs Keep65 while ending at a similar weaker-role score|
|A shared probe schedule is feasible|On 80 pairs in 056, Split800 scored 45.69% on the weaker role and 95.33% during training. Each role uses about 131 extra packed bytes|
|Finish adapting early|In [072](partners.html?lang=en#compact), freeze after 350 demonstrations each with 16 packed bytes per role. Final actions matched full training for all 240 pairs. Across 5,000 interactions, success rose 3.58 pp without noise and 3.99 pp with 20% noise. Most of the gain came from the freeze.|
|Four symbols|In 067, [UL10@90](partners.html?lang=en#confidence) restored uncertain rows. Versus N10, N rose from 47.95% to 49.54%, W from 24.82% to 30.90%, and low directions fell from 16 to one. The effect did not transfer to eight symbols in 069|
|Repeated visits|Reapplying Keep65 in 054 helps during return practice but harms reunion. Two preference maps help if identity is supplied. With hidden identity [inspect the first eight ticks](returns.html?lang=en#recovery). High totals can hide first-tick costs|
|Two familiar contexts, synchronized changes|In 070, 80 pairs, [Cal1](returns.html?lang=en#calibration) worked on long visits under stable conditions. When noise rose from zero in training to 20% at test, Track increased the long-visit rate from 66.60% to 75.78%. Short visits differed|

**Gains in the same pair.** In 049, Keep65 raised W for 95 of 120 pairs. New accuracy N also rose for 59 of those pairs and declined for 36. In 067, 86 of 120 pairs improved on both measures. Expand the overlap under the pair chart to step through the actual cases. [Compare action choices after training](partners.html?lang=en#deployment) on 160 additional pairs in 071. Original partners keep their usual behavior. Changing only the active Split800 roles to top actions improved both N and W in 80/80 pairs per cohort, averaging the two directions. One individual direction lost W. When Ease16 also took top actions, the N comparison was close to a tie. The scheduled probes were most useful for W and success during training.

Statistical decisions use saved observations. Browser replay starts from the same pre-swap policies. Rounding can alter later sampling, so the page reports local discrepancies separately. Evidence is limited to this eight-target task.

![Offline partner studies](assets/screenshot_v080_partners.png)

<details>
<summary>Hidden switches and mobile views</summary>

![Replaying the two banks and their outcomes](assets/screenshot_v080_returns.png)

<img src="assets/screenshot_v080_mobile.png" alt="Partner studies on mobile" width="320"> <img src="assets/screenshot_v080_returns_mobile.png" alt="Hidden returns on mobile" width="320">

</details>

## Live Screenshots

![SignalLab Swapped Partner Collision](assets/screenshot_lab_swapped.png)

![SignalLab Dynamic Codebook and Cross-Team Symbol Inspector](assets/screenshot_codebook_inspector.png)

![SignalLab Mobile First-Screen Lab Bench 390x844](assets/screenshot_mobile_lab.png)

![SignalLab v0.6.0 Retention and Return Studies](assets/screenshot_v060_retention.png)

![SignalLab v0.7.0 Bilateral Retention and Dual-Gate Confirmation](assets/screenshot_v070_bilateral.png)

![SignalLab v0.7.0 Gradient Bifurcation and Sphere-Norm Confirmation](assets/screenshot_v070_mechanisms.png)

---

## Environment & Optional Dependencies

SignalLab cleanly separates its **zero-dependency offline web experience** from optional CLI research and browser-QA tooling:

| Capability | Requirement | Notes |
|---|---|---|
| **Offline Web Lab & Unit Tests** (`index.html`, `tests/browser-tests.html`) | Any modern browser | **Zero external dependencies.** Works over `file://` (main-thread time-sliced fallback) and `http://`/`https://` (single Web Worker with automatic first-error recovery). |
| **CLI Experiments & Core Tests** (`experiment.py`, `tests/test_core.py`) | Python 3.10+ (stdlib only) | No third-party packages required to run or resume experiments. |
| **Statistical Reports & SVG Charts** (`report.py`) | Python 3.10+ (stdlib only; `scipy` optional) | Built-in exact incomplete-beta 95% Student-t matches `scipy.stats.t` to `5.77e-15`; runs cleanly even under `python -S`. |
| **Automated Real-Browser QA** (`scripts/qa_browser_v070.py`, `scripts/qa_partners.py`, `scripts/qa_returns.py`, `scripts/run_browser_tests.py`) | Local Chrome/Edge + Python `websocket-client` | Drives real Headless Chrome via CDP over both `file://` and temporary `127.0.0.1` HTTP (including exact 2 MiB UTF-8 download/upload round-trip, paused AB/BA readapt capacity-change sync, touch mobile, AXTree, intercepted Worker failure, 5-view v0.7.0 Bilateral & Switching Explorer, and 12 isolated fault-injection meta-checks). |
| **Node.js CLI Wrappers** (`experiment.cjs`, `report.cjs`, `tests/core.test.cjs`) | Optional Node.js 18+ | Validates flags and delegates to the authoritative Python CLI (`SIGNALLAB_PYTHON`); executes standalone JS core tests via `node --test`. |

Run `python scripts/check_env.py` at any time to verify which capabilities are active in your environment.

---

## Reproducibility: Three Distinct Levels

To avoid conflating different guarantees, SignalLab distinguishes three explicit workflows:

1. **Snapshot Loading (Immediate, Exact):** Opening [index.html](index.html) or importing a versioned JSON snapshot loads exact frozen logits and reproduces analytical and greedy accuracy immediately without retraining.
2. **Report generation**  `python report.py` or `node report.cjs` verifies runs, frozen references and study files before writing 46 web, report and chart outputs together. Ordinary reporting reads the verified studies. The four 0.8 rebuild commands below recompute all 14 study files from raw policies and traces.
3. **Retraining From Seeds (Four Explicit Execution Paths):**
   - **Python Reference (`py-ref-v1`, Python 3.14.6, default):** Restores exact canonical floating-point summation order with fast inline integer Mulberry32 PRNG. Full 60-pair retraining in `runs/008` reproduces all **240/240** `AA/BB/AB/BA` values of historical `runs/004` to **`max |diff| = 0.000e+00`** (verified in [reports/q14_verification.json](reports/q14_verification.json)); on reference trace `K=4, pair 17 (1171/2171)`, `AB = 31.5241%`.
   - **Legacy Python (`py-fast-v2`):** Preserves exact arithmetic order of historical read-only `runs/005_full`, `runs/006`, and `runs/007`.
   - **Node.js CLI Wrappers (`experiment.cjs` / `report.cjs`):** Delegate directly to the authoritative Python interpreter (`SIGNALLAB_PYTHON`), producing bit-identical `py-ref-v1` trajectories (`K=4, pair 17` `AB = 31.5241%`) and identical LF-normalized report outputs.
   - **Direct JS Core (`src/core/trainer.js`, `js-core-v1`):** Matches `py-ref-v1` on frozen matrices to **`1.39e-17`** and on short 40-batch traces to **`2.78e-17`**, and preserves macro statistics. Across 600-batch (15,000-episode) trajectories, 1-ULP transcendental differences between C `libm`, Chrome V8, and Node V8 can branch discrete categorical draws: on `K=4, pair 17 (1171/2171)`, `py-ref-v1` yields `AB = 31.5241%`, local Chrome V8 yields `33.7132%`, and direct Node.js `v24.24.0` JS execution yielded `23.2538%` (while noisy 5,000-ep `K=8, p=0.2` agrees to `8.88e-16`). Bit-for-bit long-trajectory reproduction therefore requires matching runtime, engine, and `algoVersion`.

### Quick Commands

```bash
# 1. Check local environment capabilities
python scripts/check_env.py

# 2. Run master acceptance suite (distinguishes PASS / FAIL / NOT_EXECUTED; verifies archive restore across working copy, LF & CRLF)
python scripts/verify_all.py

# 2a. Check version 008 in isolation. Full restore also needs the indexed runs.
python scripts/save_version.py --verify 008
python scripts/verify_version_restore.py 008

# 2b. Retrain 024–045 in a new location under .tmp. Append --resume if interrupted.
python -S -u scripts/retrain_v070.py --work-dir .tmp/fresh-legacy

# 3. Verify archived runs (read-only) vs retrain from scratch into TRULY EMPTY new directories
python scripts/verify_q14_full.py
python scripts/verify_repro_integrity.py
python experiment.py --mode main --config configs/main.json --algo-version py-ref-v1 --run-dir runs/repro_main_new --minutes 10
python experiment.py --mode forgetting --config configs/forgetting.json --algo-version py-ref-v1 --run-dir runs/repro_forgetting_new --minutes 10
python experiment.py --mode forgetting_factorial --config configs/forgetting_factorial.json --algo-version py-ref-v1 --run-dir runs/repro_factorial_new --minutes 10
python experiment.py --mode forgetting_mechanisms --config configs/forgetting_mechanisms.json --algo-version py-ref-v1 --run-dir runs/repro_mechanisms_new --minutes 10

# 4. Run blank-slate diagnostic rebuild, generate all 46 reports/SVGs/offline bundles & run independent verifiers
python scripts/rebuild_diagnostics.py
python -S report.py
python -S scripts/verify_q34_q35_independent.py
python -S scripts/verify_q43_confirmation_independent.py
python -S scripts/verify_q50_block1_independent.py
python -S scripts/verify_q51_block3_independent.py
python -S scripts/verify_q52_block4_independent.py
python -S scripts/verify_q53_boundaries_independent.py
python -S scripts/verify_y13b_confirm_independent.py
python scripts/verify_v070_clean_retrain_spotcheck.py
python scripts/run_y5_external_audit.py

# Recompute 0.8 studies from raw evidence. Full training replay is documented in the findings.
python -S scripts/build_bilateral_release.py --verify
python -S scripts/build_returns.py --verify
python -S scripts/build_selective.py --verify
python -S scripts/build_deployment.py --verify
python -S scripts/joint_outcomes.py
python -S scripts/deployment_limits.py
python -S scripts/balance_codes.py
```

---

## Experiment Mechanics & Exact Formulas

This section describes the training lab defaults. Counters across episodes, strength controls, two preference maps and joint probes apply only in the corresponding extensions.

- **Task World:** 8 equiprobable objects (`2 colors × 4 geometric shapes`). Each color carries a distinct SVG fill texture (Vermilion with diagonal stripes; Teal with dots) for color-vision accessibility.
- **Strict Anti-Leakage:** Sender observes only target class $t \in \{0,\dots,7\}$ and emits 1 discrete symbol $m \in \{0,\dots,K-1\}$ ($K \in \{2, 4, 8\}$). Receiver observes only received symbol $m'$ and 8 candidates in independently shuffled display slots. Episodes are memoryless with shared reward $r \in \{0, 1\}$. Training, evaluation, display shuffling, and "I Guess" use separate deterministic Mulberry32 PRNG streams.
- **Policy & Update:** Independent tabular logits $\Theta_S \in \mathbb{R}^{8 \times K}$ and $\Theta_R \in \mathbb{R}^{K \times 8}$ with numerically stable softmax. Within each batch of $B = 25$ episodes, policies stay frozen while sampling; gradients for both agents are accumulated first and applied simultaneously. Reward baseline $b$ is the sliding mean of the previous 20 batches (initialized to chance $0.125$ before batch 0, never reading the current batch).
- **Locked Anti-Collapse Regularization:** Learning rate $\eta = 8.0$, linearly annealed conditional entropy ($0.15 \to 0$) plus marginal symbol-usage entropy $H(u)$ ($0.25 \to 0$) over the first 8,000 of 15,000 episodes (final 7,000 episodes optimize pure task reward).
- **Exact Analytical Accuracy:** For sender probability matrix $S$ ($8 \times K$), symmetric channel noise matrix $T(p)$ ($K \times K$, with $T_{ii}=1-p$ and $T_{ij}=p/(K-1)$ for $i \neq j$), and receiver matrix $R$ ($K \times 8$):
  $$\text{Acc}_{\text{analytic}} = \frac{1}{8}\,\operatorname{tr}(S T R)$$
  Chance floor is $1/8 = 12.5\%$; single-symbol theoretical upper bound is $\min(K, 8)/8$; at maximal noise $p = (K-1)/K$, $\text{Acc}_{\text{analytic}} = 12.5\%$ identically for all $S, R$.

---

## Key Empirical Results

All metrics below come directly from [reports/summary.json](reports/summary.json) and raw CSVs under [reports/](reports/). Uncertainty is reported as **95% Student-t confidence intervals** computed strictly across independent seed pairs (Experiments 1, 3, and Paired Forgetting Validation) or independent population group-pairs (Experiment 2).

### 1. Partner Swap Across Channel Capacities (`runs/004`, $n = 20$ independent seed pairs per $K$)

![Own Partner and Cross-Team Accuracy by Channel Capacity](reports/charts/swap_gap_by_k.svg)

| Channel $K$ | Bound | Own Partner Mean (95% CI) | Greedy Own | Cross-Team Mean (95% CI) | Cross Range | Swap Drop | Collapsed Teams | MC MAE ($N=4000$) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 25% | **24.90%** ± 0.02% | 25.00% | **11.87%** ± 2.78% | 1.36%–23.72% | 13.02 pp | 0 / 40 | 0.44 pp |
| 4 | 50% | **49.79%** ± 0.01% | 50.00% | **13.91%** ± 4.89% | 0.18%–36.99% | 35.88 pp | 0 / 40 | 0.54 pp |
| 8 | 100% | **98.95%** ± 0.89% | 99.38% | **7.58%** ± 5.12% | 0.05%–37.38% | **91.38 pp** | 2 / 40 | 0.18 pp |

- **Seed Overlap Disclosure:** Hyperparameter ablations (`runs/002`, `003`, `003b`) used completely disjoint validation seeds (`3001/4001..3091/4091`). Experiment 1 (`runs/004`, seeds `1001/2001..1191/2191`) shares its first 2 pairs (`1001/2001`, `1011/2011`) with the Round 1 smoke baseline (`runs/001`, `lr=0.35`). Excluding those 2 overlapping pairs (sensitivity check on the remaining $n=18$ pairs at $K=8$) yields essentially identical results: own-partner mean **`98.89%`** (exact `98.88958%`), cross-team mean **`8.41%`** (exact `8.40870%`).
- **Statistical Precision on Cross-Team Mean:** At $K=8$, the 95% CI for cross-team accuracy across all 20 pairs is **`2.45%–12.70%`**, which includes the `12.5%` chance floor (as expected for random 8-symbol bijections with expected overlap $1/8 = 12.5\%$). Individual pairs span `0.05%` to `37.38%` (`pair 3` aligned 3/8 symbols by chance; `pair 6` & `pair 16` aligned 2/8).
- **Concrete Real Collision Example (Pre-registered Canonical Pair `1001/2001`, $K=8$):** Both teams independently reached >99.5% own-partner accuracy (`AA = 99.56%`, `BB = 99.54%`), yet cross-team accuracy fell to **`0.07%`** (`AB = 0.07%`, `BA = 0.06%`). For `Vermilion · Striped Diamond`, Team B sends `Symbol 8 (M8)` with **99.88%** confidence (own receiver decodes correctly at **99.84%**), while Team A assigned `M8` to `Teal · Dotted Square` (**99.78%**). Under swap `B → A`, Team A picks the wrong object (**99.85%**) and assigns only **0.03%** to the true target.

### 2. Re-Adaptation Speed, Paired Early-Decay Study & 2×2 Factorial Interaction (`runs/004`, `runs/007`, `runs/009`, `runs/010`)

Results from different protocols and sample sizes are reported strictly in **separate tables** below:

#### Table 2a: Experiment 1 Standard Re-Adaptation (`runs/004`, $K=8$, $n=20$, bidirectional AB & BA averaged per pair)

![Swapped Partner Re-Adaptation and From-Scratch Learning at K = 8](reports/charts/readapt_speed.svg)

| Checkpoint Episodes | Swapped Re-Adapt Mean (95% CI) | From-Scratch Control (95% CI) | Difference (Swapped − Scratch) |
|---:|---:|---:|---:|
| 0 | 7.58% ± 5.12% | 12.50% ± 0.00% | −4.92 pp |
| 50 | 7.58% ± 5.12% | 12.60% ± 0.02% | −5.02 pp |
| 200 | 7.66% ± 5.10% | 12.96% ± 0.08% | −5.30 pp |
| 1,000 | 7.90% ± 5.09% | 15.37% ± 1.03% | −7.47 pp |
| 2,000 | 8.43% ± 5.33% | 27.89% ± 5.01% | −19.46 pp |
| 5,000 | **11.70%** ± 4.89% | **94.45%** ± 1.27% | **−82.75 pp** |

#### Table 2b: Historical Exploratory Diagnostic (`runs/007`, $K=8$, $n=10$, AB-only, `py-fast-v2`, method label in RNG seed)

| Checkpoint Episodes | Default Re-Adapt | High-Entropy (`0.80→0`) | Early Local Decay (`×0.96`/batch, first 2k ep) | From-Scratch Reference |
|---:|---:|---:|---:|---:|
| 0 | 7.53% | 7.53% | 7.53% | 12.50% |
| 2,000 | 7.57% | 24.69% | 13.40% | 31.11% |
| 5,000 | 10.12% | 52.43% | 81.98% | 94.37% |
| 10,000 | 30.23% | 95.29% | 99.11% | 99.21% |
| 15,000 | 47.28% | 97.05% | 99.54% | 99.57% |

#### Table 2c: Independent Paired Validation (`runs/009`, $K=8$, $n=20$ fresh non-overlapping pairs `11001..11191 / 12001..12191`, bidirectional AB & BA, shared initial RNG per direction, `py-ref-v1`)

![Paired Cross-Team Re-Adaptation With Early Logit Decay at K = 8](reports/charts/forgetting_paired.svg)

| Checkpoint Episodes | Early Decay `×0.96` First 2k Ep (95% CI) | Standard Re-Adapt (95% CI) | Paired Diff `Decay − Std` (95% CI) | From-Scratch Ref (95% CI) |
|---:|---:|---:|---:|---:|
| 0 | 11.88% ± 4.42% | 11.88% ± 4.42% | 0.00 ± 0.00 pp | 12.50% ± 0.00% |
| 50 | 11.88% ± 4.40% | 11.88% ± 4.42% | +0.00 ± 0.02 pp | 12.58% ± 0.01% |
| 200 | 11.97% ± 4.26% | 11.88% ± 4.42% | +0.09 ± 0.16 pp | 12.81% ± 0.06% |
| 1,000 | 17.56% ± 1.18% | 11.89% ± 4.42% | +5.67 ± 3.37 pp | 16.01% ± 0.93% |
| 2,000 | 14.00% ± 0.47% | 11.92% ± 4.41% | +2.08 ± 4.18 pp | 29.69% ± 3.13% |
| **5,000 (Primary)** | **81.07%** ± 2.63% | **14.86%** ± 4.35% | **+66.21 ± 4.58 pp** (`[+61.64, +70.79]`) | **91.48%** ± 2.41% |
| 10,000 | 98.54% ± 0.76% | 24.98% ± 4.94% | +73.56 ± 5.01 pp | 99.16% ± 0.04% |
| **15,000 (Secondary)** | **99.54%** ± 0.01% | **41.96%** ± 4.92% | **+57.58 ± 4.92 pp** (`[+52.66, +62.50]`) | **99.56%** ± 0.02% |

- **Paired Validation Summary (`runs/009`):** Across all 20 fresh non-overlapping pairs, **20/20** pairs showed positive gain at 5,000 episodes (median `+64.83 pp`, IQR `10.61 pp`, range `+46.52` to `+85.52 pp`, 95% Student-t CI `[+61.64, +70.79] pp`) and **20/20** at 15,000 episodes (median `+53.12 pp`, IQR `18.72 pp`, range `+43.58` to `+74.40 pp`). Because `runs/009` only applied decay to swapped pairs (and did not apply decay to the from-scratch control), we added a dedicated 2×2 factorial experiment (`runs/010`) below to test whether early decay specifically benefits pre-trained swapped pairs and to measure policy entropy and gradient norms directly.

#### Table 2d: Paired 2×2 Factorial Study of Early Logit Decay (`runs/010`, $K=8$, $n=20$ fresh disjoint pairs `13001..13191 / 14001..14191`, AB & BA averaged per pair, all 4 conditions per direction share identical training RNG, `py-ref-v1`)

![Paired 2x2 Factorial Study of Early Logit Decay at K = 8](reports/charts/forgetting_factorial.svg)

| Checkpoint Episodes | Swapped Decay (95% CI) | Swapped Standard (95% CI) | Scratch Decay (95% CI) | Scratch Standard (95% CI) | Swapped Effect (`Dec−Std`) | Scratch Effect (`Dec−Std`) | 2×2 Interaction (`SwEff−ScEff`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 12.50% ± 5.00% | 12.50% ± 5.00% | 12.50% ± 0.00% | 12.50% ± 0.00% | +0.00 ± 0.00 pp | +0.00 ± 0.00 pp | +0.00 ± 0.00 pp |
| 50 | 12.51% ± 4.98% | 12.50% ± 5.00% | 12.58% ± 0.01% | 12.59% ± 0.01% | +0.00 ± 0.02 pp | −0.00 ± 0.00 pp | +0.01 ± 0.02 pp |
| 200 | 12.56% ± 4.80% | 12.50% ± 5.00% | 12.81% ± 0.06% | 12.91% ± 0.07% | +0.06 ± 0.20 pp | −0.10 ± 0.02 pp | +0.16 ± 0.20 pp |
| 1,000 | 17.12% ± 1.29% | 12.51% ± 5.00% | 13.14% ± 0.11% | 16.17% ± 1.06% | +4.61 ± 3.83 pp | −3.02 ± 1.02 pp | +7.63 ± 3.60 pp |
| 2,000 | 13.77% ± 0.31% | 12.53% ± 5.00% | 13.27% ± 0.17% | 32.32% ± 2.44% | +1.23 ± 4.82 pp | −19.05 ± 2.44 pp | +20.28 ± 4.81 pp |
| **5,000 (Primary)** | **79.75%** ± 3.10% | **15.36%** ± 5.15% | **78.75%** ± 3.06% | **92.95%** ± 1.65% | **+64.39 ± 5.67 pp** | **−14.19 ± 3.29 pp** | **+78.58 ± 6.20 pp** (`[+72.38, +84.78]`) |
| 10,000 | 98.77% ± 0.66% | 32.07% ± 4.08% | 98.43% ± 0.90% | 99.18% ± 0.05% | +66.70 ± 4.27 pp | −0.76 ± 0.88 pp | +67.46 ± 4.28 pp |
| **15,000 (Secondary)** | **99.24%** ± 0.65% | **42.42%** ± 4.08% | **98.93%** ± 0.90% | **99.58%** ± 0.02% | **+56.82 ± 4.26 pp** | **−0.65 ± 0.89 pp** | **+57.47 ± 3.89 pp** (`[+53.58, +61.36]`) |

#### Table 2e: Direct Measured State (Instantaneous) & Previous-Interval Batch Means (`runs/010`, $n=20$ independent pairs)

> **Column Clarification:** `‖logits‖₂` and `H(S)` are **instantaneous values** measured at the checkpoint; `‖g_rew‖₂`, `‖g_ent‖₂`, `‖Δ_dec‖₂`, and `‖lr·g‖₂` (reward + entropy gradient step, **excluding** pre-batch decay `Δ_dec`) are **batch means across the preceding interval** `(prev_ep, ep]`. As shown in Section 2f below, early `‖g_rew‖₂ ≈ 0.085–0.088` is dominated (>95%) by conditional Monte Carlo batch sampling noise (`RMS = 0.0875` at uniform init), not pure expected reward gradient signal.

| Checkpoint | Condition | `‖logits‖₂` (inst.) | `H(S)` nats (inst.) | `‖g_rew‖₂` (int. mean) | `‖g_ent‖₂` (int. mean) | `‖Δ_dec‖₂` (int. mean) | `‖lr·g‖₂` (excl. decay) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | Swapped (Std & Decay) | 31.27 | 0.019 | — | — | — | — |
| 0 | Scratch (Std & Decay) | 0.33 | 2.079 | — | — | — | — |
| 50 | Swapped Standard | 31.25 | 0.019 | 0.0010 | 0.0014 | 0.0000 | 0.0162 |
| 50 | Swapped Decay | 28.79 | 0.033 | 0.0025 | 0.0021 | 1.2255 | 0.0315 |
| 50 | Scratch Standard | 1.02 | 2.075 | 0.0854 | 0.0016 | 0.0000 | 0.6831 |
| 50 | Scratch Decay | 0.99 | 2.075 | 0.0850 | 0.0015 | 0.0215 | 0.6802 |
| 200 | Swapped Standard | 31.19 | 0.019 | 0.0020 | 0.0014 | 0.0000 | 0.0249 |
| 200 | Swapped Decay | 22.30 | 0.138 | 0.0074 | 0.0058 | 1.0394 | 0.0858 |
| 200 | Scratch Standard | 1.97 | 2.061 | 0.0864 | 0.0047 | 0.0000 | 0.6910 |
| 200 | Scratch Decay | 1.73 | 2.066 | 0.0861 | 0.0041 | 0.0542 | 0.6887 |
| 2,000 | Swapped Standard | 30.46 | 0.024 | 0.0019 | 0.0015 | 0.0000 | 0.0244 |
| 2,000 | Swapped Decay | 2.93 | 2.035 | 0.0886 | 0.0115 | 0.1414 | 0.6982 |
| 2,000 | Scratch Standard | 8.94 | 1.578 | 0.0922 | 0.0196 | 0.0000 | 0.7006 |
| 2,000 | Scratch Decay | 2.53 | 2.050 | 0.0867 | 0.0064 | 0.0974 | 0.6924 |
| 5,000 | Swapped Standard | 29.34 | 0.049 | 0.0041 | 0.0017 | 0.0000 | 0.0407 |
| 5,000 | Swapped Decay | 18.83 | 0.476 | 0.0895 | 0.0137 | 0.0000 | 0.6872 |
| 5,000 | Scratch Standard | 22.36 | 0.197 | 0.0815 | 0.0141 | 0.0000 | 0.6206 |
| 5,000 | Scratch Decay | 18.56 | 0.511 | 0.0893 | 0.0133 | 0.0000 | 0.6864 |

- **2×2 Factorial Findings & Honest Negative Results (`runs/010`):**
  - **Strong positive interaction on 20/20 pairs:** At 5,000 episodes, the 2×2 interaction is **`+78.58 ± 6.20 pp`** (95% CI `[+72.38, +84.78] pp`, median `+79.33 pp`, IQR `13.50 pp`, range `+41.43` to `+101.11 pp`, `20/20` positive). At 15,000 episodes, the interaction remains **`+57.47 ± 3.89 pp`** (95% CI `[+53.58, +61.36] pp`, median `+55.94 pp`, range `+43.38` to `+74.45 pp`, `20/20` positive).
  - **Early decay hurts from-scratch pairs (negative control result):** On fresh initializations, the same early decay **reduced** 5,000-episode accuracy on **`20/20` pairs** (`−14.19 ± 3.29 pp`, 95% CI `[−17.48, −10.90] pp`, range `−29.58` to `−0.88 pp`). By 15,000 episodes, the scratch difference is small and crosses zero (`−0.65 ± 0.89 pp`, 95% CI `[−1.54, +0.24] pp`), though `2/40` directions in `scratch_decay` (and `1/40` in `swapped_decay`) settled into 7-symbol partial collapse (`~87.1%`) vs `0/40` in `scratch_standard`.
  - **Revising the earlier `runs/009` comparison against novices:** Under matched early decay, `swapped_decay` (`79.75%`) and `scratch_decay` (`78.75%`) reach virtually identical accuracy at 5,000 episodes; the ~13–14 pp gap relative to `scratch_standard` (`92.95%`) reflects the 2,000-episode decay window delaying both decayed groups rather than residual post-decay unlearning drag.
  - **Independent Read-Only Audit of All Three `7/8` Tail Cases in `runs/010` (15,000 ep):** Replaying `runs/010` read-only (exact match `< 1e-12` to archived results) confirms all 3 non-`swapped_standard` directions below 100% greedy accuracy — `pair 13 AB swapped_decay` (`87.11%`, `minUsage = 0.05%`), `pair 14 BA scratch_decay` (`87.06%`, `minUsage = 0.48%`), and `pair 19 BA scratch_decay` (`87.12%`, `minUsage = 0.07%`) — have **`activeSymbols = 7/8`** under the unified `> 2%` marginal symbol-usage rule (genuine 2-objects-on-1-symbol partial collapse).
  - **Direct Measurements vs Bounded Interpretation:** The 2×2 interaction establishes that early decay benefits swapped pre-trained pairs far more than from-scratch pairs within this tabular softmax REINFORCE setting. Direct instrumentation in Table 2e plus the exact signal-vs-noise decomposition in Section 2f below shows why: without decay, `swapped_standard` remains saturated (`‖logits‖₂ = 31.27`, `H(S) = 0.019 nats`), while early decay unlocks softmax curvature at the cost of continuously shrinking newly learned weights during episodes `0..2,000`. These findings are strictly scoped to tabular softmax REINFORCE on this 8-object referential game.

#### Section 2f: Seven-Arm Mechanism Decomposition, Return-to-Original-Partner Retention & Exact Signal-vs-Noise Diagnostics (`runs/011`, pre-registered in [configs/protocol_v050.md](configs/protocol_v050.md))

To distinguish **(i) one-time weight un-saturation vs continuous shrinkage**, **(ii) explicit training delay vs decay**, **(iii) original-partner compatibility loss**, and **(iv) true expected reward gradient signal vs batch sampling noise**, we froze a 7-arm protocol ([configs/forgetting_mechanisms.json](configs/forgetting_mechanisms.json), $K=8, p=0$, $n=20$ fresh non-overlapping pairs `15001..15191 / 16001..16191`, AB & BA averaged per pair, shared per-direction training RNG) with a **single pre-specified primary endpoint**: 5,000-episode analytical accuracy difference **`E − B`** against a `±2.0 pp` practical relevance threshold.

![Seven-Arm Re-Adaptation Comparison at K = 8](reports/charts/forgetting_mechanisms.svg)

![New-Partner Gain and Original-Partner Retention Trade-Off at K = 8](reports/charts/partner_retention.svg)

| Arm (Discovery Set `runs/011`, $n=20$) | New Partner @ 1k | New Partner @ 2k | **New Partner @ 5k (95% CI)** | New Partner @ 15k | Orig Partner @ 5k (from 99.27%) | Orig Partner @ 15k | 15k `< 98%` Dirs |
|---|---:|---:|---:|---:|---:|---:|---:|
| **A** · Swapped Standard | 8.16% | 8.18% | 11.73% ± 3.92% | 37.16% | **97.30%** (−1.97 pp) | **84.73%** | 40 / 40 |
| **B** · Swapped Continuous Decay (`×0.96`, 80 batches) | 16.20% | 13.78% | **82.20%** ± 2.91% | 98.31% | **21.95%** (−77.32 pp) | **22.48%** | 4 / 40 |
| **C** · From-Scratch Standard (`C@3k = 58.96%`) | 15.68% | 31.34% | **92.12%** ± 2.26% | 99.58% | N/A (scratch) | N/A | 0 / 40 |
| **D** · From-Scratch Continuous Decay | 13.14% | 13.23% | 80.11% ± 2.86% | 98.92% | N/A (scratch) | N/A | 2 / 40 |
| **E** · Swapped One-Shot Shrink (`×0.96^80` once at $t=0$) | 16.01% | 30.13% | **91.97%** ± 1.98% | 99.27% | **14.51%** (−84.76 pp) | **14.42%** | 1 / 40 |
| **F** · From-Scratch One-Shot Shrink (`×0.96^80` at $t=0$) | 15.68% | 30.51% | 92.04% ± 1.88% | 99.57% | N/A (scratch) | N/A | 0 / 40 |
| **G** · From-Scratch Delayed 2,000 ep (anneal from eff. 0) | 12.50% | 12.50% | 54.84% ± 4.19% | 99.47% | N/A (scratch) | N/A | 0 / 40 |

- **Primary Endpoint (`E − B @ 5,000 ep`):** **`+9.77 pp`** (95% CI **`[+5.87, +13.67] pp`**, `18/20` pairs positive). Because the entire 95% CI exceeds `+2.0 pp`, one-shot pre-shrink yields a **clear practical improvement** over 80-batch continuous decay at 5,000 episodes. Leave-one-pair-out sensitivity across all 20 subsets keeps every single CI strictly above `+2.0 pp` (min mean `+8.93 pp`, lowest CI lower bound `+5.24 pp`; full $n=20$ remains authoritative).
- **Why One-Shot Works (Control Comparisons):** One-shot shrink does **not** help fresh initializations (`F − C @ 5k = −0.08 pp [−2.41, +2.26]`, `8/20` positive), confirming its `+80.24 pp` gain (`E − A`, interaction `(E−A)−(F−C) = +80.32 pp`) stems strictly from unlocking saturated old logits without imposing the `−12.00 pp [−15.42, −8.58]` continuous-shrinkage tax (`D − C`). At 5,000 ep, `E − C = −0.15 pp [−2.59, +2.29]` (reported as close without claiming statistical equivalence because no TOST bound was pre-registered); starting directly from scratch (`C`) still matches or beats all swapped arms (`0/40` 15k tails) when old-partner memory is not needed.
- **Original-Partner Retention Trade-Off (Practical Consequence):** Faster adaptation carries an immediate soft-probability drop followed by training-driven codebook rewriting. Right after one-shot shrink before step 1 (`E(0+)`), soft original-partner accuracy drops from `99.27%` to **`16.37%`** (pure confidence attenuation: `640/640` argmax actions and `99.69%` greedy accuracy remain unchanged; see Section 2h), and subsequent training rewrites the codebook so retention ends at `14.51%` (5k) and `14.42%` (15k) — barely above `12.5%` chance (`−84.85 pp` loss). Continuous decay **B** retains **`+7.44 pp [+3.86, +11.02]`** more original-partner compatibility than **E** at 5k (`21.95%` vs `14.51%`, `17/20` pairs) and **`+8.06 pp [+4.35, +11.78]`** more at 15k (`22.48%` vs `14.42%`, `18/20` pairs), though **both B and E lose 77%–85% of original-partner accuracy** (only **A** keeps `97.30%` at 5k, at the cost of failing to adapt to the new partner).
- **Early Reuse at 1,000 Ep (Observational Correlation Only):** `B − D @ 1,000 ep = +3.07 pp [+1.84, +4.29]` (`20/20` positive) replicated independently on fresh seeds and strongly correlates with naturally occurring initial cross-team overlap (`r = +0.961` across $n=20$ pairs; `r = +0.812` across $n=40$ directions), whereas `E − F @ 1,000 ep` shows virtually no correlation (`r = +0.082`) because instantaneous `×0.96^80` erases initial overlaps before learning starts. Because initial overlap arises from random seeds rather than experimental manipulation, this correlation is strictly **observational**.
- **Exact Expected Gradient Signal vs Batch Sampling Noise RMS (Q35):**

![Exact Expected Reward Gradient Signal and Batch Sampling Noise RMS](reports/charts/gradient_signal_noise.svg)

  - Independent read-only enumeration of exact $\nabla J = \nabla \operatorname{tr}(STR)/8$ (verified via central finite differences `< 1e-9` across $K \in \{2,4,8\}$ and $p \in \{0, 0.2\}$; exact uniform noise RMS $= 0.0875$; zero perturbation to training RNG) confirms on `runs/010`'s 40 initial scratch states `‖E[g_rew]‖ = 0.000556` vs conditional noise `RMS = 0.087496` (**157.4× noise-to-signal ratio**).
  - On `runs/011`: at `ep = 0+`, `E`'s one-shot shrink shifts soft accuracy (`8.14% → 12.49%` on `011`, `16.84% → 12.50%` on `013`), boosts true expected signal `‖E[g_rew]‖` **6.5×** (`0.00040 → 0.00258`), and increases single-step `ΔJ_rewardOnly` **740×** (`+0.00007 → +0.053 pp`), while conditional noise RMS jumps to `0.0874` (note: both the `0-` and `0+` probes evaluate gradients at the post-shrink sampling state). At `ep = 1,000`, `B`'s single-batch probe shows `ΔJ_reward = +0.52 pp`, `ΔJ_shrink = −0.33 pp`, `ΔJ_ent = −0.26 pp`, `ΔJ_full = −0.09 pp`; the full 40-batch causal decomposition of `B`'s `1,000 → 2,000` soft dip (`−2.43 pp`) vs greedy rise (`+10.94 pp`) is quantified directly in Section 2h below (`0.00e+00` reconstruction error). By `ep = 2,000`, `E` reaches `‖E[g_rew]‖ = 0.0357` (`ΔJ_full = +0.54 pp/batch`, matching `C`'s `0.0374`), whereas ongoing decay suppresses `B` (`0.0109`) and `D` (`0.0075`, 5× weaker than `C`).

#### Section 2g: Pre-Registered Extension Addenda (Reported Separately From Discovery Set `runs/011`)

| Extension Addendum (Each $n=20$ Independent Pairs) | Setting & Seeds | Key 5,000-Ep Result (95% CI) | Original-Partner Retention @ 5k & Takeaway |
|---|---|---|---|
| **B1 · Delayed Annealing Clock (`runs/012`)** | $K=8, p=0$, `15001/16001` (`G, G2`) | `G` reproduces `011` (`0.000e+00`); **`G2 − G = +22.08 ± 3.65 pp`** (`20/20+`, `76.92%` vs `54.84%`); `D(011) − G2 = +3.19 ± 3.72 pp` | **87%** of the `+25.27 pp` `D − G` gap stems from the entropy-annealing clock already having cooled by display ep 2,000, not large early learning under decay. |
| **B2 · Independent Replication (`runs/013`)** | $K=8, p=0$, fresh `17001/18001` (`A–E`) | **`E − B = +12.77 pp [+9.53, +16.02]`** (`19/20+`, `CLEAR_IMPROVEMENT`); `B − D @ 1k = +5.25 pp` (`20/20+`, `r = +0.982`) | `A = 98.21%`, `B = 24.25%`, `E = 18.38%` (`E − B = −5.87 pp [−9.48, −2.25]`). Replicates every discovery finding with overlapping CIs. |
| **B3a · Low-Capacity Boundary (`runs/014`)** | $K=4, p=0$ (bound `50%`), `19001/20001` | `E − B @ 2k = +11.87 pp [+10.43, +13.30]` (`20/20+`), but **`E − B @ 5k = +0.90 pp [+0.48, +1.33]`** (`< 2 pp` threshold; `B=46.06%`, `E=46.96%`, `A=39.04%`) | **Regime boundary:** at $K=4$, 2-to-1 receiver uncertainty prevents deep lock-in (`A` keeps `46.16%` orig & reaches `48.30%` by 15k) and `B` catches up near ceiling by 5k. |
| **B3b · Noisy Channel Boundary (`runs/015`)** | $K=8, p=0.2$ (bound `80%`), `21001/22001` | **`E − B @ 5k = +16.05 pp [+12.10, +20.01]`** (`19/20+`, `E=59.72%`, `C=59.31%`, `B=43.67%`, `D−C=−16.82 pp`); `320/320` exact RNG sync across arms | Under 20% noise, continuous-decay penalty grows (`T(p)` 2k signal `E=0.0206` vs `B=0.0048`), AND `B`'s retention advantage over `E` disappears (`16.35%` vs `16.41%`, `E−B = +0.05 pp`). |

#### Section 2h: v0.6.0 Confidence vs Codebook Rewriting, 13-Arm Retention Screening, Independent Confirmation & Real Return Retraining (`runs/016`–`022`, [configs/protocol_v060.md](configs/protocol_v060.md))

1. **Confidence Attenuation vs True Codebook Rewriting (`Q40`, `runs/011` & `runs/013` read-only replay, parity error `0.00e+00`):**
   - Immediately after Arm `E`'s one-shot shrink (`0- → 0+`), soft original-partner accuracy drops from `99.27%` to `16.37%` (`011`) and `99.57%` to `16.36%` (`013`), **yet `640/640` argmax actions and `99.69%`/`100.00%` greedy accuracy remain 100% unchanged**, and fixed-inverse temperature rescaling (`×26.200004`) restores exact `99.27%`/`99.57%`. True irreversible codebook rewriting happens during subsequent training (`ep 25 → 5,000`: calibrated `87.03% → 14.27%`, argmax `579/640 → 91/640` in `011`).
   - Across all 40 batches of Arm `B`'s `1,000 → 2,000` interval (`0.00e+00` endpoint reconstruction error): pure reward and joint learning are **net positive** for both soft (`+5.36 pp` in `011`, `+8.26 pp` in `013`) and greedy (`+10.94 pp`, `+5.94 pp`). Soft accuracy dips (`−2.43 pp`, `−4.39 pp`) strictly because 40 consecutive `×0.96` shrink steps accumulate `−7.78 pp` / `−12.65 pp` of probability flattening while contributing `0.00 pp` to greedy argmax.
2. **Pre-Registered 13-Arm Screening (`Q42`, `runs/016`, `23001/24001`, $n=20$, 5,000 ep):**

![Thirteen-Arm Retention and New-Partner Tradeoff at 5000 Ep](reports/charts/q42_screening_tradeoff.svg)

   - All 9 new arms beat `E` (`93.19%` new / `19.18%` orig) on both axes: bilateral partial shrink `P50`/`P70` reached `96.82%/96.17%` new and **`52.37%/52.34%` orig symmetrically across both sides** (`worstSide = 34.10%/37.70%`), while unilateral-sender learning **`UL_S`** (shrink & update sender only; freeze receiver bit-exact) reached **`98.78%` new (`+5.58 pp` over `E`) and `58.51%` mean orig** (`receiverBack = 99.58%`, `senderBack = 17.44%`) and was locked strictly by the frozen pre-registered selection rule.
3. **Independent Confirmation (`Q43`, `runs/017`, `25001/26001`, $n=20$ completely unseen pairs):**

![Independent Confirmation of Locked Candidate UL_S at 5000 Ep](reports/charts/q43_confirmation_gates.svg)

   - **Verdict: `CONFIRMED_DUAL_GATE_PASS` (`20/20` pairs positive on BOTH gates; all 20 LOPO subsets pass both gates):**
     - **Gate 1 (`UL_S − E` origMean @5k; CI low > `+5.0 pp`):** **`+38.73 ± 5.20 pp`**, 95% CI **`[+33.53, +43.93] pp`** (`20/20+`, LOPO min CI low `+32.73 pp`).
     - **Gate 2 (`UL_S − E` newSoft @5k; CI low > `−3.0 pp`):** **`+5.23 ± 1.71 pp`**, 95% CI **`[+3.52, +6.94] pp`** (`20/20+`, LOPO min CI low `+3.26 pp`).
   - **Mandatory Bilateral Caveat (`SINGLE_SIDE_PROTECTED_ONLY`):** `UL_S` preserves only the frozen receiver (`receiverBack = 99.26%`, 0-drift), whereas the adapting sender drops to `senderBack = 15.05%` (`worstSide = 15.05%`). When genuine bilateral protection is required, bilateral partial shrink (`P50`/`P70` in screening) is the transparent trade-off. At 15,000 ep, `UL_S` reaches `99.31%` vs `E`'s `99.59%` (freezing a partner that occasionally had a `7/8` pretrain suboptimality explains `pair 6`: pair mean `92.67%` @5k / `93.62%` @15k; direction `AB` `86.79%` @5k / `87.71%` @15k against a fixed-receiver conditional upper bound of `87.96%`).
4. **Real Return-to-Original Retraining & Secondary Switch-Back (`Q44`, `runs/018`, $n=20$, `0 → 2,000` ep):**

![Real Return-to-Original Retraining and Secondary Switch-Back](reports/charts/q44_return_and_switchback.svg)

   - Without re-shrinking at 5,000 ep (original partners bit-exact frozen, single-side return updates): **`B`** rebounds fastest bilaterally (`89.19%`: `S=90.49%, R=87.89%`) but suffers a **`−63.72 pp`** secondary switch-back drop (`17.97%`); **`E`** reaches `60.65%` (`S=63.64%, R=57.66%`) with `−62.33 pp` switch-back loss (`30.83%`); **`UL_S`** reaches `64.22%` (`R=99.24%` immediately, while its saturated sender exhibits **second-order inertia**, reaching only `29.20%`) with the smallest switch-back loss (`−19.92 pp`, staying `78.48%`).
5. **Exploratory Extensions (`X1–X3`, `runs/019`–`022`, kept strictly separate from confirmatory verdict):**
   - **X1 (`K=4` Who Changes First, `runs/014` & `runs/019`):** Imbalanced sender partitions dominate (`1/40` even `2/2/2/2` in `014`; `3/40` in `019`); Arm `A @1k` changes `0/160` own-decoded vs `82/160` wrong targets in `014` (`+51.25 ± 8.25 pp`, `20/20+`) and `0/160` vs `76/160` in `019` (`+47.50 ± 9.79 pp`, `20/20+`).
   - **X2 (Schedule Decomposition, `runs/020`, `0.00e+00` equivalence):** At 5k, `G2 − C_std` (`−17.02 ± 2.98 pp`) = 2k budget (`−35.92 pp`) + RNG offset (`−2.39 ± 5.86 pp`, `10/20+` zero-mean noise) + `+2k` anneal shift (`+21.29 ± 4.47 pp`, `20/20+`). At 15k, faster anneal reverses in mean (`−0.24 pp` on `G2−G`, `−1.21 pp` on early RNG) due to occasional `7/8` symbol collapse.
   - **X3 (Out-of-Domain Generalization & Chaos Invariant, `runs/021`–`022`):** Under `K=8, p=0.20` (ceiling `80%`, strict noisy `T(p)` math), `UL_S @5k = 77.91%` beats `E` (`60.54%`) by **`+17.37 ± 2.93 pp`** new and **`+30.66 ± 3.39 pp`** orig (`20/20+`); under `K=4, p=0` (ceiling `50%`), `UL_S @5k = 49.47%` beats `E` (`46.86%`) by **`+2.61 ± 0.24 pp`** new and **`+15.80 ± 3.21 pp`** orig (`20/20+`, still single-side protected). Chaos `p=(K−1)/K` confirmed exact `12.50%` analytical/greedy accuracy and `0.0` bits MI across `K=2, 4, 8`.
   - **X5 (Bilateral `P50`/`P70` Out-of-Sample Check, Causal Inertia Proof & Worst-Pair Autopsy, `runs/023`):** On the exact same 20 unseen confirmation pairs (`25001/26001`), bilateral `P50` reached **`97.35%` new (`+4.19 pp` over `E`) and `52.53%` orig (`S=54.11%, R=50.95%, worstSide=30.07%` — `+15.02 pp` higher worst side than `UL_S`)** with `71.62%` return @2k and `57.43%` secondary switch-back; `P70` reached `94.92%` new and `51.56%` orig (`worstSide=31.98%`, `+16.93 pp` above `UL_S`). Applying a single `×0.96^80` shrink to `UL_S`'s returning sender right before 2k return retraining lifted sender return from **`29.20%` to `96.15%`** (mean return `97.70%`, `R` untouched `99.26%`, switch-back `15.09%`), causally proving Q44's slow sender return stemmed from second-order saturation inertia. Autopsy of confirmation worst-case `pair 6 (25061/26061)` proved Team B pretrained in a `7/8` collapse (`87.11%`, `activeSymbols=7`), setting a fixed-receiver conditional upper bound of `87.96%` that capped `UL_S` direction `AB` at `86.79%` @5k / `87.71%` @15k (pair mean `92.67%` @5k / `93.62%` @15k) while bilateral `E` escaped to `99.55%`.

#### Section 2i: v0.7.0 Bilateral Retention, Repeated Switching, Combinatorial Boundaries & Sphere-Norm Bifurcation Control (`runs/024`–`045`, [configs/protocol_v070.md](configs/protocol_v070.md))

All pre-registered confirmatory blocks (`Q50–Q53`) are reported strictly separately from post-hoc mechanistic extensions (`Y1–Y14`). Within every direction, worst-side retention is strictly defined as $W = \min(S, R)$ **before** averaging `AB` and `BA`.

1. **Block I Formal Confirmation of `P50` vs `UL_S` (`Q50`, `runs/024`, fresh `37001/38001`, $n=20$, verified from raw logits `max|err| = 0.00e+00`):**

![Block I Confirmatory Tradeoff and Dual Gates at 5000 Episodes](reports/charts/q50_block1_p50_confirm.svg)

   - **Frozen Confirmatory Verdict: `UNCONFIRMED_GATE_FAILED` | `PASSED_LOW_SCORE_RISK_CHECK`:**
     - **Gate 1 (`N: P50 − UL_S > −3.0 pp`):** **`−2.21 ± 0.90 pp`**, 95% CI **`[−3.12, −1.31] pp`** (`0/20+`, **FAIL** by `0.12 pp`; `P50 = 96.55%` vs `UL_S = 98.76%`, pulled down by 2/20 pairs with a `7/8` collision).
     - **Gate 2 (`W: P50 − UL_S > +5.0 pp`):** **`+19.42 ± 4.16 pp`**, 95% CI **`[+15.26, +23.58] pp`** (**`20/20+`**, **PASS**; `P50 W = 31.32%` vs `UL_S W = 11.90%`, `P70 = 30.79%`, `E = 9.61%`).
     - **Low-Score Risk Check:** `P50` `pairMean(W) ≤ 12.5%` = **`0/20`** (`≤ 3`), `anyDir ≤ 12.5%` = **`6/20`** (`6/40` dirs) vs `UL_S` **`12/20`** (`21/40` dirs) -> **PASS**. All 6 low-score `P50` directions were **spontaneous one-sided symmetry breaking** (`7–8/8` edits on one side, `0–2/8` on the other), not chaotic mutual co-rewriting.
   - **Weighted Objective Contrast (`5k`):** Under mean retention $M$, `UL_S` appears ahead at `0%–50%` old-partner weight only by masking its `11.90%` collapsed sender; under worst-side $W$, `P50` beats every adapting baseline at `25%` (`80.24%`), `50%` (`63.94%`), `75%` (`47.63%`), and `100%` (`31.32%`).

2. **Block II 11-Arm Bilateral Screening & Block III Independent Replication (`Q51`, `runs/025` & `runs/026`, fresh `39001/40001` & `41001/42001`, $n=20$ each):**

![Block II Eleven-Arm Bilateral Exploration and Block III Confirmation](reports/charts/q51_bilateral_screening_confirm.svg)

   - **Block II (`runs/025`):** `0/9` pre-registered candidates met the frozen bar (`W ≥ P50 + 2.5 pp`, `N ≥ P50 − 1.0 pp`, `risk ≤ P50`). Mild deliberate asymmetry (`AS_35_65` / `AS_65_35`) collapsed completely to one-sided adaptation (`W = 8.87% / 8.86%`, `22–23/40` low dirs — indistinguishable from `UL_S` `8.82%`). Local self-anchoring (`ANCH_005`, `128` extra floats disclosed) raised `W` to `34.28%` (`+3.72 pp`, `1/40` low dirs) but dropped `N` by `−3.78 pp` (`92.38%`).
   - **Block III (`runs/026`, locked `P50_REPLICATION_NO_QUALIFIER` mode, kept strictly separate from Block I):** **`REPLICATION_P50_CONFIRMED`** — Gate 1 `N = −1.67 ± 0.88 pp [−2.55, −0.79]` (**PASS**; `96.75%` vs `98.42%`), Gate 2 `W = +19.45 ± 3.64 pp [+15.81, +23.08]` (**PASS**; `30.41%` vs `10.97%`), Risk `0/20` pairMean / `2/40` dirs (**PASS**). Across all 180 unseen `K=8, p=0` pairs in v0.7.0, `P50`'s true `N − UL_S` sits near `−1.7 pp` (`−1.67 [−2.13, −1.21]` at `n=40` in `runs/041`), straddling `−3.0 pp` at `n=20` only when 1–2 pairs incur a `7/8` collision.

3. **Block IV Return Mechanism Probe & 3-Cycle Repeated Switching (`Q52`, `runs/027` & `runs/028`, shared Block IV `43001/44001`, $n=20$):**

![Block IV Paired Return Mechanism and Three-Cycle Repeated Switching](reports/charts/q52_return_and_3cycle.svg)

   - **Part 1 (Relearning vs Memory Recovery across `UL_S`/`UL_R × streamA/B`):** ALL four contrasts returned **`FASTER_RELEARNING_NOT_MEMORY_RECOVERY`** (`reshrink − fresh` `AUC_500 = −0.10 to −0.82 pp`, `2k = +0.01 to +0.03 pp`; `nonReachers<80% = 40/0/0` for `continue/reshrink/fresh`). Re-shrinking does **not** restore hidden old memory—it merely removes softmax saturation so RL relearns from scratch at `fresh` speed. Only explicit snapshot backup (`+64` floats) yields instant `99.3%` recovery (`timeTo80 = 0`).
   - **Part 3 (3-Cycle `old ↔ new` Switching, `runs/028`):** Among zero-storage online methods, **`P50`** (`endN = 96.73%`, `endOldW = 38.90%`, `swInstant = 75.06%`, `worstN = 63.39%`, `worstOldW = 26.97%`) and **`P70`** (`endOldW = 42.66%`, `worstOldW = 27.71%`, `swInstant = 70.83%`) maintain usable two-sided communication across all 3 cycles; `UL_S` leaves the sender broken (`worstOldW = 6.99%`); `UL_S_reshrink` achieves `endOldW = 91.25%` post-relearning only by crashing every switch-over (`swInstant = 7.54%`, `worstN = 7.26%`, `worstOldW = 6.86%`). Extra-storage `BACKUP_REF` (`+128` floats) serves strictly as the separate snapshot-restore upper bound (`endN = 96.52%`, `endOldW = 98.94%`, `swInstant = 96.52%`).

4. **Blocks V–VI Boundaries & Exploratory Extensions `Y1–Y5` (`Q53`, `runs/029`–`032`):**

![Capacity and Noise Boundaries Alongside Informed Eight-Factorial Frontier](reports/charts/q53_boundaries_and_frontier.svg)

   - **Block V (`runs/029`, `K=4, p=0`, ceiling `50%`):** `P50` (`N=47.29% [94.6% ceil]`, `W=25.22% [50.4% ceil]`, `3/40` low dirs) substantially beats `UL_S` (`49.49% / 15.56%`, `14/40`) and `E` (`46.82% / 9.17%`, `25/40`).
   - **Block VI (`runs/030`, `K=8, p=0.2`, ceiling `80%` + chaos `p=7/8` exact `12.50%` on 12/12 cases):** `P50` preserves `W = 28.20%` (`1/40` low dirs vs `UL_S` `12.63%`, `16/40`), but its `N` gap widens under 20% noise (`72.88%` vs `77.75%`, `−4.87 pp`).
   - **`Y1` Exact `8!` Combinatorial Frontier (`K=4` brute-force `100/100` exact):** Even an **omniscient offline oracle** constrained to a single deterministic `8×8` bijection with `N = 100%` averages at most **`maxW = 46.88%`** (`maxM = 55.94%`). Purely local `P50` already captures **`67.3%`** of that oracle frontier (`W_greedy = 31.56%`) vs `UL_S`/`SH_S` (`11.88%`, `25.3%`).
   - **`Y2–Y5`:** Pre-swap `initCompat` strongly predicts `P50 W` (`r = +0.572` / `+0.634`); interleaved 5% old-partner rehearsal (`Y3`, `runs/031`, extra access disclosed) nudges `W` `26.75% → 29.51%` (`4/40`) whereas end-loaded 5% and 10% do not; `Y4` (`runs/032`) confirms `reshrink − fresh ≈ 0` (`−0.02` to `−0.37 pp`) across all 4 `(entropy clock × baseline)` reset combinations; `Y5` external-user standalone reader audit passes all checks (`max|err| ≤ 1.11e-15`, CRLF, Chinese/space paths, read-only input, fault rejections, and live Chrome ZH→EN round-trip).

5. **Post-Q51 studies** (Y6–Y14, `runs/033`–`045`)

![Gradients, switches and norm control](reports/charts/v070_y11_y13_discovery.svg)

- Studies 033–039 explored self-anchoring, horizons, signal capacity and sequential switches. The first two pairs in 036 reused pilot seeds. Some 039 second-hop streams included method names, and a control read a partner norm. Their contrasts motivate follow-up tests.
- In 040–043 each player could regulate its own strength locally. The 1,000-episode hold with rate 10 reached 97.52% N and 32.32% W on 40 pairs in 043, with 3/80 low directions. Both sender-only contrasts met the original Block I thresholds.
- Against rate-8 P50, the 043 differences in N and W were +0.71 and +4.82 pp. Against rate-10 P50, they were −0.16 [−0.73, 0.41] and +3.58 [0.55, 6.61]. The W lower limit missed +2. Some contrasts in 044 and 045 also differed in learning rate or random stream.
- The independent rate-matched study 046 used 80 new pairs. Its W interval [1.88, 6.74] pp also missed the required lower limit. See the [subsequent tests and individual failures](reports/v080_findings.en.md).

### 3. Fixed Isolated Pairs vs Rotating 3×3 Community (`runs/005_full`, $n = 12$ independent population pairs)

Every participant plays exactly **15,000 episodes**. Rotating communities train on a connected 2-regular bipartite 6-cycle (6 training edges, 3 strictly held-out pairs that never meet during training).

![Fixed Pairs and Rotating Community Generalization at K = 8](reports/charts/population_comparison.svg)

| Condition (Unit: Independent Pop Pair, $n=12$) | Seen Within (95% CI) | Held-Out Within (95% CI) | Cross-Community (95% CI) |
|---|---:|---:|---:|
| $K=4$ · Fixed Isolated Pairs | 49.80% ± 0.01% | 13.66% ± 2.67% | 11.85% ± 2.90% |
| $K=4$ · Rotating 3×3 Community | 49.78% ± 0.01% | **48.82%** ± 0.81% | 12.23% ± 5.22% |
| $K=8$ · Fixed Isolated Pairs | 99.06% ± 0.60% | 11.31% ± 2.68% | 13.39% ± 2.72% |
| $K=8$ · Rotating 3×3 Community | 94.43% ± 2.66% | **88.99%** ± 5.61% | 14.61% ± 8.20% |

- **Takeaway:** Rotating partners inside a connected community creates a **shared community convention** that generalizes zero-shot to never-paired community members (`88.99%` at $K=8$, `48.82%` at $K=4$), yet remains arbitrary across independent communities (`14.61%` and `12.23%`, statistically indistinguishable from `12.5%` chance).

### 4. Channel Symbol Noise (`runs/006`, $n = 12$ independent seed pairs per $K$)

![Channel Noise Impact on Clean-Trained and Noise-Trained Pairs at K = 8](reports/charts/channel_noise.svg)

- At $p = (K-1)/K$ (`0.75` for $K=4$, `0.875` for $K=8$), analytical accuracy equals **`12.50% ± 0.00%`** across every pair.
- **Honest Negative Result:** Under symmetric memoryless symbol flip noise, a perfect noiseless bijection achieves the exact theoretical single-symbol optimum $\frac{\min(K,8)}{8}(1-p)$ (`80.00%` at $K=8, p=0.2$; `50.00%` at $p=0.5$). Empirically, our clean-trained soft-policy pairs closely approach this optimum (`79.68%` at $p=0.2$; `49.82%` at $p=0.5$). Training directly under noise cannot exceed the theoretical bound (`78.72%` at $p=0.2$) and drops further under heavier noise (`45.79% ± 1.27%` at $p=0.5$; gradient variance was not directly measured in `runs/006`).

---

## Ablation History & Failure Cases

![Anti-Collapse Ablation at K = 8 Symbols](reports/charts/ablation_anticollapse.svg)

1. **Round 1 Saddle-Point Failure (`runs/001`, `runs/002`):** Vanilla REINFORCE with `lr = 0.35` stalled at `12.6%` across 12,000–15,000 episodes because $1/B$ batch averaging gave each of the 8 sender rows an effective step size of only $\sim 0.044$.
2. **Symbol Collapse & Negative Batch-Size Result (`runs/003`):** Increasing `lr` to `8.0` achieved `96.55%` mean accuracy at $K=8$, but **5/20 teams collapsed** to 7 active symbols (`87.2%`). Doubling `batchSize` to `50` did not fix collapse (`4/20` collapsed, `96.57%`). Marginal usage entropy alone (`0.15 -> 0`) removed sender collapse (`0/20`) but still left `1/20` receiver lock-in. Combining annealed conditional entropy (`0.15 -> 0`) and marginal usage entropy (`0.25 -> 0`) achieved `20/20` convergence on validation seeds (`runs/003b`) and `38/40` on evaluation seeds (`runs/004`, with `pair 10` and `pair 15` retained at `87.11%`/`87.20%`).
3. **Rotating Community Speed Trade-Off:** At equal per-agent budget (15,000 episodes), $K=8$ rotating 3×3 communities reached lower seen-pair accuracy (`94.43%`) than isolated fixed pairs (`99.06%`) due to multi-partner non-stationarity.

---

## Data Scope, Limitations & Architecture

- **Data Scope:** All data is synthetically generated by deterministic PRNG simulations; zero personal data or external datasets are used. "I Guess" quiz history and optional in-browser mini-batch checkpoints stay strictly in browser `localStorage` (with automatic in-memory fallback if storage is unavailable or full).
- **Limitations:** Single discrete symbol per episode, memoryless episodes, tabular policies (no compositional attribute generalization or neural representation transfer), symmetric channel noise model only.
- **Files:** Core engine in [src/core/](src/core/), browser worker + `file://` fallback in [src/worker/](src/worker/), UI in [index.html](index.html) & [src/ui/](src/ui/), configs in [configs/](configs/), tests in [tests/](tests/), reproducible version bundles in [versions/](versions/).
