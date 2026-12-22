# SignalLab · What Secret Code Do Two Agents Invent?

[中文说明 (README.zh-CN.md)](README.zh-CN.md) · [Interactive App (index.html)](index.html) · [Offline Browser Tests](tests/browser-tests.html) · [Changelog](CHANGELOG.md)

**SignalLab** is a zero-dependency, offline-first interactive multi-agent reinforcement learning (MARL) experiment deployable directly to GitHub Pages. Two tabular softmax agents learn to communicate over a discrete symbol channel to identify 1 of 8 textured geometric objects. Visitors can watch teams train from scratch, inspect dynamic codebooks, **swap partners** between two independently trained teams, **re-adapt** a swapped clone while originals remain frozen, and play as the receiver in **"I Guess"** mode.

> **Research Question:** Does learning to communicate accurately with a familiar partner transfer to an unfamiliar partner?
>
> **Scope Boundary:** SignalLab studies **discrete signaling protocol learning** in a finite 8-object referential game. High accuracy reflects arbitrary convention coordination under shared binary reward, and must **not** be interpreted as natural language understanding.

---

## Live Screenshots

![SignalLab Swapped Partner Collision](assets/screenshot_lab_swapped.png)

![SignalLab Dynamic Codebook and Cross-Team Symbol Inspector](assets/screenshot_codebook_inspector.png)

---

## Quick Start (Zero Dependencies, Offline Ready)

1. **Open the interactive lab directly:** double-click [index.html](index.html) in any modern browser (`file://` supported with automatic main-thread time-sliced fallback; uses a single Web Worker on `http://`/`https://` such as GitHub Pages).
2. **Run browser unit tests offline:** double-click [tests/browser-tests.html](tests/browser-tests.html).
3. **Run automated CLI tests & reproduce all experiments:**
   ```bash
   # Verify 13 JS core unit tests in Headless Chrome V8 + bit-for-bit Python parity
   python scripts/run_browser_tests.py

   # Python unit tests (7 tests)
   python -m unittest tests/test_core.py -v

   # Reproduce Experiment 1 (K=2,4,8 x 20 seed pairs), Experiment 2 (Population), Experiment 3 (Noise)
   python experiment.py --mode main --config configs/main.json --run-dir runs/004 --minutes 20 --resume
   python experiment.py --mode population --config configs/population.json --run-dir runs/005_full --minutes 20 --resume
   python experiment.py --mode noise --config configs/noise.json --run-dir runs/006 --minutes 20 --resume

   # Rebuild CSVs, reports/summary.json, SVG charts, and offline browser bundles (data/*.js)
   python report.py --ablation-lr runs/002 --ablation-ac runs/003 --ablation-ac-extra runs/003b --main runs/004 --pop runs/005_full --noise runs/006
   ```
   *(Node.js equivalents [experiment.cjs](experiment.cjs), [report.cjs](report.cjs), and [tests/core.test.cjs](tests/core.test.cjs) share the exact JS core under [src/core/](src/core/) and support `node --test`, `node experiment.cjs --minutes 20 --resume`, and `node report.cjs` on environments with Node.js installed.)*

---

## Experiment Mechanics & Exact Formulas

- **Task World:** 8 equiprobable objects (`2 colors × 4 geometric shapes`). Each color carries a distinct SVG fill texture (Vermilion with diagonal stripes; Teal with dots) for color-vision accessibility.
- **Strict Anti-Leakage:** Sender observes only the target class $t \in \{0,\dots,7\}$ and emits 1 discrete symbol $m \in \{0,\dots,K-1\}$ ($K \in \{2, 4, 8\}$). Receiver observes only the received symbol $m'$ and the 8 candidates in independently shuffled display slots. Episodes are memoryless with shared reward $r \in \{0, 1\}$. Training, evaluation, display shuffling, and "I Guess" use separate deterministic Mulberry32 PRNG streams.
- **Policy & Update:** Independent tabular logits $\Theta_S \in \mathbb{R}^{8 \times K}$ and $\Theta_R \in \mathbb{R}^{K \times 8}$ with numerically stable softmax. Within each batch of $B = 25$ episodes, policies stay frozen while sampling; gradients for both agents are accumulated first and applied simultaneously. Reward baseline $b$ is the sliding mean of the previous 20 batches (initialized to chance $0.125$ before batch 0, never reading the current batch).
- **Locked Anti-Collapse Regularization:** Learning rate $\eta = 8.0$, linearly annealed conditional entropy ($0.15 \to 0$) plus marginal symbol-usage entropy $H(u)$ ($0.25 \to 0$) over the first 8,000 of 15,000 episodes (final 7,000 episodes optimize pure task reward).
- **Exact Analytical Accuracy:** For sender probability matrix $S$ ($8 \times K$), symmetric channel noise matrix $T(p)$ ($K \times K$, with $T_{ii}=1-p$ and $T_{ij}=p/(K-1)$ for $i \neq j$), and receiver matrix $R$ ($K \times 8$):
  $$\text{Acc}_{\text{analytic}} = \frac{1}{8}\,\operatorname{tr}(S T R)$$
  Chance floor is $1/8 = 12.5\%$; single-symbol theoretical upper bound is $\min(K, 8)/8$; at maximal noise $p = (K-1)/K$, $\text{Acc}_{\text{analytic}} = 12.5\%$ identically for all $S, R$.

---

## Key Empirical Results

All metrics below come directly from [reports/summary.json](reports/summary.json) and raw CSVs under [reports/](reports/). Uncertainty is reported as **95% Student-t confidence intervals** computed strictly across independent seed pairs (Experiments 1 & 3) or independent population group-pairs (Experiment 2).

### 1. Partner Swap Across Channel Capacities (`runs/004`, $n = 20$ independent seed pairs per $K$)

![Own Partner and Cross-Team Accuracy by Channel Capacity](reports/charts/swap_gap_by_k.svg)

| Channel $K$ | Bound | Own Partner Mean (95% CI) | Greedy Own | Cross-Team Mean (95% CI) | Cross Range | Swap Drop | Collapsed Teams | MC MAE ($N=4000$) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 25% | **24.90%** ± 0.02% | 25.00% | **11.87%** ± 2.78% | 1.36%–23.72% | 13.02 pp | 0 / 40 | 0.44 pp |
| 4 | 50% | **49.79%** ± 0.01% | 50.00% | **13.91%** ± 4.89% | 0.18%–36.99% | 35.88 pp | 0 / 40 | 0.54 pp |
| 8 | 100% | **98.95%** ± 0.89% | 99.38% | **7.58%** ± 5.12% | 0.05%–37.38% | **91.38 pp** | 2 / 40 | 0.18 pp |

- **Concrete Real Collision Example (Pre-registered Canonical Seed Pair `1001/2001`, $K=8$):** Both teams independently reached >99.5% own-partner accuracy (`AA = 99.56%`, `BB = 99.54%`), yet cross-team accuracy collapsed to **`0.07%`** (`AB = 0.07%`, `BA = 0.06%`). For `Vermilion · Striped Diamond`, Team B sends `Symbol 8 (M8)` with **99.88%** confidence (own receiver decodes correctly at **99.84%**), while Team A assigned `M8` to `Teal · Dotted Square` (**99.78%**). Under swap `B → A`, Team A confidently picks the wrong object (**99.85%**) and assigns only **0.03%** to the true target.
- **Unmanipulated Coincidental Overlap:** Swapping is never forced downward; across the 20 independent $K=8$ pairs, random bijection overlap naturally produced `37.38%` (`pair 3`, 3/8 symbols aligned by chance) and `24.94%` (`pair 6` & `pair 16`, 2/8 aligned).

### 2. Re-Adaptation Speed & Convention Inertia (`runs/004`, `runs/007`)

![Swapped Partner Re-Adaptation and From-Scratch Learning at K = 8](reports/charts/readapt_speed.svg)

| Checkpoint Episodes | Swapped Re-Adapt (`runs/004`, $n=20$) | From-Scratch Control ($n=20$) | Round 4 Diagnostic (`runs/007`, $n=10$): Local Logit Decay |
|---:|---:|---:|---:|
| 0 | 7.58% ± 5.12% | 12.50% ± 0.00% | 7.5% |
| 50 | 7.58% ± 5.12% | 12.60% ± 0.02% | 7.6% |
| 200 | 7.66% ± 5.10% | 12.96% ± 0.08% | 7.8% |
| 1,000 | 7.90% ± 5.09% | 15.37% ± 1.03% | 16.0% |
| 2,000 | 8.43% ± 5.33% | 27.89% ± 5.01% | 13.4% |
| 5,000 | **11.70%** ± 4.89% | **94.45%** ± 1.27% | **82.0%** |
| 15,000 | 47.3% (`runs/007`, $n=10$) | 99.6% (`runs/007`, $n=10$) | **99.5%** |

- **Why Swapped Experts Lag Behind Novices:** Saturated pre-trained policies ($p \approx 0.998$) suffer ~500× vanishing REINFORCE gradients ($1 - p \approx 0.002$) when every swapped episode fails. Adding gentle local logit decay (`0.04`/batch for the first 2,000 episodes, with zero reset or partner peeking) restores gradient plasticity and lifts 5,000-episode recovery from `10.1%` to **`82.0%`** (`99.5%` at 15,000 episodes), while still trailing novices (`94.4%` at 5k)—quantifying genuine unlearning cost.

### 3. Fixed Isolated Pairs vs Rotating 3×3 Community (`runs/005_full`, $n = 12$ independent population pairs)

Every participant plays exactly **15,000 episodes**. Rotating communities train on a connected 2-regular bipartite 6-cycle (6 training edges, 3 strictly held-out pairs that never meet during training).

![Fixed Pairs and Rotating Community Generalization at K = 8](reports/charts/population_comparison.svg)

| Condition (Unit: Independent Pop Pair, $n=12$) | Seen Within (95% CI) | Held-Out Within (95% CI) | Cross-Community (95% CI) |
|---|---:|---:|---:|
| $K=4$ · Fixed Isolated Pairs | 49.80% ± 0.01% | 13.66% ± 2.67% | 11.85% ± 2.90% |
| $K=4$ · Rotating 3×3 Community | 49.78% ± 0.01% | **48.82%** ± 0.81% | 12.23% ± 5.22% |
| $K=8$ · Fixed Isolated Pairs | 99.06% ± 0.60% | 11.31% ± 2.68% | 13.39% ± 2.72% |
| $K=8$ · Rotating 3×3 Community | 94.43% ± 2.66% | **88.99%** ± 5.61% | 14.61% ± 8.20% |

- **Takeaway:** Rotating partners inside a connected community creates a **shared community convention** that generalizes zero-shot to never-paired community members (`88.99%` at $K=8$, `48.82%` at $K=4$), yet remains arbitrary across independent communities (`14.61%` and `12.23%`, indistinguishable from `12.5%` chance).

### 4. Channel Symbol Noise (`runs/006`, $n = 12$ independent seed pairs per $K$)

![Channel Noise Impact on Clean-Trained and Noise-Trained Pairs at K = 8](reports/charts/channel_noise.svg)

- At $p = (K-1)/K$ (`0.75` for $K=4$, `0.875` for $K=8$), analytical accuracy equals **`12.50% ± 0.00%`** across every pair.
- **Honest Negative Result:** Under symmetric memoryless symbol flip noise, a clean-trained bijection already achieves the exact single-symbol optimum $\frac{\min(K,8)}{8}(1-p)$ (`79.68%` at $K=8, p=0.2$; `49.82%` at $p=0.5$). Training directly under noise cannot beat this bound (`78.72%` at $p=0.2$) and incurs gradient-variance degradation under heavy noise (`45.79% ± 1.27%` at $p=0.5$).

---

## Ablation History & Failure Cases

![Anti-Collapse Ablation at K = 8 Symbols](reports/charts/ablation_anticollapse.svg)

1. **Round 1 Saddle-Point Failure (`runs/001`, `runs/002`):** Vanilla REINFORCE with `lr = 0.35` stalled at `12.6%` across 12,000–15,000 episodes because $1/B$ batch averaging gave each of the 8 sender rows an effective step size of only $\sim 0.044$.
2. **Symbol Collapse & Negative Batch-Size Result (`runs/003`):** Increasing `lr` to `8.0` achieved `96.55%` mean accuracy at $K=8$, but **5/20 teams collapsed** to 7 active symbols (`87.2%`). Doubling `batchSize` to `50` did not fix collapse (`4/20` collapsed, `96.57%`). Marginal usage entropy alone (`0.15 -> 0`) removed sender collapse (`0/20`) but still left `1/20` receiver lock-in. Combining annealed conditional entropy (`0.15 -> 0`) and marginal usage entropy (`0.25 -> 0`) achieved `20/20` convergence on validation seeds (`runs/003b`) and `38/40` on fresh held-out evaluation seeds (`runs/004`, with `pair 10` and `pair 15` honestly retained at `87.11%`/`87.20%`).
3. **Rotating Community Speed Trade-Off:** At equal per-agent budget (15,000 episodes), $K=8$ rotating 3×3 communities reached lower seen-pair accuracy (`94.43%`) than isolated fixed pairs (`99.06%`) due to multi-partner non-stationarity.

---

## Data Scope, Limitations & Architecture

- **Data Scope:** All data is synthetically generated by deterministic PRNG simulations; zero personal data or external datasets are used. "I Guess" quiz history and optional in-browser mini-batch checkpoints stay strictly in browser `localStorage`.
- **Limitations:** Single discrete symbol per episode, memoryless episodes, tabular policies (no compositional attribute generalization or neural representation transfer), symmetric channel noise model only.
- **Files:** Core engine in [src/core/](src/core/), browser worker + `file://` fallback in [src/worker/](src/worker/), UI in [index.html](index.html) & [src/ui/](src/ui/), configs in [configs/](configs/), tests in [tests/](tests/), reproducible version bundles in [versions/](versions/).
