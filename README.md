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

![SignalLab Mobile First-Screen Lab Bench 390x844](assets/screenshot_mobile_lab.png)

---

## Environment & Optional Dependencies

SignalLab cleanly separates its **zero-dependency offline web experience** from optional CLI research and browser-QA tooling:

| Capability | Requirement | Notes |
|---|---|---|
| **Offline Web Lab & Unit Tests** (`index.html`, `tests/browser-tests.html`) | Any modern browser | **Zero external dependencies.** Works over `file://` (main-thread time-sliced fallback) and `http://`/`https://` (single Web Worker with automatic first-error recovery). |
| **CLI Experiments & Core Tests** (`experiment.py`, `tests/test_core.py`) | Python 3.10+ (stdlib only) | No third-party packages required to run or resume experiments. |
| **Statistical Reports & SVG Charts** (`report.py`) | Python 3.10+ + `scipy` | `scipy.stats.t` provides exact 95% Student-t intervals (falls back to built-in exact table if SciPy is absent). |
| **Automated Real-Browser QA** (`scripts/qa_browser_v04.py`, `scripts/run_browser_tests.py`) | Local Chrome/Edge + Python `websocket-client` | Drives real Headless Chrome via CDP over both `file://` and temporary `127.0.0.1` HTTP. |
| **Node.js CLI Wrappers** (`experiment.cjs`, `report.cjs`, `tests/core.test.cjs`) | Optional Node.js 18+ | Wraps the authoritative Python CLI (configurable via `SIGNALLAB_PYTHON`) and executes JS core tests via `node --test`. |

Run `python scripts/check_env.py` at any time to verify which capabilities are active in your environment.

---

## Reproducibility: Three Distinct Levels

To avoid conflating different guarantees, SignalLab distinguishes three explicit workflows:

1. **Snapshot Loading (Immediate, Exact):** Opening [index.html](index.html) or importing a versioned JSON snapshot loads exact frozen logits and reproduces analytical and greedy accuracy immediately without retraining.
2. **Report Rebuild (Deterministic From Archived Runs):** Running `report.py` on saved `runs/*` directories deterministically rebuilds all CSVs, [reports/summary.json](reports/summary.json), SVG charts, and offline browser bundles (`data/*.js`), validating completeness, algorithm-version homogeneity, and uniqueness before writing atomically.
3. **Retraining From Seeds (Versioned Compute Cores):**
   - `py-ref-v1` (default Python core): restores exact canonical floating-point summation order while keeping fast integer inline Mulberry32 PRNG. Full 60-pair retraining in `runs/008` reproduces all **240/240** `AA/BB/AB/BA` values of historical `runs/004` to **`max |diff| = 0.000e+00`** (verified in [reports/q14_verification.json](reports/q14_verification.json)).
   - `py-fast-v2` (legacy Python core): preserves exact arithmetic order of historical `runs/005_full`, `runs/006`, and `runs/007`.
   - `js-core-v1` (browser/Node UMD core in [src/core/](src/core/)): matches `py-ref-v1` on frozen matrices to **`1.39e-17`** and on short 40-batch traces to **`2.78e-17`**, and matches macro statistics. Across long 600-batch (15,000-episode) trajectories, 1-ULP transcendental differences between C `libm` and V8 `Math.exp`/`Math.log` can branch discrete categorical samples (e.g., `K=4, pair 17`: `py-ref-v1` `AB = 31.52%` vs Chrome V8 `33.71%`; noisy 5,000-ep `K=8, p=0.2` agrees to `8.88e-16`). Bit-for-bit long-trajectory reproduction therefore requires matching both `engine` and `algoVersion`.

### Quick Commands

```bash
# 1. Check local environment capabilities
python scripts/check_env.py

# 2. Run master acceptance suite (distinguishes PASS / FAIL / NOT_EXECUTED)
python scripts/verify_all.py

# 3. Retrain into a fresh directory (historical runs/001..007 are strictly read-only)
python experiment.py --mode main --config configs/main.json --algo-version py-ref-v1 --run-dir runs/008 --minutes 10 --resume
python experiment.py --mode forgetting --config configs/forgetting.json --algo-version py-ref-v1 --run-dir runs/009 --minutes 10 --resume

# 4. Rebuild all 16 reports, charts, and offline browser bundles
python report.py --ablation-lr runs/002 --ablation-ac runs/003 --ablation-ac-extra runs/003b --main runs/004 --pop runs/005_full --noise runs/006 --forgetting runs/009
```

---

## Experiment Mechanics & Exact Formulas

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

- **Seed Overlap Disclosure:** Hyperparameter ablations (`runs/002`, `003`, `003b`) used completely disjoint validation seeds (`3001/4001..3091/4091`). Experiment 1 (`runs/004`, seeds `1001/2001..1191/2191`) shares its first 2 pairs (`1001/2001`, `1011/2011`) with the Round 1 smoke baseline (`runs/001`, `lr=0.35`). Excluding those 2 overlapping pairs (sensitivity check on the remaining $n=18$ pairs at $K=8$) yields essentially identical results: own-partner mean **`98.88%`**, cross-team mean **`8.41%`**.
- **Statistical Precision on Cross-Team Mean:** At $K=8$, the 95% CI for cross-team accuracy across all 20 pairs is **`2.45%–12.70%`**, which includes the `12.5%` chance floor (as expected for random 8-symbol bijections with expected overlap $1/8 = 12.5\%$). Individual pairs span `0.05%` to `37.38%` (`pair 3` aligned 3/8 symbols by chance; `pair 6` & `pair 16` aligned 2/8).
- **Concrete Real Collision Example (Pre-registered Canonical Pair `1001/2001`, $K=8$):** Both teams independently reached >99.5% own-partner accuracy (`AA = 99.56%`, `BB = 99.54%`), yet cross-team accuracy fell to **`0.07%`** (`AB = 0.07%`, `BA = 0.06%`). For `Vermilion · Striped Diamond`, Team B sends `Symbol 8 (M8)` with **99.88%** confidence (own receiver decodes correctly at **99.84%**), while Team A assigned `M8` to `Teal · Dotted Square` (**99.78%**). Under swap `B → A`, Team A picks the wrong object (**99.85%**) and assigns only **0.03%** to the true target.

### 2. Re-Adaptation Speed & Independent Paired Forgetting Study (`runs/004`, `runs/007`, `runs/009`)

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

- **Paired Validation Summary (`runs/009`):** Across all 20 fresh non-overlapping pairs, **20/20** pairs showed positive gain at 5,000 episodes (median `+64.83 pp`, IQR `10.61 pp`, range `+46.52` to `+85.52 pp`, 95% Student-t CI `[+61.64, +70.79] pp`) and **20/20** at 15,000 episodes (median `+53.12 pp`, IQR `18.72 pp`, range `+43.58` to `+74.40 pp`).
- **Mechanism Interpretation (Working Hypothesis):** A plausible mechanism—to be tested directly via full gradient-norm instrumentation in future work—is that strongly peaked pre-trained softmax distributions ($p \approx 0.998$, single-action factor $1 - p \approx 0.002$) attenuate early REINFORCE updates on swapped conventions. Local logit decay (`×0.96`/batch for the first 2,000 episodes, with zero reset or partner peeking) relaxes those peaked distributions back toward near-uniform plasticity (`14.00%` at 2,000 ep) and enables rapid recovery (`81.07%` at 5,000 ep; `99.54%` at 15,000 ep), while still trailing novices at 5,000 episodes (`91.48%`).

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
- **Honest Negative Result:** Under symmetric memoryless symbol flip noise, a perfect noiseless bijection achieves the exact theoretical single-symbol optimum $\frac{\min(K,8)}{8}(1-p)$ (`80.00%` at $K=8, p=0.2$; `50.00%` at $p=0.5$). Empirically, our clean-trained soft-policy pairs closely approach this optimum (`79.68%` at $p=0.2$; `49.82%` at $p=0.5$). Training directly under noise cannot exceed the theoretical bound (`78.72%` at $p=0.2$) and incurs gradient-variance degradation under heavy noise (`45.79% ± 1.27%` at $p=0.5$).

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
