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
| **Statistical Reports & SVG Charts** (`report.py`) | Python 3.10+ (stdlib only; `scipy` optional) | Built-in exact incomplete-beta 95% Student-t matches `scipy.stats.t` to `5.77e-15`; runs cleanly even under `python -S`. |
| **Automated Real-Browser QA** (`scripts/qa_browser_v041.py`, `scripts/run_browser_tests.py`) | Local Chrome/Edge + Python `websocket-client` | Drives real Headless Chrome via CDP over both `file://` and temporary `127.0.0.1` HTTP (including real download/upload, touch mobile, AXTree, and intercepted Worker failure). |
| **Node.js CLI Wrappers** (`experiment.cjs`, `report.cjs`, `tests/core.test.cjs`) | Optional Node.js 18+ | Validates flags and delegates to the authoritative Python CLI (`SIGNALLAB_PYTHON`); executes standalone JS core tests via `node --test`. |

Run `python scripts/check_env.py` at any time to verify which capabilities are active in your environment.

---

## Reproducibility: Three Distinct Levels

To avoid conflating different guarantees, SignalLab distinguishes three explicit workflows:

1. **Snapshot Loading (Immediate, Exact):** Opening [index.html](index.html) or importing a versioned JSON snapshot loads exact frozen logits and reproduces analytical and greedy accuracy immediately without retraining.
2. **Report Rebuild (Deterministic From Archived Runs):** Running `python report.py` (or `node report.cjs`) on archived `runs/*` directories deterministically rebuilds all **18** deliverables (16 baseline files + 2 Q27 factorial study files: CSVs, [reports/summary.json](reports/summary.json), SVG charts, and offline browser bundles `data/*.js`), using a single statistical source recomputed from raw direction arrays, unified manifest/record validation, and transactional staging with automatic rollback on failure.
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

# 3. Verify archived runs (read-only) vs retrain from scratch into TRULY EMPTY new directories
python scripts/verify_q14_full.py
python scripts/verify_repro_integrity.py
python experiment.py --mode main --config configs/main.json --algo-version py-ref-v1 --run-dir runs/repro_main_new --minutes 10
python experiment.py --mode forgetting --config configs/forgetting.json --algo-version py-ref-v1 --run-dir runs/repro_forgetting_new --minutes 10
python experiment.py --mode forgetting_factorial --config configs/forgetting_factorial.json --algo-version py-ref-v1 --run-dir runs/repro_factorial_new --minutes 10

# 4. Rebuild all 18 reports, SVG charts, and offline browser bundles (default includes runs/009 & runs/010)
python report.py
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

#### Table 2e: Direct Measured Gradient Norms, Decay Updates & Policy Entropy (`runs/010`, interval means across $n=20$ independent pairs)

| Checkpoint | Condition | `‖logits‖₂` | Sender `H(S)` (nats) | Reward Grad `‖g_rew‖₂` | Entropy Grad `‖g_ent‖₂` | Decay Update `‖Δ_dec‖₂` | Policy Step `‖lr·g‖₂` |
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
  - **Direct Measurements vs Bounded Interpretation:** The 2×2 interaction by itself only establishes that early decay helps swapped pre-trained pairs far more than from-scratch pairs. Direct gradient-norm instrumentation in Table 2e adds measured evidence within this tabular softmax REINFORCE setting: without decay, `swapped_standard` begins at `‖logits‖₂ = 31.27`, `H(S) = 0.019 nats`, and exhibits ~43–85× smaller early reward-gradient norms (`‖g_rew‖₂ = 0.0010–0.0020` vs `0.0854–0.0864` in `scratch_standard`). Pre-batch decay (`‖Δ_dec‖₂ = 1.23 → 0.14`) contracts `‖logits‖₂` down to `2.93` by 2,000 episodes, coinciding with restored entropy (`H(S) = 2.035 nats`) and reward-gradient magnitude (`‖g_rew‖₂ = 0.0886`), whereas on fresh policies the same decay holds `‖logits‖₂` near `2.53` (vs `8.94` for `scratch_standard`), delaying early protocol formation. These findings are strictly scoped to tabular softmax REINFORCE on this 8-object task.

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
