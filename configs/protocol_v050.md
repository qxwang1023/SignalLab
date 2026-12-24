# SignalLab v0.5.0 Pre-Registered Mechanism & Retention Study Protocol

- **Protocol Version:** `v0.5.0-q34-7arm`
- **Frozen Timestamp:** `2026-12-24T13:59:35+08:00` (locked strictly BEFORE viewing any formal `runs/011` results)
- **Authoritative Config:** [`configs/forgetting_mechanisms.json`](forgetting_mechanisms.json)
- **Config SHA-256 (Raw & LF):** `a0032f28f6fcd1258c9dfbf148de2f5172391b9b5c6c40015b4c83ae776bb8be`
- **Compute Core:** `py-ref-v1` (`scripts/signallab_py.py`, canonical summation order + deterministic Mulberry32)
- **Seed Range & Collision Audit:** `K = 8`, `noiseP = 0.0`, `n = 20` fresh pairs `A = 15001 + 10i`, `B = 16001 + 10i` (`i = 0..19`). Verified **0 collisions** across all 40 seeds and 200 derived streams against all historical runs (`runs/001`–`010`) and planned extension blocks (`17001/18001`, `19001/20001`, `21001/22001`).
- **Pilot Check (Excluded From Formal Analysis):** 2 non-formal pairs (`99001/99501`, `99011/99511`) verified ~7.0s/pair runtime, interrupt/resume (`newly_run=1, skipped=1, total=2`), idempotency (`+0`), `ep=2000` RNG sync across all 7 arms, and bit-identical clean-dir replay.

---

## 1. Research Questions

1. **One-Shot Shrink vs Continuous Decay:** Can continuous early logit decay (`×0.96` per batch for 80 batches = 2,000 ep, Arm **B**) be replaced by a single initial logit shrink (`×0.96^80 ≈ 0.03816` once before batch 0, Arm **E**) so swapped pre-trained teams adapt faster to a new partner?
2. **Independent Replication & Explicit Delay Decomposition:** Does the 1,000-ep lead of swapped teams under continuous decay (`B − D`) replicate on fresh unseen seeds, and how much of the 5,000-ep gap between continuous decay (`B`, `D`) and fresh standard training (`C`) is accounted for by an explicit 2,000-ep frozen delay (Arm **G**, compared alongside diagnostic `C(3,000)` without assuming equivalence)?
3. **Return-to-Original-Partner Cost & Gradient Signal vs Noise:** When swapped agents are returned read-only to their frozen original partners, which strategy (`A`, `B`, `E`) retains more original communication? And how much of the early batch gradient norm increase represents true expected reward gradient signal versus Monte Carlo sampling noise?

---

## 2. Seven-Arm Experimental Matrix (Per Pair × Both Directions `AB` and `BA`)

All 7 arms within `(pair, direction)` share the **exact same pre-scheduled training RNG stream** (`rngTag = "mech-{dir}-train"`; arm name NEVER enters seed derivation). Pretraining uses `15,000` episodes per team (`lr = 8.0`, `batchSize = 25`, `baselineWindow = 20`, conditional entropy `0.15 -> 0` and marginal entropy `0.25 -> 0` over `8,000` episodes). Frozen original teams remain strictly unmodified.

| Arm | Initial Policy | Intervention | Purpose |
|---|---|---|---|
| **A** | Swapped frozen `(S_i, R_j)` | Standard REINFORCE | Swapped baseline |
| **B** | Bit-identical clone of **A** | Pre-batch multiply `×0.96` for first 80 batches (`0..2,000` ep) | Replication of continuous decay |
| **C** | Fresh random init (`mech-{dir}-scratch-init`) | Standard REINFORCE (+ extra diagnostic checkpoint `ep = 3,000`) | Fresh baseline & learning-age reference |
| **D** | Bit-identical clone of **C** | Same continuous decay as **B** | Replication of novice decay cost |
| **E** | Bit-identical clone of **A** | Single pre-batch-0 multiply `×0.96^80`, then standard REINFORCE | Test one-shot shrink vs continuous decay |
| **F** | Bit-identical clone of **C** | Single pre-batch-0 multiply `×0.96^80`, then standard REINFORCE | Exclude universal fresh-init benefit of one-shot shrink |
| **G** | Bit-identical clone of **C** | Frozen `0..2,000` ep (consumes aligned `3*B` uint32 draws/batch, baseline & weights unchanged); then standard REINFORCE with annealing clock starting from `0` (`effectiveEpisodes`) | Explicit training-delay control |

- **Checkpoints:** `[0, 50, 200, 1000, 2000, 5000, 10000, 15000]` (plus `3000` extra diagnostic on Arm **C**).
- **One-Shot Boundary Note:** `ep = 0` records exact pre-shrink values (identical across `A/B/E` and across `C/D/F/G`); Arms **E** and **F** additionally record `postShrinkBeforeLearning` (post-`×0.96^80`, before batch 0). Matching `0.96^80` only matches cumulative contraction in the absence of learning updates, NOT per-step weights during training.
- **Delay Alignment Note:** Because `noiseP = 0` and `K = 8`, every batch consumes exactly `3 * 25 = 75` uint32 RNG draws regardless of policy, so all 7 arms (`A`–`G`) reach `display_ep = 2,000` with bit-identical `trainRngState`. Comparing `G(display 5,000 / effective 3,000)` against `C(3,000)` separates RNG-stream offset from effective learning age and does not assume identical trajectories.

---

## 3. Pre-Specified Statistical Plan & Decision Rules

- **Statistical Unit:** Always **$n = 20$ independent seed pairs** (every difference is computed per direction `AB` and `BA` first, then averaged within each pair; NEVER `n = 40`). Two-sided 95% Student-t CI (`df = 19`).
- **Single Primary Endpoint:** **`5,000`-episode analytical accuracy difference `E − B`** (Swapped One-Shot Shrink minus Swapped Continuous Decay).
  - Prior direction expectation: **open** (positive, negative, or uncertain).
  - **Pre-specified practical relevance threshold:** **`±2.0 percentage points`** (`±0.02`).
    - `ci95Low > +2.0 pp` -> clear practical improvement of **E** over **B** at 5,000 ep.
    - `ci95High < −2.0 pp` -> clear practical regression of **E** relative to **B** at 5,000 ep.
    - CI crossing `−2.0` or `+2.0 pp` -> report **uncertain relative to the ±2 pp practical threshold** (never claim equivalence without a separate pre-registered TOST bound).
- **Secondary Endpoints:**
  1. `E − B` at 15,000 ep; `B − C`, `E − C`, `D − G` at 5,000 & 15,000 ep; `G(5,000)` vs `C(3,000)`.
  2. Continuous 2×2 interaction `(B − A) − (D − C)` and one-shot 2×2 interaction `(E − A) − (F − C)` at 5,000 & 15,000 ep.
  3. Return-to-original-partner read-only retention on Arms **A, B, E** at all 8 checkpoints (sender-back `(S_cur, R_orig)`, receiver-back `(S_orig, R_cur)`, mean retention, and loss from `ep = 0`).
  4. Independent replication of `B − D` at 1,000 ep and observational pair-level correlation `r(initial swapped accuracy, B − D at 1,000 ep)`.
- **Exploratory & Mechanism Endpoints (Q35):**
  - Tail-case symbol collapse counts (`activeSymbols < 8` at `usage > 2%`, `greedy < 1.0`) at 15,000 ep.
  - Independent read-only gradient diagnostics on `runs/010` and `runs/011` (`A`–`F`): exact expected reward gradient norm `‖E[g_rew]‖₂`, sampled `‖g_rew‖₂`, conditional sampling-error RMS `sqrt((E‖g_1‖² − ‖E[g_1]‖²)/B)`, cosine similarity & effective projection onto `E[g_rew]`, 1-step analytical `ΔJ`, and split-branch decomposition (shrink-only, reward-only, entropy-only, combined).

---

## 4. Data Dictionary (`runs/011/results.json`)

- Per-record top-level: `pairIndex`, `seedA`, `seedB`, `pretrainCross`, `arms`, `checkpoints`, `extraControlCheckpoints`, `primaryDiffEB5000`, `directions.{AB,BA}`.
- Per-direction: `dirSeed`, `sharedRngTag`, `sharedInitialRngState`, `swappedInitFingerprint`, `scratchInitTag`, `scratchInitSeed`, `scratchInitFingerprint`, `arms.{A..G}`.
- Per-checkpoint point: `episodes` (display), `effectiveEpisodes`, `annealEpisodes`, `baselineLen`, `rngState`, `analytical`, `greedy`, `senderEntropyNats`, `receiverEntropyNats`, `weightedReceiverEntropyNats`, `logitL2Norm`, `symbolUsage` (length K), `activeSymbols` (`> 2%`), `effectiveSymbols`, `greedySenderMap`, `greedyReceiverMap`, `batchesInInterval`, `rewardGradNorm`, `entropyGradNorm`, `decayDeltaNorm`, `policyStepNorm` (interval batch means over `(prev_ep, ep]`, strictly separate from instantaneous state metrics), plus `returnToOriginal.{senderBack, receiverBack, meanRetention, senderLoss, receiverLoss, lossFromStart}` for `A, B, E`.

---

## 5. Frozen Extension Addenda (Pre-Registered Before Launching `runs/012`–`015`)

- **Frozen Timestamp:** `2026-12-24T14:21:00+08:00` (strictly before executing `runs/012`–`015`; discovery study `runs/011` remains untouched and NEVER merged with extension addenda).
- **Reporting Rule:** Every extension is reported separately as an independent addendum alongside its own 95% Student-t CI (`df = 19`) and any conflicts with `runs/011` are surfaced explicitly.

| Extension | Target Dir | Config & Raw/LF SHA-256 | Design & Question | Exit Criterion |
|---|---|---|---|---|
| **B1** | `runs/012` | [`configs/ext_g2_anneal.json`](ext_g2_anneal.json)<br>`9a0d8cdb070a4748af95b3d04bf10553dcc83c811c4163166c3be8224c7af7ea` | `K=8, p=0, n=20` (`15001/16001`, `rngTagPrefix="mech"`, arms `G, G2`). Verify `G` matches `runs/011` `G` to `0.000e+00`; isolate annealing-clock shift via `G2 − G` at 5k (same delay, same RNG segment, same scratch init & baseline; only `annealEpisodes` follows display episode `2,000..15,000` in `G2`). | 20/20 complete + idempotent `+0` + `G` exact match `0.000e+00` to `011` |
| **B2** | `runs/013` | [`configs/ext_replication.json`](ext_replication.json)<br>`36b5f708bf7bbe8614cca50e24a132dfbef3625ccdfc8e5247e0c65cf6212d48` | `K=8, p=0, n=20` completely fresh non-overlapping pairs (`17001/18001`, `rngTagPrefix="mech-repl"`, arms `A, B, C, D, E`). Independent replication of primary `E − B @ 5k` (±2 pp threshold), `B − D @ 1k` + observational `r`, and return-to-original retention `A/B/E`. Reported strictly separately from `runs/011`. | 20/20 complete + idempotent `+0` + full validator PASS |
| **B3a** | `runs/014` | [`configs/ext_k4_boundary.json`](ext_k4_boundary.json)<br>`66bdf493442194035d85119961202f95cf4a27210a94741c9cf86c7cbe47e63c` | `K=4, p=0, n=20` fresh pairs (`19001/20001`, `rngTagPrefix="mech-k4"`, arms `A, B, C, D, E`). Low-capacity boundary (theoretical ceiling `50.0%`). Tests whether one-shot shrink `E` vs continuous decay `B` and return-to-original trade-off generalize under 2-to-1 symbol compression. | 20/20 complete + idempotent `+0` + full validator PASS |
| **B3b** | `runs/015` | [`configs/ext_noise_p02.json`](ext_noise_p02.json)<br>`e568b4054d1da1389a9e1a06e2eb95c76fabec31173b112bfdae60e985310b73` | `K=8, p=0.20, n=20` fresh pairs (`21001/22001`, `rngTagPrefix="mech-p02"`, arms `A, B, C, D, E`). Noisy-channel boundary (exact analytical ceiling `80.0%`). Paired with exact `T(p)` noisy-channel gradient diagnostics (`reports/run015_gradient_diagnostics.json`) and explicit measurement of whether conditional noise draws cause RNG divergence across arms. | 20/20 complete + idempotent `+0` + `T(p)` diagnostics + RNG alignment audit |
