# SignalLab v0.7.0 Pre-Registered Research Protocol (`night-006`)

- **Protocol Version:** `v0.7.0-pre-reg-1`
- **Frozen Prior to Formal Data Generation:** `2026-12-24` (before any record in `runs/024+` is generated)
- **Baseline Codebase Commit:** `f7729ba3c9a98d844ea1aaf794dabce66fe46ba1` (`v0.6.0-rc`, hardened in Q46–Q48 prior to formal studies)
- **Algorithm Engine:** `py-ref-v1` (canonical summation order, inline Mulberry32 PRNG, `lr = 8.0`, `batchSize = 25`, `baselineWindow = 20`, `entropyStart = 0.15 -> 0.0` over `8,000` ep, `marginalEntropyStart = 0.25 -> 0.0` over `8,000` ep, `initScale = 0.05`)
- **Strict Read-Only Protection:** All historical runs `runs/001`–`runs/023` (including `003b`, `005_full`) and archived versions `versions/001`–`versions/006` remain byte-for-byte untouched. All new v0.7.0 formal runs begin at `runs/024`.

---

## 1. Core Metrics & Exact Aggregation Rules (Zero Ambiguity)

For every seed pair `i in {0..19}` and every swap direction `d in {AB, BA}` (where `AB` pairs Team A's sender with Team B's receiver and `BA` pairs Team B's sender with Team A's receiver):

1. **New-partner soft accuracy (`N`):** `Acc_analytic(S_active, R_active, p) = tr(S_active T(p) R_active) / 8`, computed with the exact noisy transition matrix `T(p)` (`T_ii = 1 - p`, `T_ij = p / (K - 1)` for `i != j`).
2. **Sender original-partner retention (`S`):** `Acc_analytic(S_active, R_orig_frozen, p)` against the sender's own frozen pre-swap receiver.
3. **Receiver original-partner retention (`R`):** `Acc_analytic(S_orig_frozen, R_active, p)` against the receiver's own frozen pre-swap sender.
4. **Mean bilateral retention (`M`):** `M = (S + R) / 2` computed inside direction `d`.
5. **Worst-side bilateral retention (`W`):** **`W = min(S, R)` computed strictly INSIDE direction `d` first**, then averaged across `AB` and `BA` to produce one pair-level observation `W_i = (W_{i,AB} + W_{i,BA}) / 2`, and finally aggregated across `n = 20` independent pairs!
   - **Prohibited shortcut:** Computing `min(mean(S), mean(R))` across directions or pairs is strictly forbidden and never used as `W`.
6. **Low-score risk metrics (chance floor `1/8 = 12.5%`):**
   - `pairMeanWLeChance`: number of pairs (`out of 20`) where `W_i <= 0.125`.
   - `anyDirWLeChance`: number of pairs (`out of 20`) where `min(W_{i,AB}, W_{i,BA}) <= 0.125`.
   - `totalDirsWLeChance`: number of directions (`out of 40`) where `W_{i,d} <= 0.125`.
   - Global worst single direction across all 40 directions, plus explicit worst-3 pair roster and initial pre-swap reverse compatibility.
7. **Statistical inference:** Two-sided **95% Student-t confidence intervals** on paired pair-level differences (`n = 20`, `df = 19`, `t_crit = 2.093024054408263`), evaluated at full `float64` precision. Neither 40 directions nor 320 targets are ever treated as independent samples.
8. **Strict zero-leakage & read-only evaluation:** Evaluation never consumes training RNG state and never passes old-partner private scores, oracle mappings, return-to-original scores, future data, or extra interactions into training (except in explicitly segregated, clearly labeled extra-access/extra-storage studies `backup` in Q52 and `Y3` old-partner rehearsal).

---

## 2. Seed Blocks & Global Zero-Collision Allocation (`n = 20`, `step = 10`, `i = 0..19`)

| Block | Run Slot | Seeds `A / B` (`+10i`) | Study Role | Shared Within Block / Independence |
|---|---|---|---|---|
| **I** | `runs/024` | `37001 / 38001` | **Q50 Formal Confirmatory Test:** `P50` vs `UL_S` | Disjoint from all `001–023`, pilots, and Blocks II–VI |
| **II** | `runs/025` | `39001 / 40001` | **Q51 Exploration & Selection:** 11 bilateral/unilateral arms | Disjoint screening set; selects at most 1 challenger |
| **III** | `runs/026` | `41001 / 42001` | **Q51 Independent Confirmation:** Locked Challenger (or `P50 vs UL_S` replication if none qualify) | Strictly disjoint unseen confirmation set; locked AFTER Block II, BEFORE Block III |
| **IV** | `runs/027`, `runs/028` | `43001 / 44001` | **Q52 Paired Return Probe + Budget-Matched Bilateral Return (`027`) & 3-Cycle Switching (`028`)** | `028` branches explicitly from `027`'s 5k states (same block, NOT separate independent pairs) |
| **V** | `runs/029` | `45001 / 46001` | **Q53 Low-Capacity Boundary (`K = 4, p = 0`, ceiling `50%`)** | Disjoint boundary study (reported separately) |
| **VI** | `runs/030` | `47001 / 48001` (+ `49001/50001` `n=4` chaos) | **Q53 Noisy Boundary (`K = 8, p = 0.2`, ceiling `80%`) + Chaos Invariant `p = (K-1)/K`** | Disjoint boundary study (reported separately) |
| **Y3** | `runs/031` | `51001 / 52001` | **Exploratory Y3:** 5% & 10% frozen old-partner rehearsal | Strictly exploratory extra-access study |
| **Y4** | `runs/032` | `53001 / 54001` | **Exploratory Y4:** Switch-length, anneal-clock & baseline sensitivity | Strictly exploratory sensitivity study |
| **Pilot** | `.tmp/pilot_q49_*` | `61001 / 62001` (`n=2`) | Isolated timing/equivalence/resume pilot (excluded from all stats) | Disposed after verification |

All seeds are checked programmatically by `scripts/audit_v070_seeds.py` against all historical runs `001–023`, `X3c` (`35001/36001`), pilots, and derived per-team/per-direction/per-stream seeds prior to formal execution.

---

## 3. Checkpoints & Shared Budget

- **Pretrain:** Both Team A and Team B independently train `15,000` episodes (`600` batches) under locked `py-ref-v1` hyperparameters.
- **Swap & Readaptation Checkpoints:** `0-` (pre-intervention), `0+` (post-intervention before step 1), `50, 200, 500, 1000, 2000, 3000, 5000, 15000`.
- **Single Primary Endpoint:** **`ep = 5,000`** (`200` batches post-swap). `ep = 15,000` (`600` batches) is secondary trend verification.
- **Raw Logits Saved for External Re-Computation:** Every arm saves exact `S` and `R` logit matrices at `ep = 0+`, `5,000`, and `15,000` (and frozen pre-swap originals `S_orig`, `R_orig` once per direction), enabling standalone external readers to recompute `N, S, R, M, W` and greedy maps directly from raw logits and `T(p)`!

---

## 4. Q50 Block I: Formal Confirmatory Test of `P50` vs `UL_S` (`runs/024`)

- **Arms (all sharing exact same pretrain states & per-direction training RNG):**
  - `A` (Swapped Standard, no shrink, both update)
  - `E` (Swapped One-Shot Full Shrink `×0.96^80` on both, both update)
  - `UL_S` (Sender `×0.96^80`, receiver frozen bit-exact, sender updates only)
  - `SH_S` (Sender `×0.96^80`, receiver untouched `×1.0`, both update)
  - `P35` (Both `×0.35` once at `0+`, both update)
  - **`P50`** (Both `×0.50` once at `0+`, both update) — **Locked Primary Candidate**
  - `P70` (Both `×0.70` once at `0+`, both update)
- **Single Primary Comparison:** **`P50 − UL_S`** at `ep = 5,000` (`n = 20`, `df = 19`). All other arm contrasts are strictly descriptive/secondary.
- **Dual Mean Confirmation Gates (BOTH required for `"average bilateral balance"` verdict):**
  - **Gate 1 (New-Partner Non-Inferiority):** `95% CI low(N_P50 − N_UL_S) > -3.0 pp` (`-0.03`)
  - **Gate 2 (Worst-Side Bilateral Gain):** `95% CI low(W_P50 − W_UL_S) > +5.0 pp` (`+0.05`)
- **Separate Low-Score Risk Check (BOTH required for `"passed low-score risk check"` badge):**
  - `pairMeanWLeChance(P50) <= 3 / 20`
  - `anyDirWLeChance(P50) < anyDirWLeChance(UL_S)`
  - Regardless of pass/fail, all low-score pairs and worst-3 pairs are displayed in full.
- **Secondary Outputs:** `M`, `S`, `R`, `P50 − E`, `P70 − P50`, pre-swap reverse initial compatibility, leave-one-pair-out (LOPO) gate stability across all 20 subsets, weighted decision tables (`w in {0%, 25%, 50%, 75%, 100%}`) under BOTH `M` and `W`, and failure conflict autopsy (checking whether both sides co-rewrote the same targets).

---

## 5. Q51 Block II (Screening, `runs/025`) -> Block III (Independent Confirmation, `runs/026`)

- **Block II Arms (`11` arms, `n = 20`, `39001/40001`):**
  - Baselines (excluded from challenger selection): `P50`, `UL_S`.
  - 9 Candidate Arms (with fixed registration index `regIdx` and disclosed extra storage floats per direction):
    1. `P35` (`sScale=0.35, rScale=0.35`, extra storage `0`)
    2. `P70` (`sScale=0.70, rScale=0.70`, extra storage `0`)
    3. `AS_35_65` (`sScale=0.35, rScale=0.65`, extra storage `0`)
    4. `AS_65_35` (`sScale=0.65, rScale=0.35`, extra storage `0`)
    5. `P45` (`sScale=0.45, rScale=0.45`, extra storage `0`)
    6. `P55` (`sScale=0.55, rScale=0.55`, extra storage `0`)
    7. `P60` (`sScale=0.60, rScale=0.60`, extra storage `0`)
    8. `ANCH_005` (`P50` init + local self-anchor pull `beta = 0.005` during `ep <= 5,000`, `beta = 0` after `5,000`; extra storage = `128` floats/dir = 1 own post-shrink logit matrix per agent)
    9. `ANCH_015` (`P50` init + local self-anchor pull `beta = 0.015` during `ep <= 5,000`, `beta = 0` after `5,000`; extra storage = `128` floats/dir)
- **Exact Self-Anchor Formula (Pre-Registered & Zero-Strength Verified):**
  - At `ep = 0+`, compute own post-shrink logits `Θ_S0 = 0.50 · Θ_S_orig`, `Θ_R0 = 0.50 · Θ_R_orig` locally inside each agent.
  - During `ep <= 5,000` (batches `1..200`), immediately after each standard `train_batch` gradient step:
    `Θ_S[t][m] = (1 - beta) * Θ_S[t][m] + beta * Θ_S0[t][m]`
    `Θ_R[m][t] = (1 - beta) * Θ_R[m][t] + beta * Θ_R0[m][t]`
  - During `5,000 < ep <= 15,000`, `beta = 0.0`.
  - **Zero-Strength Identity Check (`beta = 0.0`):** Must reproduce `P50` bit-for-bit (`max |diff| = 0.000e+00`) in the isolated pilot!
  - **Strict Locality:** Zero access to opponent logits, oracle bijection, or old-partner accuracy.
- **Frozen Selection Rule (Applied Strictly to Block II at `ep = 5,000` Before Opening Block III):**
  - A candidate qualifies iff ALL 3 hold at full precision:
    1. `mean(N_cand) >= mean(N_P50) - 0.01` (`-1.0 pp`)
    2. `mean(W_cand) >= mean(W_P50) + 0.02` (`+2.0 pp`)
    3. `anyDirWLeChance(cand) <= anyDirWLeChance(P50)`
  - Deterministic tie-breaking among qualifiers:
    `(1) higher mean(W) -> (2) fewer totalDirsWLeChance -> (3) higher mean(N) -> (4) smaller extraStorageFloats -> (5) smaller regIdx`.
- **Block III Confirmation (`runs/026`, `41001/42001`, locked AFTER Block II & BEFORE Block III):**
  - **If a unique challenger `C*` qualifies:** Run `[C*, P50, UL_S, E]`. Confirm `C*` beats `P50` iff `95% CI low(N_C* − N_P50) > -1.0 pp`, `95% CI low(W_C* − W_P50) > 0.0 pp`, `anyDirWLeChance(C*) <= anyDirWLeChance(P50)`, AND `pairMeanWLeChance(C*) <= pairMeanWLeChance(P50)`. Also report `C* − UL_S` under exact Q50 gates.
  - **If NO candidate qualifies:** Run `[P50, UL_S, E]` as a pre-registered independent replication of Block I (`P50 vs UL_S`), reported strictly separately from Block I (never pooled to rescue or cherry-pick).

---

## 6. Q52 Block IV: Return Mechanism, Budget-Matched Bilateral Return & 3-Cycle Switching (`runs/027` & `runs/028`)

1. **Part 1 (`runs/027`, Part 1 — Relearning vs Retention vs Snapshot Restoration):**
   - Branch from exact `5,000`-ep `UL_S` state (`43001/44001`, `n=20`), plus mirrored `UL_R` state.
   - 4 paired arms (`0 -> 2,000` ep, checkpoints `0-, 0+, 50, 200, 500, 1000, 2000`, fresh return clock starting at eff. ep 0, fresh baseline `0.125`, frozen original partner, read-only switch-back eval at every checkpoint):
     - `continue`: direct gradient training from 5k adapted agent.
     - `reshrink`: one-shot `×0.96^80` applied to returning agent before ep 1.
     - `fresh`: brand-new random returning agent (`initScale=0.05`, deterministic init seed) trained against the exact same frozen original partner on the exact same training RNG stream.
     - `backup`: exact frozen original agent snapshot restored (`64 floats` extra storage disclosed explicitly; zero training).
   - Executed on **2 independent return RNG streams** (`streamA` primary + `streamB` robustness check).
   - **Exact Normalized First-500-Ep Trapezoidal AUC Formula:**
     `AUC_500 = ((y_{0+} + y_{50})*50/2 + (y_{50} + y_{200})*150/2 + (y_{200} + y_{500})*300/2) / 500`
   - **Interpretive Guardrail:** If `reshrink − fresh` is near zero or negative on `AUC_500` and `2,000`-ep endpoint (even while beating `continue`), we report **faster relearning by removing saturation inertia**, NOT memory recovery! Time-to-80% and exact non-reacher counts are reported without ever dropping non-reachers.
2. **Part 2 (`runs/027`, Part 2 — Budget-Matched Bilateral Return):**
   - Arms: `P50`, `P70`, `UL_S`, plus locked Block III challenger (if distinct).
   - Compare:
     - `1k + 1k` bilateral return (`1,000` ep sender w/ frozen `R_orig` + `1,000` ep receiver w/ frozen `S_orig`, total `2,000` interactions, `40` updates/role) vs `2,000` ep continue (equal total interactions) AND `1,000` ep continue (equal `40` updates per role).
     - `2k + 2k` bilateral return (`4,000` total interactions, `80` updates/role) vs `4,000` ep continue (equal total interactions) AND `2,000` ep continue (equal `80` updates per role).
   - Read-only switch-back evaluation under ALL 3 combinations: `bothReturned`, `senderOnlyReturned`, `receiverOnlyReturned`.
3. **Part 3 (`runs/028` — 3-Cycle Repeated Switching `old <-> new`):**
   - Arms: `P50`, `P70`, `UL_S`, `E` (+ locked Challenger if distinct; + `UL_S_reshrink` explicitly labeled + `backup` extra-storage reference).
   - Starting from the 5,000-ep swapped state on `43001/44001`, run **3 full `Return(1k+1k=2k) -> New(2k)` cycles** (`12,000` post-5k episodes -> `17,000` cumulative post-swap episodes), paired against an **equal-total-budget no-return control** (`12,000` ep continuous new-partner training).
   - Report per-segment start, post-learning end, immediate switch-over instant, worst single segment across all 3 cycles, and cumulative accuracy across both `N` and `W`/`M`.

---

## 7. Q53 Blocks V & VI: Capacity & Noise Boundaries (`runs/029`, `runs/030`)

- **Block V (`runs/029`, `45001/46001`, `K = 4, p = 0`, theoretical ceiling `50%`):** `E, UL_S, P50` (+ locked Challenger if distinct).
- **Block VI (`runs/030`, `47001/48001`, `K = 8, p = 0.2`, theoretical ceiling `80%`, exact noisy `T(p)`):** `E, UL_S, P50` (+ locked Challenger if distinct), plus chaos invariant `p = (K - 1) / K` across `K in {2, 4, 8}` on `49001/50001` (`n = 4`) confirming exact `12.50%` analytical accuracy.
- Reported strictly separately from main `K = 8, p = 0` confirmation verdicts.
