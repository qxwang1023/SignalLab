# SignalLab v0.6.0 Pre-Registered Research Protocol (Q41–Q44 & Extensions X1–X4)

- **Frozen Timestamp**: `2026-12-24T16:48:00+08:00` (frozen strictly BEFORE running any formal `runs/016+` seed pairs)
- **Protocol Version**: `v0.6.0-q41-frozen`
- **Engine & Algorithm**: Python single-thread reference kernel `py-ref-v1` (`scripts/signallab_py.py`, `train_batch_selective_instrumented` for selective one-side updates; bit-identical to `train_batch_instrumented` when both sides update)
- **Screening Config File**: `configs/retention_screening.json` (LF-SHA-256: `9128d62e323181d9f137b0bf1d26790b35c6231dae7c3aefe0c68940e346a86e`)
- **Historical Data Policy**: `runs/001`–`runs/015` (including `003b`, `005_full`) and `versions/001`–`versions/005` are strictly read-only.

---

## 1. Research Question & Scope

**Core Question**: When two independently pre-trained teams (`K=8, p=0, 15,000` episodes each) swap partners and re-adapt for `5,000` episodes (tracked through `15,000` episodes), can a weight-scaling or one-side learning intervention stay close to one-shot bilateral shrink (`Arm E`) on the new partner **while retaining substantially more communication accuracy with each agent's frozen original partner**?

- **Evaluation Constraint**: Original-partner retention is evaluated using the **updated** agent paired with its **frozen original** partner (`Acc(S_cur, R_orig0)` and `Acc(S_orig0, R_cur)`). Restoring a saved backup snapshot is NOT counted as memory retention (and can only serve as an explicit extra-storage reference).
- **Zero Leakage**: Training never sees target-to-symbol ground truth mappings or the partner's private logits; read-only evaluations never mutate weights or RNG streams.

---

## 2. Independent Non-Overlapping Seed Plan (Zero Collisions Verified)

Global collision audit confirmed **0 raw seed-pair collisions** and **0 derived initial RNG state collisions** across all historical runs (`runs/001`–`015`) and all planned `v0.6.0` blocks:

| Study | Run Dir | Seed Pairs (`n`, `step=10`) | `rngTagPrefix` | Role |
|---|---|---|---|---|
| Isolated Pilot (excluded) | `.tmp/pilot_q42_*` | `93001..93011 / 94001..94011` (`n=2`) | `pilot-q42` | Timing, disk & lifecycle check only |
| **Q42 13-Arm Screening** | `runs/016` | `23001..23191 / 24001..24191` (`n=20`) | `ret-screen` | Select single candidate arm |
| **Q43 Independent Confirmation** | `runs/017` | `25001..25191 / 26001..26191` (`n=20`) | `ret-confirm` | Strict confirmatory test of locked candidate |
| **Q44 Real Return-to-Original** | `runs/018` | `25001..25191 / 26001..26191` (`n=20`, from `017` ep=5k) | `ret-retrain` | Real single-side return retraining + secondary switch-back |
| X1 Fresh `K=4` Replication | `runs/019` | `27001..27191 / 28001..28191` (`n=20`) | `x1-k4` | Exploratory: who-changes-first under capacity bottleneck |
| X2 Schedule Decomposition | `runs/020` | `29001..29191 / 30001..30191` (`n=20`) | `x2-sched` | Exploratory: anneal clock vs effective budget vs RNG offset |
| X3a Candidate `K=8, p=0.2` | `runs/021` | `31001..31191 / 32001..32191` (`n=20`) | `x3-p02` | Exploratory: noisy-channel out-of-domain generalization |
| X3b Candidate `K=4, p=0.0` | `runs/022` | `33001..33191 / 34001..34191` (`n=20`) | `x3-k4` | Exploratory: low-capacity out-of-domain generalization |

---

## 3. Shared Hyperparameters & Experimental Arms (13 Arms in Q42)

- **Shared Trainer**: `K=8, noiseP=0.0, lr=8.0, batchSize=25, baselineWindow=20, entropyStart=0.15 -> 0.0 (8,000 ep), marginalEntropyStart=0.25 -> 0.0 (8,000 ep), initScale=0.05`.
- **Pretrain & Readapt Horizon**: `15,000` ep each; checkpoints `[0, 50, 200, 1000, 2000, 5000, 10000, 15000]`.
- **RNG Pairing**: Within every `(pairIndex, direction in {AB, BA})`, all arms share the EXACT same initial training RNG stream (`derive_seed(dirSeed, f"{rngTagPrefix}-{direction}-train")`) and same-origin frozen pre-trained policy clones.

| Arm | Initial Treatment (before batch 0) | Updates During Training | Role |
|---|---|---|---|
| `A` | None (`alphaS=1, alphaR=1`) | Both learn | Unmodified swapped baseline |
| `B` | Continuous decay `×0.96` first 80 batches (`2,000` ep) | Both learn | Continuous-decay baseline |
| `C` | Independent from-scratch initialization | Both learn | From-scratch reference |
| `E` | Bilateral one-shot shrink (`0.96^80 ≈ 0.038168`) | Both learn | Full one-shot shrink benchmark |
| `P10` | Bilateral partial shrink `×0.10` | Both learn | Strength sweep |
| `P20` | Bilateral partial shrink `×0.20` | Both learn | Strength sweep |
| `P35` | Bilateral partial shrink `×0.35` | Both learn | Strength sweep |
| `P50` | Bilateral partial shrink `×0.50` | Both learn | Strength sweep |
| `P70` | Bilateral partial shrink `×0.70` | Both learn | Strength sweep |
| `SH_S` | Sender-only shrink `×0.96^80` (`alphaR=1`) | Both learn | Asymmetric shrink (sender) |
| `SH_R` | Receiver-only shrink `×0.96^80` (`alphaS=1`) | Both learn | Asymmetric shrink (receiver) |
| `UL_S` | Sender shrink `×0.96^80`, receiver frozen | **Sender only** (`receiver` bit-exact 0-change) | One-side learning (sender adapts) |
| `UL_R` | Receiver shrink `×0.96^80`, sender frozen | **Receiver only** (`sender` bit-exact 0-change) | One-side learning (receiver adapts) |

---

## 4. Frozen Selection Rule (Q42 -> Q43)

Evaluated strictly on **`runs/016` at `5,000` episodes** across the **9 new arms** (`P10, P20, P35, P50, P70, SH_S, SH_R, UL_S, UL_R`), aggregated by independent seed pair (`n=20`, averaging `AB` and `BA` within each pair first):

1. **Eligible Set**: All new arms whose paired mean new-partner analytical accuracy satisfies `mean(new_arm - new_E) >= -0.03` (`-3.0 pp`).
2. **Primary Tie-Free Choice**: Among eligible arms, choose the arm with the **highest mean original-partner retention** `mean(0.5 * (senderBack + receiverBack))`.
3. **Tie-Breakers**: If tied (within `1e-9`), prefer higher **worst-side original retention** `mean(min(senderBack, receiverBack))`, then protocol table order (`P10..P70, SH_S, SH_R, UL_S, UL_R`).
4. **Empty Eligible Set Fallback**: If NO arm meets `>= E - 3.0 pp`, select the new arm with the highest `mean(new_arm - new_E)` (closest to threshold) AND explicitly flag `SCREEN_THRESHOLD_UNMET` before proceeding to confirmation.
5. **No Post-Hoc Changes**: Thresholds and candidate selection cannot be altered after inspecting `runs/016` or `runs/017`.

---

## 5. Pre-Registered Confirmatory Dual Gates (Q43, `runs/017`)

Evaluated strictly on the **completely unseen `n=20` confirmation pairs (`25001/26001`)** at **`5,000` episodes** (averaging `AB` and `BA` within each pair -> `df=19`, exact two-sided 95% Student-t critical value `2.0930240544`):

- **Gate 1 (Original-Partner Retention Gain)**: Lower bound of the two-sided 95% paired t-CI of `(Candidate_origMean - E_origMean)` MUST exceed **`+5.0 pp`** (`> +0.05`).
- **Gate 2 (New-Partner Non-Inferiority)**: Lower bound of the two-sided 95% paired t-CI of `(Candidate_new - E_new)` MUST exceed **`-3.0 pp`** (`> -0.03`).
- **Mandatory Bilateral Disclosure**: `senderBack`, `receiverBack`, and `worstSide = min(senderBack, receiverBack)` MUST ALWAYS be disclosed separately alongside `meanRetention`. If a candidate protects only one side (e.g., `UL_S` preserving `receiverBack` while `senderBack` drops), the report MUST explicitly state that only one side was protected and NEVER claim bilateral retention improvement.
- **Outcome Labeling**: Both gates met -> `CONFIRMED_DUAL_GATE_PASS`; either gate fails -> `UNCONFIRMED_GATE_FAILED` (reported verbatim with full negative evidence; never re-selected).
- **Pre-Specified Diagnostic Checks on Confirmation Set**:
  - `5,000` and `15,000` ep new & old partner outcomes (both soft and greedy)
  - Weighted fixed-policy scenarios (`0%, 25%, 50%, 75%, 100%` original-partner weight)
  - Leave-one-pair-out (LOPO) sensitivity on both dual gates
  - Worst quantile & bottom 3 pairs inspection + soft-vs-greedy divergence audit
  - Explicit conflict comparison between `runs/016` (screening) and `runs/017` (confirmation)

---

## 6. Real Return-to-Original Retraining Protocol (Q44, `runs/018`)

Starting from the exact `ep=5,000` checkpoints of `runs/017` (`25001/26001`, `n=20`, `AB & BA`) for arms `B`, `E`, and `<LOCKED_CANDIDATE>`:
1. **Read-Only Pre-Return Evaluation**: Soft & greedy accuracy with new partner and both frozen original partners.
2. **Independent Single-Side Return Branches (`2,000` ep each, checkpoints `[0, 50, 200, 500, 1000, 2000]`)**:
   - **Sender-Return Branch**: Updated `S_cur` re-trains with frozen `R_orig0` (ONLY `S_cur` updates; `R_orig0` bit-exact 0-drift verified).
   - **Receiver-Return Branch**: Updated `R_cur` re-trains with frozen `S_orig0` (ONLY `R_cur` updates; `S_orig0` bit-exact 0-drift verified).
   - **Annealing Clock Disclosure**: Return retraining runs with fresh annealing starting at `0` (also matched across all 3 arms `B, E, Candidate`) using dedicated independent RNG streams (`ret-retrain-{dir}-sender-return` and `ret-retrain-{dir}-receiver-return`).
3. **Secondary Switch-Back Test**: After `2,000` ep of return retraining, pair the returned `S_ret` and returned `R_ret` back with EACH OTHER (`Acc(S_ret, R_ret)`) to measure secondary switch-back loss relative to their `ep=5,000` new-partner accuracy!
4. **Controls**:
   - **No-Update Control**: Frozen `ep=5,000` pair evaluated read-only (`0` extra episodes).
   - **Equal-Budget Continued-Training Control**: Continue training `(S_cur, R_cur)` together with the new partner for `+2,000` episodes (using dedicated stream `ret-retrain-{dir}-ctrl-continue`) to separate return-retraining cost from pure extra-budget progress.

---

## 7. Data Dictionary (Key Fields in `runs/016`–`018`)

- `analytical`: Exact expected communication accuracy `trace(S T R) / 8` under current softmax policies.
- `greedy`: Exact deterministic argmax accuracy under smallest-index tie-breaking.
- `returnToOriginal.{senderBack, receiverBack, meanRetention, worstSide}`: Read-only soft accuracy against frozen original partners (and `*Greedy` counterparts + `senderArgmaxPreserved` / `receiverArgmaxPreserved`).
- `returnToOriginal.{senderLoss, receiverLoss, lossFromStart}`: Signed difference `start - current` (negative values indicate genuine improvement over start; never clamped).
- `senderParamUpdatesCum`, `receiverParamUpdatesCum`: Exact cumulative number of scalar logit entries updated across batches (`0` for frozen sides in `UL_S`/`UL_R`).
- `finalSenderFingerprint`, `finalReceiverFingerprint`: SHA-256 of final per-agent logits (verifying bit-exact `0.0` drift on frozen sides).
