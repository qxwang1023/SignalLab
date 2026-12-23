# Changelog

All notable milestone changes to **SignalLab** are documented in this file.

## [0.4.0] - 2026-12-23
### Added
- **Versioned Compute Engines & Full Historical Parity (`Q14`, `runs/008`)**: Explicitly separated `py-ref-v1` (canonical summation order + fast inline integer Mulberry32, default), `py-fast-v2` (compatible with historical `runs/005_full`–`007`), and `js-core-v1` (`src/core/trainer.js`). Verified full 60-pair retraining in `runs/008` matches all **240/240** `AA/BB/AB/BA` values of historical `runs/004` to `max |diff| = 0.000e+00`, and documented cross-engine frozen-matrix (`1.39e-17`) vs long-trajectory libm/V8 divergence in `reports/q14_verification.json`.
- **Run Identity Binding & Report Validation (`Q15`)**: `experiment.py` atomically writes `run_manifest.json` (`effectiveSpec`, `planHash`, engine provenance) before batch 0, refuses overwriting non-empty directories without `--resume`, refuses modifying legacy unmanifested historical runs, and refuses `--resume` on any result-affecting drift with field-level diff and zero file modification. `report.py` validates input existence, non-empty records, algorithm-version homogeneity, and completeness before staging and atomically writing outputs (failures never overwrite existing reports).
- **Independent Paired Forgetting Study (`Q19`, `runs/009`)**: Fresh non-overlapping `n=20` seed pairs (`11001..11191 / 12001..12191`, `K=8`, bidirectional AB & BA averaged per pair, shared per-direction initial RNG state independent of method label). Early local logit decay (`×0.96`/batch for first 2,000 ep) beat standard re-adaptation by **`+66.21 ± 4.58 pp`** at 5,000 ep (`81.07%` vs `14.86%`, 95% CI `[+61.64, +70.79] pp`, `20/20` positive) and **`+57.58 ± 4.92 pp`** at 15,000 ep (`99.54%` vs `41.96%`, `20/20` positive). Added `reports/forgetting_pairs.csv`, `reports/charts/forgetting_paired.svg`, and dedicated Web Lab tab.
- **Unified Environment Check, Regression Tests & Master Acceptance (`Q16`, `Q20`)**: Added `scripts/check_env.py`, `tests/test_regressions_q14_q15_q16.py`, `scripts/qa_browser_v04.py` (covering `file://` desktop + mobile `390×844` and temporary `127.0.0.1` HTTP Web Worker), and `scripts/verify_all.py`. Archived and clean-directory-restored `versions/003/`.

### Fixed
- **CLI Entrypoint Bugs (`Q16`)**: Fixed `report.cjs` line-6 block-comment syntax error (`runs/*/results.json`), replaced hardcoded single-mode dispatch in `experiment.cjs` with strict CLI validation and delegation to authoritative `experiment.py` / `report.py` (configurable via `SIGNALLAB_PYTHON`).
- **Swapped Re-Adaptation State & Milestones (`Q17`)**: Switching `AB ↔ BA` now destroys stale re-adaptation clones and switches actual policies (`S_B/R_A` or `S_A/R_B`); aligned `BA` seed derivation to `seedB*31 + seedA`; clamped stepping to hit exact milestones `0/50/200/1000/2000/5000` with zero overshoot and `0.00e+00` speed/pause-resume invariance; synchronized Screen 1 & Screen 2 on checkpoint rewind + language toggle without advancing `evalSampleRng` during pure render.
- **Blind Quiz, Browser Recovery & Input Validation (`Q18`)**: Suppressed sent-symbol/noise-flip alerts and locked Screen 2 codebook/matrix/replay/controls throughout blind quiz (verified at `p=0` and `K=8, p=0.875` guaranteed flip) with zero mutation of frozen weights, RNGs, or paused re-adaptation state; added authoritative in-memory fallback when `localStorage` throws `QuotaExceededError`; added uncommitted-request first-error recovery and `AB`/`BA` policy-ID preservation in `src/worker/`; enforced exact 2 MiB UTF-8 byte-size limit and finite numeric validation for all config/annealing fields, `seed = 0` support, immediate `K=8 → K=2` noise clamping, and compact `390×844` mobile first-screen layout.
- **Documentation Precision (`Q19`)**: Disclosed `runs/001` vs `runs/004` 2-pair seed overlap (with `n=18` sensitivity check), separated `runs/004`, `runs/007`, and `runs/009` into distinct tables, downgraded gradient attenuation explanation to a working hypothesis, fixed `0.04` decay rate comment in `scripts/analyze_readapt_inertia.py`, and distinguished theoretical noise optimum (`80.0%`/`50.0%`) from empirical (`79.68%`/`49.82%`).

## [0.3.0] - 2026-12-22
### Added
- **Full Experiment 2 (`runs/005_full`)**: Fixed isolated pairs vs Rotating 3×3 connected bipartite community (`K=4, 8`, `n=12` independent population group-pairs per condition, exact 15,000 episodes/agent, zero held-out edge leakage). Demonstrated strong zero-shot within-community transfer (`88.99%` at `K=8`, `48.82%` at `K=4`) alongside chance-level cross-community accuracy (`14.61%`, `12.23%`).
- **Full Experiment 3 (`runs/006`)**: Symmetric channel noise transition matrix `T(p)` study (`K=4, 8`, `n=12` independent pairs) verifying exact `12.50%` chaos bound at `p=(K-1)/K` and documenting the honest negative result that noise-training cannot outperform clean bijections on a memoryless symmetric flip channel.
- **Round 4 Convention Inertia Diagnostic (`runs/007`)**: Exploratory `n=10` AB-only diagnostic on slow swapped re-adaptation (`10.12%` default vs `81.98%` with `0.04`/batch local logit decay at 5k ep).
- **Full Real-Browser QA (`scripts/qa_browser.py`)**: 18/18 checks passed in Headless Chrome over `file://` at both `1440×900` and `390×844`.
- **Bilingual Documentation**: [README.md](README.md), [README.zh-CN.md](README.zh-CN.md), and unified SVG charts in `reports/charts/`.

### Fixed
- Added explicit `[hidden] { display: none !important; }` rule in `src/ui/styles.css`; aligned Receiver grid; added `importedBadge` status pill.
- Optimized Python parity loop in `scripts/signallab_py.py` (~3× speedup).

## [0.2.0] - 2026-12-22
### Added
- **Round 2 Ablation Studies (`runs/002`, `runs/003`, `runs/003b`)** and **Full Experiment 1 (`runs/004`)**.
- **Offline Interactive Web Lab**: `index.html`, `src/ui/`, `src/worker/`, plus `report.py` & `report.cjs`.

## [0.1.0] - 2026-12-22
### Added
- Shared UMD zero-dependency core engine (`src/core/`), 13 Chrome V8 JS unit tests + Python parity (`2.776e-17`), resumable CLI runner (`experiment.py`, `experiment.cjs`), and verified milestone archive `versions/001/`.
