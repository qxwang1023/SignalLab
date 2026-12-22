# Changelog

All notable milestone changes to **SignalLab** are documented in this file.

## [0.3.0] - 2026-12-22
### Added
- **Full Experiment 2 (`runs/005_full`)**: Fixed isolated pairs vs Rotating 3×3 connected bipartite community (`K=4, 8`, `n=12` independent population group-pairs per condition, exact 15,000 episodes/agent, zero held-out edge leakage). Demonstrated strong zero-shot within-community transfer (`88.99%` at `K=8`, `48.82%` at `K=4`) alongside chance-level cross-community accuracy (`14.61%`, `12.23%`).
- **Full Experiment 3 (`runs/006`)**: Symmetric channel noise transition matrix `T(p)` study (`K=4, 8`, `n=12` independent pairs) verifying exact `12.50%` chaos bound at `p=(K-1)/K` and documenting the honest negative result that noise-training cannot outperform clean bijections on a memoryless symmetric flip channel.
- **Round 4 Convention Inertia Diagnostic (`runs/007`)**: Diagnosed why swapped experts re-adapt far slower (`11.70%` at 5k ep) than novices (`94.45%`) as saturated-softmax vanishing gradients, verified by restoring plasticity via local L2 logit decay (`82.0%` at 5k, `99.5%` at 15k).
- **Full Real-Browser QA (`scripts/qa_browser.py`)**: 18/18 checks passed in Headless Chrome over `file://` at both `1440×900` and `390×844` (zero overflow, zero console errors, zero I Guess spoilers, keyboard 1–8/Esc, JSON round-trip & malformed rejection, 2 genuine screenshots in `assets/`).
- **Bilingual Documentation**: [README.md](README.md), [README.zh-CN.md](README.zh-CN.md), and unified SVG charts in `reports/charts/`.

### Fixed
- Added explicit `[hidden] { display: none !important; }` rule in `src/ui/styles.css` so flex panels (`#guess-panel`) remain strictly hidden until activated; aligned Receiver grid cleanly to top of card; added dedicated `importedBadge` status pill for imported JSON snapshots.
- Optimized Python parity loop in `scripts/signallab_py.py` (~3× speedup) while preserving `2.776e-17` bit-for-bit parity with Chrome V8 JS.

## [0.2.0] - 2026-12-22
### Added
- **Round 2 Ablation Studies (`runs/002`, `runs/003`, `runs/003b`)**: Diagnosed Round 1 saddle-point failure (`lr=0.35`), exposed vanilla symbol collapse (`5/20` teams at `lr=8.0`), documented neutral `batchSize=50` negative result, and locked combined annealed conditional (`0.15->0`) + marginal usage (`0.25->0`) entropy regularization (`20/20` convergence on validation seeds).
- **Full Experiment 1 (`runs/004`)**: 20 independent seed pairs per `K ∈ {2, 4, 8}` (`60` pairs / `120` teams) on fresh held-out seeds with independent 4,000-episode Monte Carlo verification and re-adaptation curves at `0/50/200/1000/2000/5000` episodes.
- **Offline Interactive Web Lab**: `index.html`, `src/ui/`, `src/worker/`, plus `report.py` & `report.cjs`.

## [0.1.0] - 2026-12-22
### Added
- Shared UMD zero-dependency core engine (`src/core/`), 13 Chrome V8 JS unit tests + Python parity (`2.776e-17`), resumable CLI runner (`experiment.py`, `experiment.cjs`), and verified milestone archive `versions/001/`.
