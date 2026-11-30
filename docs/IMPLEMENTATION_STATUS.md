# Implementation status against the master prompt (updates/prompt.md)

Written ≠ validated: no component has been executed. "Exists" = code present before the presentation build;
"written" = added for the presentation (Nov 30); "missing" = not implemented.

| Area | Status | Where / remaining work |
|---|---|---|
| Experiment 0 preserved, audit (§4) | written | `scripts/fl_audit.py`; originals hashed in `manifest.json` |
| Exact tabular: values, occupancy, PG, best-of-K, gap decomposition, ε*obs, controls (§14, §27) | exists | `src/wmx/exact.py`, `train/tabular.py`; FrozenLake oracle written |
| A1 data, A3 optimisation, A4 discount horizon | exists | study E1–E4 (`configs/study/`) |
| A2 estimator structure | partial | Dirichlet a0 (E3) and FrozenLake fill rules exist; no dedicated, labelled A2 sweep yet |
| A5 controlled errors, coverage (§25–26) | written | `matched()` in `train/tabular.py`, M1 and M2 configs |
| Procedural mazes, held-out mazes (§24) | exists / written | `envs/maze.py`, E6, M4. Alternative-route counts not computed. |
| Theoretical bounds (§28) | exists | `B_bound`, `H_eps` in `exact.py`, E4; labelled "supplied formulas, verification pending" |
| Sokoban CNN + PPO, invalid states (§15) | written | `models/grid_wm.py`, `policies/ppo.py`, `train/sokoban_wm.py` |
| Sokoban Transformer (§15) | written | same pipeline, `arch: transformer` |
| Constrained-decoding ablation | missing | `invalid: terminate` and `decode: sample` exist; structural decoding constraints do not |
| B1–B5 full grids (N to 1M, P 10k–1M, H {1..50}) | config only | pilot grids written; full grids are config edits |
| Pendulum ensemble + SAC (§16) | written | `train/pendulum_wm.py` |
| Hopper / HalfCheetah under the master protocol | missing | the older MuJoCo pipeline (`train/vector.py`) exists but is not the synthetic-only SAC protocol |
| Crafter RSSM (§17) | exists (older protocol) | `train/crafter.py`; not re-audited against the master prompt |
| Scaling forms (§30–31) | written / exists | N forms incl. exponential, saturating, nonmonotonic; joint N×P (`NP_FORMS`); d forms in `D_FORMS` |
| Saturating d-form A(1−e^{−ad})−B(1−e^{−bd}), ΔG = a d^κ, decomposition model I − B | missing | not in `D_FORMS` yet |
| Joint horizon forms E(N,P,d,H) (§32) | missing | — |
| Held-out levels 1, 3, 5 (§34) | written | FrozenLake / M4 N, held-out mazes, optional Sokoban N |
| Held-out levels 2, 4, 6 | partial | E5 (within-run, level 4) exists for the tabular study only; levels 2 and 6 are missing |
| Hierarchical bootstrap (env × seed) | partial | cluster bootstrap over seeds or over mazes; no nested two-level resampling |
| Cross-environment normalisation, data collapse (§37–38) | missing | — |
| LaTeX tables (§55) | missing | — |
| Hydra-style config tree (§39) | not adopted | the existing flat YAML + sweep system is kept (adapt, not replace) |
| Experiment registry / unique run ids (§46) | partial | run directory = config fields + seed; config and git hash saved; no global registry file |
| Optional dependency groups (§45) | missing | single poetry environment / container |
| Unit tests (§56–58) | partial | written: `test_presentation.py`, `test_sokoban_wm.py`; missing: finite-difference PG check for the neural code, RSSM interfaces, continuous-policy log-prob tests |
