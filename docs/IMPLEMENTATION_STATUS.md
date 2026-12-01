# Implementation status against the master prompt (updates/prompt.md)

**Written ≠ validated.** No component has been executed in development: no test result, runtime or experimental
result is claimed. "written" = code and configs exist; "partial" = part of the requirement is implemented;
"missing" = not implemented.

| Area (master prompt §) | Status | Where / what remains |
|---|---|---|
| Experiment 0 preserved and audited (§4) | written | `scripts/fl_audit.py`; originals hashed in `manifest.json`; `scripts/analyze.py` kept to regenerate its tables |
| Configs, datasets, registry, logging (Phase 1, §39, §46–49) | written | frozen dataclass configs (`config.py`), nested cached datasets with metadata, `run_id` (config hash), `env.json`, `git.txt`, `failed` tracebacks, duplicate-config detection, atomic cache writes. The flat YAML + sweep system is kept instead of Hydra (adapt, not replace). |
| Exact tabular: values, occupancy, PG, best-of-K, gap decomposition, ε*obs, controls (§14, §27) | written | `exact.py`, `train/tabular.py`, `train/frozenlake.py` (oracle control) |
| A1 data, A3 optimisation, A4 horizon | written | study E3, E6-opt, E4 (`configs/study/`) |
| A2 estimator structure | written | `configs/study/a2.yaml`: prior strength × prior mean (uniform / local / self) |
| A5 controlled errors and coverage (§25–26) | written | `matched()` (M1), M2 coverage, E2 injection |
| Procedural and held-out mazes (§24) | written | `envs/maze.py`, E6, M4. Alternative-route counts are not computed. |
| Theoretical bounds (§28) | written | `B_bound`, `H_eps`, E4; labelled "supplied formulas, verification pending" |
| Sokoban CNN + Transformer + PPO, invalid states (§15) | written | `models/grid_wm.py`, `policies/ppo.py`, `train/sokoban_wm.py`, `configs/sokoban_wm/` |
| Constrained-decoding ablation (§15) | missing | `invalid: terminate` and `decode: sample` exist; structural decoding constraints do not |
| B1–B5 full grids (N to 1M, P 10k–1M, H to 50) | config only | pilot grids written; full grids are edits of the sweep files |
| Setting C: ensemble + SAC on synthetic data, Pendulum, Hopper, HalfCheetah (§16) | written | `train/continuous_wm.py`, `configs/{pendulum,hopper,halfcheetah}/`, C1–C5 sweeps, termination head, deterministic-mean and ensemble-size ablations, on-policy error diagnostics |
| Setting D: Crafter RSSM + imagination actor-critic (§17) | written | `models/rssm.py`, `train/{crafter,imagination}.py`, D1/D2/D4 sweeps, D5 diagnostics, paired evaluation worlds. Multi-step latent error on held-out sequences is not computed. |
| True-simulator references (normalisation, behaviour policies) | written | `train/baselines.py` (SAC), `scripts/scaling.py reference` |
| Scaling forms (§30–32) | written | `analysis/study.py` (N forms), `analysis/scaling.py` (joint N×P incl. interaction, ΔG(d), decomposition, horizon forms with saturation and interactions) |
| Held-out levels 1–6 (§34) | written | levels 1–3 from sweep `held_out` flags, 4 within-run extrapolation, 5 held-out mazes (M4, E6), 6 zero-shot / shared-exponent / specific (`scripts/scaling.py`) |
| Statistics (§35–36) | written | cluster and hierarchical (environment → seed) bootstrap, CV form selection on training configurations, MAE / RMSE / out-of-sample R² / coverage, constant and validation-loss baselines, censoring counts |
| Normalisation and collapse (§37–38) | written | `normalize`, `collapse_score`; predictive collapse uses training-only α |
| Figures (§54) | written | `scripts/scaling.py plot` (figures 1–5, 7–9), mechanistic figure 6 from `scripts/study.py` (E2, M1) and presentation M2; presentation figures `scripts/presentation.py` |
| Tables, LaTeX (§55) | written | `scripts/scaling.py tables` (fits, prediction, normalised, compute, status, configurations) |
| Compute reporting (§53) | written | `run.json` timings, peak GPU memory, synthetic transitions per second; `scripts/scaling.py compute` (measured values only) |
| Execution infrastructure (§50–52) | written | `scripts/sweep.py` (local workers, SLURM arrays, `--manifest`, `--after` dependencies), `scripts/slurm/chain.sh`, `analysis.sbatch`; account / partition / GPU type are VERIFY placeholders |
| Optional dependency groups (§45) | partial | extras `mujoco` and `crafter`; the core (tabular) still installs torch |
| Unit tests (§56–58) | partial | exact math, tabular study, presentation, Sokoban, continuous, Crafter, scaling, infrastructure. Missing: finite-difference policy-gradient check for the neural code, continuous-policy log-probability tests |
| Mixed precision, gradient accumulation (§51) | missing | full precision everywhere (evaluation precision never reduced) |
| Documentation (§61–62) | written | `docs/METHODOLOGY.md`, `docs/RESEARCH_DECISIONS.md`, `README.md` (commands) |
