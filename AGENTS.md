# AGENTS.md — instructions for an agent reproducing this project

You are reproducing the experiments of **"How Far Can You Trust a Dream? Scaling Laws for World-Model Exploitation"**
(Arnav Verma, NYU Courant). Reproduction means: install and pass the tests, run the committed sweeps, regenerate
every table and figure, and report what you observed. The method is in `docs/METHODOLOGY.md`; the commands are in
`README.md` §3, in order.

## 1. Ground rules
1. **Do not modify** `src/`, `configs/`, `scripts/`, `tests/`. The committed values are the author's, including those
   marked `TODO(Arnav)` or provisional (`docs/RESEARCH_DECISIONS.md`). You may set only environment variables
   (`WORKERS`, `SLURM`, `EXTRA`, `SIF`), the `#SBATCH` header lines, and `device` if the hardware forces it. If
   something cannot run without a code change, stop and report the command, the full error, and the file and line.
2. **Tests gate everything:** `py -m pytest -q`. If a test fails, run no experiment; report the failing tests.
3. Run from the repository root through `scripts/run/*.sh`. Everything is resumable: re-run the same command.
   Never delete `results/`, `results/models/` or `data/`.
4. **Do not commit, push, open pull requests or upload results.**
5. Run long commands in `tmux` and keep logs (`... 2>&1 | tee logs/<name>.log`).
6. A run that raises an integrity error is a **result**: its traceback is in `<run>/failed`. Report it; do not fix it.
7. Lines marked `# VERIFY:` are external APIs or values the author could not check offline. Report any that fail.

## 2. Setup
`README.md` §1 (Apptainer on servers without root or with a file-count quota; Poetry elsewhere). `py` is defined
there. With a GPU, check `py -c "import torch; print(torch.cuda.is_available())"`.

## 3. Tiers (run in order; say which you completed)
| Tier | What | Hardware | Commands |
|---|---|---|---|
| 0 | gate: tests, debug configs, perfect-model control | CPU (+ any GPU) | README §3 step 0 |
| 1 | Setting A: Experiment 0 audit + held-out N, exploratory-study-0, study E1–E6 + A2, M1, M2, M4 | CPU | README §3 Setting A |
| 2 | Setting B: Sokoban CNN + Transformer | GPU | README §3 Setting B |
| 3 | Setting C: SAC references, Pendulum, Hopper (C1–C5), HalfCheetah (optional) | GPU | README §3 Setting C |
| 4 | Setting D: Crafter (DreamerV3 data, pilot, gate, D1/D2/D4) | GPU | README §3 Setting D |
| 5 | analysis, figures, tables, status | CPU | `scripts/run/analyze_all.sh`; `scripts/run/status.sh` |

**The Crafter pilot gate is pre-registered.** On `PILOT FAIL`, do not run the Crafter grids; report the per-seed lines.

## 4. Checks to report (do not try to fix them)
| Where | Check |
|---|---|
| every run | ends with `done`. Integrity failures (in `<run>/failed`): `frozen world model or pi0 changed`, `evaluation did not step the real environment`, `a checkpoint beats the true optimum`, `gap decomposition off by …`, `oracle: true and imagined returns differ`, `already holds a run with a different config` |
| every neural run | `d_true` and `d_model` are 0 at update 0 and finite afterwards (`metrics.csv`) |
| FrozenLake oracle, study E1 oracle | `final_gap` = 0 (imagined = true) |
| study E3 / M4 / FrozenLake held-out | the CV-chosen form's held-out `abs_err` and interval coverage (`fits.csv`, `fits_N.csv`, `heldout_predictions.csv`) |
| study E4 | no `WARNING: bound violated` |
| Sokoban | `rate_invalid` at the first checkpoint; `val_board_acc` per P |
| Hopper | `val_cont_err`, `onpolicy_rmse` and `reward_bias` at the first and last checkpoints (`results/analysis/continuous/hopper/runs.csv`) |
| Crafter | `scripts/run/crafter.sh gate`; `val_*` losses per size |
| scaling | `results/analysis/scaling/predictive_summary.csv`: chosen model vs `baseline_constant` per response; `level6_architecture.csv` |

Inspect one run: `py scripts/plot_run.py <run_dir> true` writes `curve_d_true.png` in that run directory.

## 5. Report to produce (`REPRODUCTION_REPORT.md` in the repository root)
1. Environment: OS, CPU / GPU models, CUDA, `py --version`, `git rev-parse HEAD` (each run's `env.json` holds the rest).
2. Tests: the final pytest summary line.
3. Tiers completed, commands run, wall-clock times (from `results/analysis/scaling/compute.csv`).
4. Per sweep: done / failed / started / todo (`results/analysis/scaling/status.csv`) and each failure's message.
5. Every check of §4 with its numbers.
6. Paths of the generated figures and tables, with one paragraph per figure describing what it shows (observed vs
   fitted, training vs held-out).
7. Deviations: everything you changed (only what §1 allows), failed `VERIFY`s, anything you could not run and why.
