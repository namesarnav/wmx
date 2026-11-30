# Presentation runbook (Dec 10)

Every command is for you to run; nothing here has been executed. Run from the repository root with
`export SIF=$PWD/env/wmx.sif` on the servers. `py` below means
`apptainer exec --bind $PWD $SIF env/venv/bin/python`. Long jobs go in tmux, with output piped to `logs/`.

Status at any time: `scripts/run/presentation.sh status` (writes `results/analysis/presentation/status.csv` with
resume commands). Every sweep is resumable: re-run the same command and finished runs are skipped.

## 0. Gate (Nov 30)
```bash
git fetch && git reset --hard origin/main
py -m pytest -q tests/test_exact.py tests/test_study.py tests/test_presentation.py
scripts/run/presentation.sh tier debug 2>&1 | tee logs/pres_debug.log     # tabular debug; neural entries say SKIP until built
scripts/run/frozenlake.sh oracle 2>&1 | tee logs/fl_oracle.log            # FrozenLake perfect-model control (15 runs)
```
Check: the oracle runs end with `done` (a run raises `oracle: true and imagined returns differ` otherwise).

## 1. FrozenLake metric validation (Dec 1)
```bash
scripts/run/frozenlake.sh audit  2>&1 | tee logs/fl_audit.log        # reconcile, observed metrics, horizon, forms
scripts/run/frozenlake.sh verify 2>&1 | tee logs/fl_verify.log       # regenerates 6 runs: reproduction + KL checks
scripts/run/frozenlake.sh n_heldout 2>&1 | tee logs/fl_heldout.log   # 120 untouched runs (the only essential rerun)
scripts/run/frozenlake.sh audit  2>&1 | tee logs/fl_audit2.log       # scores held-out predictions and forms
```
Reuse vs rerun: every Experiment 0 metric is recomputed from the saved `metrics.csv` (no policies were saved, so the
KL check regenerates 6 deterministic runs in memory). The only new runs are `n_heldout` (confirmatory) and `oracle`.

## 2. Controlled and procedural mazes (Dec 2–3), CPU; can run in parallel on different servers
```bash
scripts/run/presentation.sh m1 2>&1 | tee logs/m1.log      # 360 + 40 + 15 runs, analysis -> results/analysis/presentation/m1
scripts/run/presentation.sh m2 2>&1 | tee logs/m2.log      # 25 runs -> .../m2 (topology, coverage, TV, contribution maps)
scripts/run/presentation.sh m4 2>&1 | tee logs/m4.log      # 375 runs -> .../m4 (fits on training mazes, held-out mazes)
# only after m4 finished and its fits_N.csv exists (fits frozen):
scripts/run/presentation.sh m4_largeN 2>&1 | tee logs/m4_largeN.log   # 50 runs at N = 300,000, re-analysis
```
Runtime: measure it from the debug tier first (`run.json` per run has setup/optimise/evaluate seconds).

## 3. Sokoban CNN (Dec 3–7), GPU
Built in Stage B; commands are added here then.

## Schedule (target, not a guarantee)
| Day | Work |
|---|---|
| Nov 30 | gate tests, debug tier, FrozenLake oracle |
| Dec 1 | FrozenLake audit, verify, n_heldout, audit again |
| Dec 2 | m1, m2, start m4 |
| Dec 3 | finish m4, m4_largeN; CNN screening |
| Dec 4 | validate the CNN pipeline, measure runtime, start the CNN pilot |
| Dec 5 | continue CNN, analyse finished runs |
| Dec 6 | CNN horizon, Transformer screening if feasible |
| Dec 7 | remaining CNN; Pendulum if resources permit |
| Dec 8 | consolidate, statistics, figures, limitations |
| Dec 9 | freeze results, tables, figure index |

Fallback order if short on time: defer Pendulum → Transformer expansion → CNN horizon → shrink the CNN grid (keep
several N and P) → fewer procedural mazes (keep replication and held-out tests). Never drop: correct metrics,
perfect-model controls, independent evaluation, held-out tabular validation, honest uncertainty.
