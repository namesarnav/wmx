# Presentation runbook (Dec 10)

Nothing here has been executed or validated: the code is written but untested until you run it. Run from the
repository root. On the servers: `export SIF=$PWD/env/wmx.sif` (every `scripts/run/*.sh` then runs inside the
container); `py` below means `apptainer exec --bind $PWD $SIF env/venv/bin/python`. Put long jobs in tmux and pipe
output to `logs/`. Every sweep is resumable: re-run the same command and finished runs are skipped; a failed run has
no `done` file and is retried.

Status at any time: `scripts/run/presentation.sh status` → `results/analysis/presentation/status.csv` (state,
runs done/total, outputs present, resume command per experiment). Plans: `py scripts/presentation.py plan core`.

## 0. Gate (Nov 30)
```bash
git fetch && git reset --hard origin/main
py -m pytest -q tests/test_exact.py tests/test_study.py tests/test_presentation.py tests/test_sokoban_wm.py
scripts/run/presentation.sh tier debug 2>&1 | tee logs/pres_debug.log    # every debug config; failures do not stop it
scripts/run/frozenlake.sh oracle 2>&1 | tee logs/fl_oracle.log           # FrozenLake perfect-model control
```
Pass criteria: tests pass; every debug run writes `done`; the oracle runs end with `done` (they raise
`oracle: true and imagined returns differ` otherwise). Record the debug runtimes (`run.json` in each run directory).

## 1. FrozenLake validation (Dec 1, CPU)
```bash
scripts/run/frozenlake.sh audit  2>&1 | tee logs/fl_audit.log
scripts/run/frozenlake.sh verify 2>&1 | tee logs/fl_verify.log
scripts/run/frozenlake.sh n_heldout 2>&1 | tee logs/fl_heldout.log     # the only essential rerun: 120 untouched runs
scripts/run/frozenlake.sh audit  2>&1 | tee logs/fl_audit2.log         # scores held-out predictions and forms
```
Reused without reruns: every Experiment 0 metric (recomputed from `metrics.csv`). Regenerated in memory only: 6 runs
for the KL and reproduction check (no policies were saved in Experiment 0).

## 2. Mazes (Dec 2–3, CPU; m1, m2 and m4 are independent: different servers)
```bash
scripts/run/presentation.sh m1 2>&1 | tee logs/m1.log
scripts/run/presentation.sh m2 2>&1 | tee logs/m2.log
scripts/run/presentation.sh m4 2>&1 | tee logs/m4.log
scripts/run/presentation.sh m4_largeN 2>&1 | tee logs/m4_largeN.log    # ONLY after m4 wrote fits_N.csv
```

## 3. Sokoban CNN (Dec 3–7, GPU)
```bash
scripts/run/sokoban_cnn.sh debug  2>&1 | tee logs/cnn_debug.log
scripts/run/sokoban_cnn.sh screen 2>&1 | tee logs/cnn_screen.log       # CNN1: read total_s in its run.json
# size the pilot from the measured screening time before launching it (27 runs; P = 1M is the slowest column)
scripts/run/sokoban_cnn.sh pilot  2>&1 | tee logs/cnn_pilot.log        # CNN2
scripts/run/sokoban_cnn.sh analyze                                    # CNN3 (re-run any time; uses finished runs)
scripts/run/sokoban_cnn.sh horizon 2>&1 | tee logs/cnn_horizon.log     # CNN4 (extended)
scripts/run/sokoban_cnn.sh errors  2>&1 | tee logs/cnn_errors.log      # CNN5 (extended; no training)
scripts/run/sokoban_cnn.sh heldout 2>&1 | tee logs/cnn_heldout.log     # optional, after the pilot analysis is frozen
```
Multiple GPUs on one machine: `WORKERS=2 scripts/run/sokoban_cnn.sh pilot`. SLURM (NYU Torch): fill the `VERIFY`
lines in `scripts/slurm/array_gpu.sbatch` (account, partition, GPU type), export `SIF`, then
`SLURM=1 scripts/run/sokoban_cnn.sh pilot` (one array task per run). Models are cached under
`results/models/sokoban_wm/` and reused by the horizon and error experiments; two runs needing the same model wait on
a file lock rather than training it twice.

## 4. Transformer (Dec 6, extended) and Pendulum (Dec 7, full; optional)
```bash
scripts/run/sokoban_cnn.sh tf_debug && scripts/run/sokoban_cnn.sh tf_screen   # measure: autoregressive decoding is slow
scripts/run/sokoban_cnn.sh tf_pilot && scripts/run/sokoban_cnn.sh analyze
scripts/run/continuous.sh pendulum debug && scripts/run/continuous.sh pendulum pilot && scripts/run/continuous.sh pendulum analyze
```

## 5. Figures (Dec 8; re-run whenever something finishes)
```bash
scripts/run/presentation.sh figures      # results/analysis/presentation/figures/*.{pdf,png,json} + index.csv
```
Missing inputs are drawn as MISSING panels with the command that produces them; no synthetic data is ever drawn.

## Runtime measurements to collect (nothing is estimated here)
| What | Where |
|---|---|
| tabular seconds per run (setup / optimise / evaluate) | `run.json` of any `results/runs/presentation/*` run |
| FrozenLake audit, verify | wall time of the commands |
| CNN screening: data, model training, PPO, evaluation, peak GPU memory | `results/runs/sokoban_wm/screen/*/run.json` |
| model training time per (N, P) | `results/models/sokoban_wm/*/train.json` (`train_s`) |
| Transformer screening | `results/runs/sokoban_wm/tf_screen/*/run.json` |
| Pendulum | `results/runs/pendulum/*/*/run.json` |

## Schedule (target, not a guarantee)
| Day | Work |
|---|---|
| Nov 30 | gate tests, debug tier, FrozenLake oracle |
| Dec 1 | FrozenLake audit, verify, n_heldout, audit again |
| Dec 2 | m1, m2, start m4 |
| Dec 3 | finish m4, m4_largeN; CNN debug and screening |
| Dec 4 | validate the CNN pipeline, measure runtime, start the pilot |
| Dec 5 | continue the pilot, `analyze`, preliminary figures |
| Dec 6 | CNN horizon, Transformer screening if feasible |
| Dec 7 | remaining CNN configurations; Pendulum if resources permit |
| Dec 8 | consolidate, statistics, figures, limitations |
| Dec 9 | freeze results, tables, figure index |

## Parallelism
Independent at once: FrozenLake (any CPU server) · m1 · m2 · m4 (one CPU server each) · CNN pilot (GPU).
Ordered: m4 → m4_largeN; audit → n_heldout → audit; cnn debug → screen → pilot → (analyze, horizon, errors, heldout);
tf_debug → tf_screen → tf_pilot. Optional: horizon, errors, heldout, Transformer, Pendulum.

## Fallback order
Defer Pendulum → Transformer expansion → CNN horizon → shrink the CNN grid (keep several N and P) → fewer procedural
mazes (keep replication and held-out tests). Never drop: correct metrics, perfect-model controls, independent
evaluation, held-out tabular validation, honest uncertainty.
