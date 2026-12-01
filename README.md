# How Far Can You Trust a Dream? Scaling Laws for World-Model Exploitation
Arnav Verma (https://namesarnav.com/) · New York University, Courant

A policy optimised only inside a frozen learned world model exploits the model's errors: imagined return keeps
rising while true return rises, peaks and falls. This project measures **how exploitation scales** with dataset size
N, model capacity P, optimisation pressure d = √KL(π‖π₀) and horizon H, in two settings, and whether the fitted
relationships predict held-out configurations. Method: [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

| Setting | Environment | World model | Policy optimiser | Hardware |
|---|---|---|---|---|
| **Maze** (exact) | two-route maze, FrozenLake-layout maze, procedural 12×12 mazes | tabular Dirichlet counts (exact evaluation, no noise) | exact policy gradient, best-of-K | CPU |
| **Sokoban** (neural) | Sokoban 6×6, 2 boxes | Qwen2.5 (0.5B, 1.5B) fine-tuned with LoRA as a text model: board + action → next board, reward, done | PPO in the frozen model | GPU (≥ 24 GB for 1.5B) |

> **Status.** Maze: code run on the servers; study E4 has results. Sokoban with Qwen: **written, not yet run** —
> start with the debug run (section 3) and expect first-run fixes. A CNN/Transformer Sokoban pilot was run before this
> version (models too accurate to show exploitation); that code is in git tag `pre-two-settings`.

## 1. Setup

**NYU / Courant servers (Apptainer; no root, file-count quota).** Clone onto scratch, not `$HOME`:
```bash
mkdir -p /scratch/$USER && cd /scratch/$USER
git clone https://github.com/namesarnav/wmx.git && cd wmx
export SIF=$PWD/env/wmx.sif          # put this line (absolute path) in ~/.bashrc; every script then runs in the container
scripts/run/setup.sh                 # pulls the container, installs into env/venv, runs the tests
```
**Any other Linux / macOS machine (Poetry, Python 3.11):** `scripts/run/setup.sh`.

`py` below means the project Python:
```bash
py() { if [[ -n ${SIF:-} ]]; then apptainer exec --nv --bind $PWD $SIF env/venv/bin/python "$@"; else poetry run python "$@"; fi; }
```
Update a server with `git fetch && git reset --hard origin/main`.

## 2. How running works
- Every experiment is a **sweep file** (`configs/<setting>/<sweep>.yaml`: a base config + a grid), run with
  `scripts/run/<script>.sh <experiment>`. A script without arguments lists its experiments.
- **Resumable:** a finished run writes `done` and is skipped; re-run the same command after any crash. A failing run
  writes its traceback to `<run>/failed`.
- **Parallelism:** `WORKERS=K` (default: all cores for CPU sweeps, one per GPU for GPU sweeps).
- **SLURM:** fill the `VERIFY` lines of `scripts/slurm/*.sbatch`, then prefix a command with `SLURM=1`.
- Run long commands in `tmux` with logs (`... 2>&1 | tee logs/<name>.log`). Do not type into a window that is
  running a sweep: Ctrl-C there ends the current sweep and the next command in the chain starts.
- Never delete `results/`, `results/models/` (cached world models) or `data/`.

## 3. Commands (in this order)

### Tests
```bash
py -m pytest -q                       # must pass before any sweep
```

### Maze (CPU)
```bash
scripts/run/study.sh all debug        # every maze experiment, small (minutes)
scripts/run/study.sh all              # e1 e2 e3 e4 e5 e6 a2 m1 m2 m4
scripts/run/study.sh m4_largeN        # held-out N = 300K on the training mazes (after m4)
scripts/run/tabular.sh controls       # exploratory-study-0 perfect-model / fixed-model controls
```

### Sokoban with Qwen (GPU)
```bash
scripts/run/sokoban.sh debug          # infrastructure check: downloads Qwen2.5-0.5B, a few steps
scripts/run/sokoban.sh screen         # one full run: read total_s in results/runs/sokoban/screen/*/run.json
scripts/run/sokoban.sh pilot          # N {1K, 3K, 10K} x Qwen2.5 {0.5B, 1.5B} x 3 seeds
scripts/run/sokoban.sh errors         # model error on the policies' own boards (no training)
scripts/run/sokoban.sh analyze
```

### Analysis (CPU; re-run whenever something finishes)
```bash
scripts/run/analyze_all.sh            # Sokoban report + scaling fits, figures, LaTeX, compute -> results/analysis/scaling/
scripts/run/status.sh                 # done / failed / started / todo for every sweep
```

### One configuration, one run
```bash
py scripts/sweep.py configs/sokoban/pilot.yaml --list        # plan: index, run dir, state
py scripts/sweep.py configs/sokoban/pilot.yaml --index 3     # run only that one
```

## 4. Outputs

| What | Where |
|---|---|
| one run: per-checkpoint metrics, config, run_id, git hash, env.json, run.json timings | `results/runs/<setting>/<sweep>/<run>/` |
| paired per-episode evaluation returns (Sokoban) | `<run>/evals.npz` |
| cached datasets / LoRA adapters / π₀ | `data/`, `results/models/` |
| maze tables + figures | `results/analysis/study/<exp>/`, `results/analysis/presentation/<exp>/` (m1, m2, m4) |
| Sokoban tables + figures | `results/analysis/sokoban/` |
| scaling fits, held-out predictions, figures, LaTeX, compute, status | `results/analysis/scaling/` |

## 5. Repository map

| Path | Contents |
|---|---|
| `src/wmx/exact.py` | exact tabular evaluation, policy gradient, best-of-K, gap decomposition, ε*obs, curve metrics |
| `src/wmx/envs/` | `maze.py`, `sokoban.py` (engine, BFS solver, grid encoding, board checks) |
| `src/wmx/models/text_wm.py` | Qwen + LoRA text world model behind a grid interface |
| `src/wmx/policies/ppo.py` | actor, critic, GAE, PPO |
| `src/wmx/train/` | `tabular.py` (maze), `sokoban.py` (Qwen Sokoban) |
| `src/wmx/analysis/` | candidate forms, held-out validation, scaling library |
| `scripts/` | `sweep.py`, `run.py`, `study.py` (maze analysis), `neural_report.py` (Sokoban analysis), `scaling.py`, `run/*.sh`, `slurm/` |
| `configs/` | `study/` and `presentation/` (maze sweeps; `presentation/splits.yaml` = fixed held-out splits), `sokoban/`, `exploratory-study-0/`, `maps/` |

| Doc | Contents |
|---|---|
| [METHODOLOGY](docs/METHODOLOGY.md) | question, definitions, hypotheses, controls, confounds |
| [RESEARCH_DECISIONS](docs/RESEARCH_DECISIONS.md) | specified / provisional / to-confirm decisions |
| [STUDY](docs/STUDY.md) | maze study E1–E6 in detail |
| [IMPLEMENTATION_STATUS](docs/IMPLEMENTATION_STATUS.md) | what is implemented and what is not |
| `AGENTS.md` | instructions for an automated agent reproducing the project |
