# Implementation status

"written" = code and configs exist; "run" = executed on the servers; "missing" = not implemented.

| Area | Status | Where / what remains |
|---|---|---|
| Configs, sweeps, run registry, resumable runs, failure records, SLURM | written, run | `config.py`, `scripts/sweep.py`, `utils.start_run`, `scripts/slurm/` |
| Maze: exact values, occupancy, PG, best-of-K, gap decomposition, ε*obs | written, run | `exact.py`, `train/tabular.py` |
| Maze study E1–E6, A2, M1, M2, M4 | written; E4 run | `configs/study/`, `configs/presentation/`, `scripts/run/study.sh`, `scripts/study.py` |
| Maze theoretical bounds | written | `B_bound`, `H_eps`, E4 (supplied formulas, verification pending) |
| Sokoban environment, BFS data, board checks, PPO, paired evaluation, error diagnostics | written, run (with the CNN model) | `envs/sokoban.py`, `train/sokoban.py`, `policies/ppo.py`, `scripts/neural_report.py` |
| Sokoban Qwen + LoRA world model | **written, not run** | `models/text_wm.py`; run `scripts/run/sokoban.sh debug` first |
| Sokoban true-simulator (noise-floor) control | missing | needed to separate exploitation from evaluation noise |
| Constrained decoding for the text model | missing | unparseable generations end the episode instead |
| Scaling forms, CV selection, hierarchical bootstrap, held-out levels 1–5, normalisation, collapse, LaTeX | written | `analysis/`, `scripts/scaling.py` |
| Tests | written | `tests/`; the Qwen end-to-end test runs only with `WMX_QWEN_TEST=1` (downloads Qwen2.5-0.5B) |
