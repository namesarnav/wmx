#!/usr/bin/env bash
# Setting D: Crafter, RSSM + imagination actor-critic, GPU. Usage: scripts/run/crafter.sh EXPERIMENT
#   dreamer   online DreamerV3 run (official JAX code, own venv in data/dreamerv3/.venv) -> data/crafter (offline data)
#   debug     minutes-long smoke test (needs data/crafter)
#   pilot     2 seeds, size s, N=100K, H=15; then run `gate`
#   gate      pre-registered pilot pass/fail rule (exit 0 = PASS). Do not run the grids unless it passes.
#   data      D1: N {50K,100K,300K,1M} at size s (largest N held out)
#   capacity  D2: size {xs,s,m,l} at N=300K (largest held out)
#   horizon   D4: H {5,10,15,30,50} at N=300K (one model per seed, --group 5)
#   grid      joint N x size x H (4 x 4 x 3 x 5 seeds, --group 3; held-out cells for joint extrapolation)
#   analyze   tables + figures of every finished sweep -> results/analysis/crafter/
# D3 (optimisation scaling) is the checkpoint sequence inside every run; D5 diagnostics are logged per checkpoint.
source "$(dirname "$0")/_common.sh"
C=configs/crafter
need_data() { [[ -f data/crafter/obs.npy ]] || { echo "data/crafter/obs.npy missing: run scripts/run/crafter.sh dreamer first" >&2; exit 1; }; }
case ${1:-} in
  dreamer)
    [[ -d data/dreamerv3 ]] || git clone --depth 1 https://github.com/danijar/dreamerv3 data/dreamerv3
    run='set -e; cd data/dreamerv3; [[ -d .venv ]] || python3.11 -m venv .venv; source .venv/bin/activate
      pip install -U -r requirements.txt crafter
      python dreamerv3/main.py --logdir ../dreamer_logdir --configs crafter --run.steps 1.1e6'  # VERIFY: flags
    if [[ -n ${SIF:-} ]]; then ctr bash -c "$run"; else bash -c "$run"; fi
    py scripts/convert_dreamer_replay.py data/dreamer_logdir/replay data/crafter ;;
  debug|pilot|data|capacity) need_data; sweep "$C/$1.yaml" gpu ;;
  horizon) need_data; sweep $C/horizon.yaml gpu --group 5 ;;
  grid)    need_data; sweep $C/grid.yaml gpu --group 3 ;;
  gate)    py scripts/pilot_gate.py results/runs/crafter/pilot ;;
  analyze) py scripts/neural_report.py analyze $(for s in pilot data capacity horizon grid; do
             [[ -d results/runs/crafter/$s ]] && echo $C/$s.yaml; done) --out results/analysis/crafter
           py scripts/neural_report.py plot --out results/analysis/crafter ;;
  *) usage ;;
esac
