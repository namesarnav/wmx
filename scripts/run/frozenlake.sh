#!/usr/bin/env bash
# FrozenLake 8x8 (Experiment 0, Setting A), CPU only. Usage: scripts/run/frozenlake.sh EXPERIMENT
#   debug          2-run smoke test
#   tune           one base run + plot (tune lr/steps in configs/frozenlake/base.yaml first)
#   n_sweep        data budget N 500 -> 100K, 30 seeds (Q1, Q2)
#   fill_ablation  4 fill rules x 4 N, 30 seeds
#   safe_horizon   N x H x gamma, 10 seeds (Q3)
#   planning       best-of-K planning arm (Q1, d^2 form)
#   n_heldout      untouched confirmatory runs for the audit (4 new N x 30 fresh seeds)
#   oracle         perfect-model control (imagined = true; 3 N x 5 seeds)
#   audit          scripts/fl_audit.py all  -> results/analysis/frozenlake_audit (originals untouched)
#   verify         scripts/fl_audit.py verify  (regenerates 6 runs in memory: reproduction + KL checks)
#   all            n_sweep fill_ablation safe_horizon planning
source "$(dirname "$0")/_common.sh"
case ${1:-} in
  debug|n_sweep|fill_ablation|safe_horizon|planning|n_heldout|oracle) sweep "configs/frozenlake/$1.yaml" cpu ;;
  tune) py scripts/run.py configs/frozenlake/base.yaml results/runs/frozenlake/tune
        py scripts/plot_run.py results/runs/frozenlake/tune true ;;
  audit|verify) py scripts/fl_audit.py "${1/audit/all}" ;;
  all) for e in n_sweep fill_ablation safe_horizon planning; do "$SELF" "$e"; done ;;
  *) usage ;;
esac
