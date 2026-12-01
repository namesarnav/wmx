#!/usr/bin/env bash
# Experiment 0 / Crafter analysis with scripts/analyze.py (decisions: configs/analysis.yaml).
# Usage: scripts/run/analysis.sh frozenlake|crafter|all     (skips sweeps that have no results yet)
source "$(dirname "$0")/_common.sh"
an() { local dir=${*: -1}; [[ $1 == q4 ]] && dir=$2; if [[ -d $dir ]]; then py scripts/analyze.py "$@"; else echo "skip $dir (no results)"; fi; }
R=results/runs
case ${1:-} in
  frozenlake) an q1 $R/frozenlake/n_sweep; an q2 $R/frozenlake/n_sweep; an q1 $R/frozenlake/planning
              an q4 $R/frozenlake/fill_ablation; an q3 $R/frozenlake/safe_horizon ;;
  crafter)    an q1 $R/crafter/grid; an q2 $R/crafter/grid ;;
  all) for t in frozenlake crafter; do "$SELF" "$t"; done ;;
  *) usage ;;
esac
