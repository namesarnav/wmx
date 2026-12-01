#!/usr/bin/env bash
# Sokoban with a Qwen text world model (LoRA), PPO in the frozen model. GPU (>= 24 GB for Qwen2.5-1.5B).
# Usage: scripts/run/sokoban.sh EXPERIMENT
#   debug     infrastructure check (Qwen2.5-0.5B, a few steps)
#   screen    one full-size run: read total_s in run.json before the pilot
#   pilot     N {1K, 3K, 10K} x Qwen2.5 {0.5B, 1.5B} x 3 seeds
#   analyze   tables + figures of every finished sweep -> results/analysis/sokoban/
#   errors    model error on the policies' own boards (pilot models, no training) -> results/analysis/sokoban/
source "$(dirname "$0")/_common.sh"
C=configs/sokoban
O=results/analysis/sokoban
case ${1:-} in
  debug|screen|pilot) sweep "$C/$1.yaml" gpu ;;
  analyze) py scripts/neural_report.py analyze $(for s in screen pilot; do [[ -d results/runs/sokoban/$s ]] && echo $C/$s.yaml; done) --out $O
           py scripts/neural_report.py plot --out $O ;;
  errors)  py scripts/neural_report.py errors $C/pilot.yaml --out $O ;;
  *) usage ;;
esac
