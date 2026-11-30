#!/usr/bin/env bash
# Sokoban neural world models (presentation CNN1-CNN5 + Transformer; docs/PRESENTATION_RUNBOOK.md). GPU recommended.
# Usage: scripts/run/sokoban_cnn.sh EXPERIMENT
#   debug       CNN infrastructure check (tiny)            tf_debug    Transformer infrastructure check (tiny)
#   screen      CNN1: N=10k, P~100k, 1 seed (measure time) tf_screen   Transformer screening (N=10k, 1 seed)
#   pilot       CNN2: N {10k,50k,100k} x P {10k,100k,1M} x 3 seeds
#   analyze     CNN3: analysis of every finished CNN/Transformer sweep (no training)
#   horizon     CNN4: H {5,10,20,50} at N=50k, P~100k (reuses the pilot's cached models)
#   errors      CNN5: error structure of the pilot models on their policies' boards (no training)
#   heldout     optional untouched N {30k, 200k} at P~100k (after the pilot analysis is frozen)
#   tf_pilot    Transformer N {10k,50k,100k} at P~100k x 3 seeds
# Runs: results/runs/sokoban_wm/<sweep>/; models: results/models/sokoban_wm/; analysis: results/analysis/presentation/sokoban/
source "$(dirname "$0")/_common.sh"
C=configs/sokoban_wm
done_sweeps() { for s in screen pilot horizon heldout tf_screen tf_pilot; do
  [[ -d results/runs/sokoban_wm/$s ]] && echo $C/$s.yaml; done; }
case ${1:-} in
  debug|screen|pilot|horizon|heldout|tf_debug|tf_screen|tf_pilot) sweep "$C/$1.yaml" gpu ;;
  analyze) py scripts/sokoban_wm_report.py analyze $(done_sweeps); py scripts/sokoban_wm_report.py plot ;;
  errors)  py scripts/sokoban_wm_report.py errors $C/pilot.yaml ;;
  *) usage ;;
esac
