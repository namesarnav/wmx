#!/usr/bin/env bash
# Every analysis that has finished runs (reads results only; trains nothing). Usage: scripts/run/analyze_all.sh
#   1. Sokoban report (when Sokoban runs exist)
#   2. scaling fits over every analysis dir with a runs.csv, then figures, LaTeX tables, compute and status
#      -> results/analysis/scaling/
# Maze analyses are written by scripts/run/study.sh right after their sweeps.
source "$(dirname "$0")/_common.sh"
A=results/analysis
[[ -d results/runs/sokoban ]] && scripts/run/sokoban.sh analyze
dirs=$(for d in $A/study/e3 $A/study/e4 $A/study/e6 $A/study/a2 $A/presentation/m4 $A/sokoban; do
         [[ -f $d/runs.csv ]] && echo $d; done; true)
if [[ -n $dirs ]]; then py scripts/scaling.py fit $dirs; else echo "no analysis dirs with runs.csv yet"; fi
for c in compute status plot tables; do py scripts/scaling.py $c; done
