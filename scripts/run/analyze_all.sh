#!/usr/bin/env bash
# Every analysis that has finished runs (reads results only; trains nothing). Usage: scripts/run/analyze_all.sh
#   1. neural reports per setting (Sokoban, Pendulum, Hopper, HalfCheetah, Crafter) when their runs exist
#   2. SAC reference returns, then cross-setting scaling fits over every analysis dir with a runs.csv
#   3. paper figures, LaTeX tables, compute and status reports -> results/analysis/scaling/
# Tabular analyses are written by the study / presentation scripts right after their sweeps.
source "$(dirname "$0")/_common.sh"
A=results/analysis
[[ -d results/runs/sokoban_wm ]] && scripts/run/sokoban_cnn.sh analyze
for env in pendulum hopper halfcheetah; do [[ -d results/runs/$env ]] && scripts/run/continuous.sh $env analyze; done
[[ -d results/runs/crafter ]] && scripts/run/crafter.sh analyze
py scripts/scaling.py reference
dirs=$(for d in $A/study/e3 $A/study/e4 $A/study/e6 $A/study/a2 $A/presentation/m4 $A/presentation/sokoban \
                $A/continuous/pendulum $A/continuous/hopper $A/continuous/halfcheetah $A/crafter; do
         [[ -f $d/runs.csv ]] && echo $d; done; true)
if [[ -n $dirs ]]; then py scripts/scaling.py fit $dirs; else echo "no analysis dirs with runs.csv yet"; fi
for c in compute status plot tables; do py scripts/scaling.py $c; done
