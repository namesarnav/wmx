#!/usr/bin/env bash
# Setting C (ensemble + SAC on synthetic data only). Usage: scripts/run/continuous.sh ENV EXPERIMENT
#   sac                     true-simulator SAC for Hopper and HalfCheetah: J_ref + behaviour policies (run first)
#   pendulum debug|pilot    debugging environment (no MuJoCo needed)
#   hopper   debug|pilot|data|capacity|horizon|ensemble     C1 data, C2 capacity, C4 horizon, C5 ensemble ablation
#   halfcheetah pilot       optional
#   ENV analyze             tables + figures of every finished sweep of ENV -> results/analysis/continuous/ENV/
# C3 (optimisation scaling) is the checkpoint sequence inside every run. Error diagnostics (C5) are logged per checkpoint.
source "$(dirname "$0")/_common.sh"
case ${1:-}:${2:-} in
  sac:*)          sweep configs/baselines/sac_mujoco.yaml gpu ;;
  pendulum:debug|pendulum:pilot|hopper:debug|hopper:pilot|hopper:data|hopper:capacity|hopper:horizon|hopper:ensemble|halfcheetah:pilot)
                  sweep "configs/$1/$2.yaml" gpu ;;
  *:analyze)      py scripts/neural_report.py analyze $(ls configs/$1/*.yaml | grep -v /base.yaml) --out "results/analysis/continuous/$1"
                  py scripts/neural_report.py plot --out "results/analysis/continuous/$1" ;;
  *) usage ;;
esac
