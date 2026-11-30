#!/usr/bin/env bash
# Pendulum pilot (presentation Phase 5, optional). Usage: scripts/run/pendulum.sh debug|pilot|analyze
source "$(dirname "$0")/_common.sh"
case ${1:-} in
  debug|pilot) sweep "configs/pendulum/$1.yaml" gpu ;;
  analyze) py scripts/sokoban_wm_report.py analyze configs/pendulum/pilot.yaml --out results/analysis/presentation/pendulum
           py scripts/sokoban_wm_report.py plot --out results/analysis/presentation/pendulum ;;
  *) usage ;;
esac
