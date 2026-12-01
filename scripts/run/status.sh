#!/usr/bin/env bash
# Completion status of every sweep (done / failed / started = running or interrupted / todo) and the presentation
# suite. Usage: scripts/run/status.sh      -> results/analysis/scaling/status.csv, results/analysis/presentation/status.csv
source "$(dirname "$0")/_common.sh"
py scripts/scaling.py status
py scripts/presentation.py status
