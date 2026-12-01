#!/usr/bin/env bash
# Completion status of every sweep (done / failed / started = running or interrupted / todo).
# Usage: scripts/run/status.sh      -> results/analysis/scaling/status.csv
source "$(dirname "$0")/_common.sh"
py scripts/scaling.py status
