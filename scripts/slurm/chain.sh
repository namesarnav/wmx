#!/usr/bin/env bash
# Dependency-aware SLURM submission: every sweep is one array job that starts only after the previous one succeeded.
# Usage: scripts/slurm/chain.sh [--gpu] SWEEP.yaml [SWEEP.yaml ...]
#   e.g. scripts/slurm/chain.sh --gpu configs/sokoban/debug.yaml configs/sokoban/pilot.yaml
# Fill the VERIFY lines of scripts/slurm/array*.sbatch first; export SIF to run inside the container.
# EXTRA="--group 3" / "--max-concurrent 20" is passed to every sweep. Nothing is submitted until you run this.
source "$(dirname "$0")/../run/_common.sh"
sb=scripts/slurm/array.sbatch
[[ ${1:-} == --gpu ]] && { sb=scripts/slurm/array_gpu.sbatch; shift; }
[[ $# -gt 0 ]] || usage
after=
for s in "$@"; do
  job=$(py scripts/sweep.py "$s" --slurm --sbatch "$sb" ${after:+--after "$after"} ${EXTRA:-} | tail -1)
  echo "$s -> job $job${after:+ (after $after)}"
  after=$job
done
echo "analysis after the last job: sbatch --dependency=afterok:$after scripts/slurm/analysis.sbatch scripts/scaling.py fit DIR..."
