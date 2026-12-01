#!/bin/bash
# CPU job running one analysis command, e.g. after a chain:
#   sbatch --dependency=afterok:JOBID scripts/slurm/analysis.sbatch scripts/scaling.py fit results/analysis/sokoban
#SBATCH --job-name=wmx-analysis
#SBATCH --output=results/slurm/analysis_%j.out
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
# VERIFY: add the NYU partition/account lines (e.g. #SBATCH --account=..., #SBATCH --partition=...).
set -euo pipefail
if [[ -n ${SIF:-} ]]; then PY=(apptainer exec --bind "$PWD" "$SIF" env/venv/bin/python); else PY=(poetry run python); fi
"${PY[@]}" "$@"
