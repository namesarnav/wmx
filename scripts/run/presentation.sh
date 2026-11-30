#!/usr/bin/env bash
# Dec 10 presentation suite (docs/PRESENTATION_RUNBOOK.md). Usage: scripts/run/presentation.sh EXPERIMENT [debug]
#   m1          matched-error interventions + controls (sweeps m1_matched, m1_impossible, m1_controls) + analysis
#   m2          coverage at fixed N (sweep m2_coverage) + analysis (E2 coverage code)
#   m4          procedural mazes, training + held-out mazes (sweep m4) + fits
#   m4_largeN   held-out scale N = 300,000 on the training mazes (AFTER m4) + re-analysis
#   figures     presentation figures from whatever finished (missing experiments are marked missing)
#   tier TIER   every experiment of a tier in configs/presentation/manifest.yaml (debug|core|extended|full);
#               a failed experiment is logged and the next one starts
#   status      done / total runs and outputs per experiment
# Outputs: results/runs/presentation/<sweep>/ and results/analysis/presentation[_debug]/<exp>/.
source "$(dirname "$0")/_common.sh"
d=; out=results/analysis/presentation; [[ ${2:-} == debug ]] && d=_debug && out=results/analysis/presentation_debug
C=configs/presentation
an() { py scripts/study.py analyze "$1" "${@:3}" --out "$out/$2"; py scripts/study.py plot "$1" --out "$out/$2"; }
case ${1:-} in
  m1) sweep $C/m1_matched$d.yaml cpu
      if [[ -z $d ]]; then sweep $C/m1_impossible.yaml cpu; sweep $C/m1_controls.yaml cpu
        an m1 m1 $C/m1_matched.yaml $C/m1_impossible.yaml; an e1 m1_controls $C/m1_controls.yaml
      else an m1 m1 $C/m1_matched_debug.yaml; fi ;;
  m2) sweep $C/m2_coverage$d.yaml cpu; an e2 m2 $C/m2_coverage$d.yaml ;;
  m4) sweep $C/m4$d.yaml cpu; an m4 m4 $C/m4$d.yaml ;;
  m4_largeN) sweep $C/m4_largeN.yaml cpu; an m4 m4 $C/m4.yaml $C/m4_largeN.yaml ;;
  figures) py scripts/presentation.py figures ;;
  status) py scripts/presentation.py status ;;
  tier) [[ -n ${2:-} ]] || usage
        py scripts/presentation.py plan "$2" --shell | while IFS=$'\t' read -r id cmd; do
          if [[ $cmd == SKIP* ]]; then echo "== $id: $cmd"; continue; fi
          echo "== $id: $cmd"
          bash -c "$cmd" || echo "== $id FAILED (exit $?); continuing"
        done ;;
  *) usage ;;
esac
