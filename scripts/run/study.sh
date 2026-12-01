#!/usr/bin/env bash
# Maze (exact tabular world model), CPU. Usage: scripts/run/study.sh EXPERIMENT [debug]
#   e1  exploitation reproduction        (sweep e1)
#   e2  mechanism: coverage + injection  (sweeps e2_coverage, e2_inject)
#   e3  dataset-size scaling             (sweep e3)
#   e4  effective horizon and bounds     (sweep e4, then Part A re-evaluation)
#   e5  functional laws: NO new runs; analyses e1 + e3 + e4 (run those first)
#   e6  environment family + optimizers  (sweeps e6, e6_opt)
#   a2  estimator structure: prior strength x prior mean (sweep a2; NOT capacity scaling)
#   m1  matched-error interventions + controls (configs/presentation/m1_*)
#   m2  coverage at fixed N (configs/presentation/m2_coverage)
#   m4  procedural mazes: training + held-out mazes (configs/presentation/m4)
#   m4_largeN  held-out scale N = 300,000 on the training mazes (AFTER m4)
#   all e1 e2 e3 e4 e5 e6 a2 m1 m2 m4
# With `debug`, the *_debug sweeps run instead where they exist. Each step is resumable. Figures:
# results/analysis/study/<exp>/ (e*, a2) and results/analysis/presentation[_debug]/<exp>/ (m*). WORKERS=K limits runs.
source "$(dirname "$0")/_common.sh"
s=; [[ ${2:-} == debug ]] && s=_debug
cfg() { local f="configs/study/$1$s.yaml"; [[ -f $f ]] || f="configs/study/$1.yaml"; echo "$f"; }
P=configs/presentation; out=results/analysis/presentation; [[ -n $s ]] && out=${out}_debug
an() { py scripts/study.py analyze "$1" "${@:3}" --out "$out/$2"; py scripts/study.py plot "$1" --out "$out/$2"; }
case ${1:-} in
  e1|e3|a2) sweep "$(cfg "$1")" cpu; py scripts/study.py analyze "$1" "$(cfg "$1")"; py scripts/study.py plot "$1" ;;
  e2) sweep "$(cfg e2_coverage)" cpu; sweep "$(cfg e2_inject)" cpu
      py scripts/study.py analyze e2 "$(cfg e2_coverage)" "$(cfg e2_inject)"; py scripts/study.py plot e2 ;;
  e4) sweep "$(cfg e4)" cpu; py scripts/study.py analyze e4 "$(cfg e4)"; py scripts/study.py reeval "$(cfg e4)"
      py scripts/study.py plot e4 ;;
  e5) py scripts/study.py analyze e5 "$(cfg e1)" "$(cfg e3)" "$(cfg e4)"; py scripts/study.py plot e5 ;;
  e6) sweep "$(cfg e6)" cpu; sweep "$(cfg e6_opt)" cpu
      py scripts/study.py analyze e6 "$(cfg e6)" "$(cfg e6_opt)"; py scripts/study.py plot e6 ;;
  m1) sweep $P/m1_matched$s.yaml cpu
      if [[ -z $s ]]; then sweep $P/m1_impossible.yaml cpu; sweep $P/m1_controls.yaml cpu
        an m1 m1 $P/m1_matched.yaml $P/m1_impossible.yaml; an e1 m1_controls $P/m1_controls.yaml
      else an m1 m1 $P/m1_matched_debug.yaml; fi ;;
  m2) sweep $P/m2_coverage$s.yaml cpu; an e2 m2 $P/m2_coverage$s.yaml ;;
  m4) sweep $P/m4$s.yaml cpu; an m4 m4 $P/m4$s.yaml ;;
  m4_largeN) sweep $P/m4_largeN.yaml cpu; an m4 m4 $P/m4.yaml $P/m4_largeN.yaml ;;
  all) for e in e1 e2 e3 e4 e5 e6 a2 m1 m2 m4; do "$SELF" "$e" ${2:-} || echo "== $e FAILED; continuing"; done ;;
  *) usage ;;
esac
