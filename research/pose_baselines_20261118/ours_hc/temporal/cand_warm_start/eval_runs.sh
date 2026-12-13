#!/bin/bash
# Evaluate warm-start runs with the harness (full pseudo + all clips, vs cached raw H9) and on folds A / B.
# usage: eval_runs.sh runs/<cfg> [...]   -> runs/<cfg>/metrics.json (+ evalsub_foldA.json, evalsub_foldB.json)
PY=$PY
HARN=$CAMPAIGN/ours_hc/temporal/harness
HERE=$CAMPAIGN/ours_hc/temporal/cand_warm_start
RDS=(); for rd in "$@"; do RDS+=($(realpath $rd)); done
cd $HARN
for rd in "${RDS[@]}"; do
  n=$(basename $rd)
  $PY $HARN/evaluate.py --method warm_start_$n --preds_pseudo $rd/preds_pseudo.json --preds_clips $rd/preds_clips --out $rd/metrics.json | tail -1
done
cd $HERE
P=(); for rd in "${RDS[@]}"; do P+=($rd/preds_pseudo.json); done
$PY $HERE/evalsub.py "${P[@]}" | grep seqs
