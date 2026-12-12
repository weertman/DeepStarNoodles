#!/bin/bash
# Harness evaluate.py on the clips only (pseudo metrics of the sweep come from evalsub.py, same functions).
# usage: eval_clips.sh runs/<cfg> [...] -> runs/<cfg>/metrics_clips.json
PY=$PY
HARN=$CAMPAIGN/ours_hc/temporal/harness
RDS=(); for rd in "$@"; do RDS+=($(realpath $rd)); done
cd $HARN
for rd in "${RDS[@]}"; do
  n=$(basename $rd)
  $PY $HARN/evaluate.py --method warm_start_$n --preds_clips $rd/preds_clips --out $rd/metrics_clips.json --nproc 12 | tail -1
done
