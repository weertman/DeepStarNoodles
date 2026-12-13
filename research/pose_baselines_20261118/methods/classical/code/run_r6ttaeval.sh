#!/bin/bash
# Round 6: average plain + flipped val caches (FLIPS e.g. "h" or "h v"), dump candidates, score with the c31 bag.
set -e
M=$CAMPAIGN/methods/classical
cd $M/code; export OMP_NUM_THREADS=1
TAG=$1; shift; SPLIT=${SPLIT:-val}; PRE=${PRE:-val}; CORES=${CORES:-0-15}; NP=${NP:-16}
for k in g3 gmean; do
  L="$M/runs/px29/${PRE}_$k.npz"; for f in "$@"; do L="$L $M/runs/px29/${PRE}_f${f}_$k.npz"; done
  taskset -c $CORES ../venv/bin/python tta_avg.py $M/runs/r6/${PRE}_tta${TAG}_$k.npz $L
done
taskset -c $CORES ../venv/bin/python trace_ctx.py dump --procs $NP --probs $M/runs/r6/${PRE}_tta${TAG}_g3.npz --probs2 $M/runs/r6/${PRE}_tta${TAG}_gmean.npz --split $SPLIT --clf $M/runs/px24/trace_clf_gmean_2.pkl --out $M/runs/ctx/${PRE}_px29tta${TAG}g3m24.pkl
if [ "$SPLIT" = val ]; then
  taskset -c $CORES ../venv/bin/python evalclf.py $M/runs/ctx/val_px29tta${TAG}g3m24.pkl $M/runs/px29/trace_clf_g3m24_34bag5.pkl 0.25,0.3,0.35,0.4 0.3,0.2
fi
