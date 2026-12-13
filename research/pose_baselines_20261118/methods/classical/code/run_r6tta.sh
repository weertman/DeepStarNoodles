#!/bin/bash
# Round 6: flip test-time augmentation of the c31 map stack (px29). Caches the maps of the h-flipped val crops
# (flipped back) on cores 12-15 while px32 holds 0-11; averaged with the plain caches by tta_avg.py.
set -e
M=$CAMPAIGN/methods/classical
cd $M/code
export OMP_NUM_THREADS=1
P4="--cls $M/runs/px29/model_cls.pkl --dist $M/runs/px29/model_dist.pkl --sep $M/runs/px29/model_sep.pkl"
CORES=${CORES:-12-15}; NP=${NP:-4}; FLIP=${FLIP:-h}; SPLIT=${SPLIT:-val}
date
if [ "$SPLIT" = val ]; then
  taskset -c $CORES ../venv/bin/python cache_multi.py --procs $NP $P4 --flip $FLIP --out $M/runs/px29/val_f$FLIP
else
  taskset -c $CORES ../venv/bin/python cache_multi.py --procs $NP $P4 --flip $FLIP --split train --subset-first 2031 --limit 700 --out $M/runs/px29/heldout_f$FLIP
fi
date
echo DONE
