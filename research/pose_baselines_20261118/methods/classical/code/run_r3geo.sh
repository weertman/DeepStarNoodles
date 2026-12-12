#!/bin/bash
# Round 3: stage 3 retrained with geo_context features (connectivity to disc, geodesic cost, arm-root profile)
# px22 = px15 recipe (A\H crops, px14 context) + --geo 1; cache val + held-out maps.
set -e
M=$CAMPAIGN/methods/classical
cd $M/code
FE="--tube-r 2 --band 3 --sigmas 1,1.5,2,3,4,6,8,12,16,24 --orient-sigmas 2,4,8,16 --iters 400 --patience 60 --procs 12 --extra 1"
export OMP_NUM_THREADS=12
date
taskset -c 0-11 ../venv/bin/python train_pixel.py --out $M/runs/px22/model.pkl --only-first 2031 --skip 700 --n-images 1331 $FE --stage1 $M/runs/px14/model.pkl --geo 1
date
export OMP_NUM_THREADS=1
taskset -c 0-11 ../venv/bin/python cache_probs.py --procs 12 --model $M/runs/px22/model.pkl --out $M/runs/px22/val_probs.npz
date
taskset -c 0-11 ../venv/bin/python cache_probs.py --procs 12 --model $M/runs/px22/model.pkl --split train --subset-first 2031 --limit 700 --out $M/runs/px22/heldout_probs.npz
date
echo DONE
