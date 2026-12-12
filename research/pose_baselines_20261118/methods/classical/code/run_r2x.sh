#!/bin/bash
# Round 2: 3-stage stack with extra texture/colour features, 700 set-A crops held out of every stage.
# px12 (stage 1, A\H, done in run_fe.sh) -> px14 (stage 2, B) -> px15 (stage 3, A\H); cache val + held-out maps.
set -e
M=$CAMPAIGN/methods/classical
cd $M/code
FE="--tube-r 2 --band 3 --sigmas 1,1.5,2,3,4,6,8,12,16,24 --orient-sigmas 2,4,8,16 --iters 400 --patience 60 --procs 12 --extra 1"
export OMP_NUM_THREADS=12
date
taskset -c 0-11 ../venv/bin/python train_pixel.py --out $M/runs/px14/model.pkl --exclude-first 2031 --n-images 2031 $FE --stage1 $M/runs/px12/model.pkl
date
taskset -c 0-11 ../venv/bin/python train_pixel.py --out $M/runs/px15/model.pkl --only-first 2031 --skip 700 --n-images 1331 $FE --stage1 $M/runs/px14/model.pkl
date
export OMP_NUM_THREADS=1
taskset -c 0-11 ../venv/bin/python cache_probs.py --procs 12 --model $M/runs/px15/model.pkl --out $M/runs/px15/val_probs.npz
date
taskset -c 0-11 ../venv/bin/python cache_probs.py --procs 12 --model $M/runs/px15/model.pkl --split train --subset-first 2031 --limit 700 --out $M/runs/px15/heldout_probs.npz
date
echo DONE
