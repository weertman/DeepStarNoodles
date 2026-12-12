#!/bin/bash
# Round 2: re-train the 3-stage auto-context stack with 700 set-A crops held out of every stage (H),
# so the trace classifier can be trained on unbiased maps. px09 (stage1, A\H), px10 (stage2, B), px11 (stage3, A\H).
set -e
M=$CAMPAIGN/methods/classical
cd $M/code
FE="--tube-r 2 --band 3 --sigmas 1,1.5,2,3,4,6,8,12,16,24 --orient-sigmas 2,4,8,16 --iters 400 --patience 60 --procs 12"
export OMP_NUM_THREADS=12
date
taskset -c 0-11 ../venv/bin/python train_pixel.py --out $M/runs/px09/model.pkl --only-first 2031 --skip 700 --n-images 1331 $FE
date
taskset -c 0-11 ../venv/bin/python train_pixel.py --out $M/runs/px10/model.pkl --exclude-first 2031 --n-images 2031 $FE --stage1 $M/runs/px09/model.pkl
date
taskset -c 0-11 ../venv/bin/python train_pixel.py --out $M/runs/px11/model.pkl --only-first 2031 --skip 700 --n-images 1331 $FE --stage1 $M/runs/px10/model.pkl
date
export OMP_NUM_THREADS=1
taskset -c 0-11 ../venv/bin/python cache_probs.py --procs 12 --model $M/runs/px11/model.pkl --out $M/runs/px11/val_probs.npz
date
taskset -c 0-11 ../venv/bin/python cache_probs.py --procs 12 --model $M/runs/px11/model.pkl --split train --subset-first 2031 --limit 700 --out $M/runs/px11/heldout_probs.npz
date
echo DONE
