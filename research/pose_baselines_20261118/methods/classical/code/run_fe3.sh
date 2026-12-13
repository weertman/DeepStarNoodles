#!/bin/bash
# stage-1 A/Bs vs px12 (extra 1, A\H): px17 = more samples + 127 leaves; px18 = tube radius 3
set -e
M=$CAMPAIGN/methods/classical
cd $M/code
FE="--band 3 --sigmas 1,1.5,2,3,4,6,8,12,16,24 --orient-sigmas 2,4,8,16 --iters 400 --patience 60 --procs 12 --extra 1 --only-first 2031 --skip 700 --n-images 1331"
for X in "px17 --tube-r 2 --leaves 127 --n-tube 1000 --n-disc 400 --n-bg 2000" "px18 --tube-r 3"; do
  set -- $X; E=$1; shift
  export OMP_NUM_THREADS=12
  taskset -c 0-11 ../venv/bin/python train_pixel.py --out $M/runs/$E/model.pkl $FE "$@"
  export OMP_NUM_THREADS=1
  taskset -c 0-11 ../venv/bin/python cache_probs.py --procs 12 --model $M/runs/$E/model.pkl --out $M/runs/$E/val_probs.npz
  echo "$E done"
done
echo DONE
