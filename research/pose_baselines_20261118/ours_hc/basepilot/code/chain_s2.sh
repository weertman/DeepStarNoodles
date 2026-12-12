#!/bin/bash
# When run $1 finishes ("done" in train.log), launch its second-seed twin $2 (seed 20261121) with the same labels, once
# GPU0 has >= 13 GB free.   chain_s2.sh <first> <second> <cpus> <labels-or-empty> <cache>
cd $CAMPAIGN/ours_hc/basepilot/code
until grep -q "^done" ../runs/$1/train.log; do sleep 60; done
sleep 30
until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0)" -ge 13000 ]; do sleep 60; done
echo "$(date) launching $2"
if [ -n "$4" ]; then export BP_LABELS=$4; fi
BP_CACHE=$5 GPU=0 EPOCHS=20 SEED=20261121 bash launch.sh $2 $3 --aug strong
