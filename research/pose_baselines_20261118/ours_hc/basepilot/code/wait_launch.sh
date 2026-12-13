#!/bin/bash
# Launch the control run (original labels, same recipe / seed / length) once GPU0 has >= 14 GB free and the ring run
# has allocated its memory (its train.log shows step 50).
cd $CAMPAIGN/ours_hc/basepilot/code
until grep -q "step 50/" ../runs/bp_ring2_e20/train.log 2>/dev/null; do sleep 30; done
while true; do
  FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0)
  if [ "$FREE" -ge 14000 ]; then
    echo "$(date) free $FREE MiB: launching control"
    BP_CACHE=$PWD/../cache_control GPU=0 EPOCHS=20 bash launch.sh bp_ctrl_e20 54-59 --aug strong
    exit 0
  fi
  sleep 60
done
