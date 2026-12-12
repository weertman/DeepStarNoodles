#!/usr/bin/env bash
# round 6: once e011 is cached (r6_chain.sh), fuse it alone and with the X1 ensemble.
cd /workspace/pb/methods/armseg
until grep -q "e011 cached" logs/r6_chain.log; do sleep 30; done
G='{"fuse":["vote"],"fmask":["avg"],"mask_nms":[0.3],"conf":[0.15,0.175,0.2]}'
for k in Y1:0.12 Y0:0.12 Y3:0.12 Y2:0.15; do
  n=${k%%:*}; f=${k##*:}
  OMP_NUM_THREADS=2 code/guarded.sh logs/r6_y_$n.log venv/bin/python code/ens_sweep.py --exp ens --tag r6_$n --load-floor $f --procs 2 \
    --members "$(cat sets/$n.json)" --grid "$G"
done
