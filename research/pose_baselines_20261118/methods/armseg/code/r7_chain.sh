#!/usr/bin/env bash
# round 7 chain: wait for e013 to finish, cache its val outputs (640, 512 x 4 flips), fuse alone and with X1.
cd /workspace/pb/methods/armseg
while pgrep -f "exp e013" > /dev/null; do sleep 30; done
cp runs/e013/weights/last.pt runs/e013/weights/final30.pt
echo "e013 done $(date)"
ARMSEG_MEMFRAC=0.05 OMP_NUM_THREADS=2 venv/bin/python code/ens_sweep.py --cache-only --bs 4 --members "$(cat sets/c13.json)"
echo "e013 cached $(date)"
G='{"fuse":["vote"],"fmask":["avg"],"mask_nms":[0.3],"conf":[0.15,0.175,0.2]}'
OMP_NUM_THREADS=2 code/guarded.sh logs/r7_single13.log venv/bin/python code/ens_sweep.py --exp ens --tag r7_e013single --procs 2 \
  --members '[{"weights":"runs/e013/weights/final30.pt","imgsz":640,"flip":"none"}]' --grid '{"fuse":["cat"],"mask_nms":[0.3],"conf":[0.15,0.2,0.25]}'
for k in W0:0.12 W1:0.12 W2:0.12 W3:0.15; do
  n=${k%%:*}; f=${k##*:}
  OMP_NUM_THREADS=2 code/guarded.sh logs/r7_w_$n.log venv/bin/python code/ens_sweep.py --exp ens --tag r7_$n --load-floor $f --procs 2 \
    --members "$(cat sets/$n.json)" --grid "$G"
done
echo "chain done $(date)"
