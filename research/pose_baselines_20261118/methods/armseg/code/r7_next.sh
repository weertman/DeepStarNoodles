#!/usr/bin/env bash
# round 7 -> next round: collect e014 (own-length band cap) and e015 (e013 rotation fine-tune) when they finish:
# cache val member outputs, single pass, 2-scale TTA, and X1 + each (sequential, memory guarded).
cd /workspace/pb/methods/armseg
G='{"fuse":["vote"],"fmask":["avg"],"mask_nms":[0.3],"conf":[0.15,0.175,0.2]}'
S1='{"fuse":["cat"],"mask_nms":[0.3],"conf":[0.15,0.2,0.25]}'
sweep() {  # name floor
  OMP_NUM_THREADS=2 code/guarded.sh logs/r8_$1.log venv/bin/python code/ens_sweep.py --exp ens --tag r8_$1 --load-floor $2 --procs 2 \
    --members "$(cat sets/$1.json)" --grid "$G"
}
while pgrep -f "exp e014" > /dev/null; do sleep 30; done
cp runs/e014/weights/last.pt runs/e014/weights/final30.pt; echo "e014 done $(date)"
ARMSEG_MEMFRAC=0.05 OMP_NUM_THREADS=2 venv/bin/python code/ens_sweep.py --cache-only --bs 4 --members "$(cat sets/c14.json)"
OMP_NUM_THREADS=2 code/guarded.sh logs/r8_e014single.log venv/bin/python code/ens_sweep.py --exp ens --tag r8_e014single --procs 2 \
  --members '[{"weights":"runs/e014/weights/final30.pt","imgsz":512,"flip":"none"}]' --grid "$S1"
venv/bin/python code/ana_len.py /workspace/pb runs/ens/sweep/r8_e014single_fusecat_mask_nms0.3_conf0.2.json > logs/r8_e014_len.txt 2>&1
sweep V0 0.12; sweep V1 0.12; sweep V2 0.15
echo "e014 scored $(date)"
until grep -q "e015 done" logs/r7_ft.log; do sleep 30; done
ARMSEG_MEMFRAC=0.05 OMP_NUM_THREADS=2 venv/bin/python code/ens_sweep.py --cache-only --bs 4 --members "$(cat sets/c15.json)"
OMP_NUM_THREADS=2 code/guarded.sh logs/r8_e015single.log venv/bin/python code/ens_sweep.py --exp ens --tag r8_e015single --procs 2 \
  --members '[{"weights":"runs/e015/weights/final12.pt","imgsz":640,"flip":"none"}]' --grid "$S1"
sweep U0 0.12; sweep U1 0.12; sweep U2 0.15; sweep U3 0.15
echo "chain done $(date)"
