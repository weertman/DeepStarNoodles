#!/usr/bin/env bash
# round 6 chain: wait for e011 to finish, cache its val outputs, then start e014 (own-length band cap lineage).
cd /workspace/pb/methods/armseg
while pgrep -f "resume.py --exp e011" > /dev/null; do sleep 30; done
cp runs/e011/weights/last.pt runs/e011/weights/final32.pt
echo "e011 done $(date)"
ARMSEG_MEMFRAC=0.05 OMP_NUM_THREADS=2 venv/bin/python code/ens_sweep.py --cache-only --bs 4 --members "$(cat sets/c11.json)"
echo "e011 cached $(date)"
venv/bin/python code/train.py --exp e014 --data datasets/rel13_t05_own20/data.yaml --model yolo26l-seg.pt --imgsz 512 --epochs 30 \
  --batch 12 --workers 6 seed=2 degrees=180 mosaic=0 close_mosaic=0 > logs/e014.log 2>&1
