#!/usr/bin/env bash
# round 7: once e013 is cached (r7_chain.sh), give it the e010-style low-lr rotation fine-tune (e015).
cd /workspace/pb/methods/armseg
until grep -q "e013 cached" logs/r7_chain.log; do sleep 30; done
ARMSEG_MEMFRAC=0.24 venv/bin/python code/train.py --exp e015 --data datasets/rel13_t05/data.yaml \
  --model /workspace/pb/methods/armseg/runs/e013/weights/final30.pt --imgsz 640 --epochs 12 --batch 8 --workers 6 \
  seed=3 degrees=180 mosaic=0 close_mosaic=0 optimizer=AdamW lr0=0.0005 lrf=0.05 warmup_epochs=0 > logs/e015.log 2>&1
cp runs/e015/weights/last.pt runs/e015/weights/final12.pt
echo "e015 done $(date)"
