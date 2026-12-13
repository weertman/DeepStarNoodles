#!/bin/bash
# Watcher (tmux yp_dec12): after e012's single-view sweep, decide how the queued e011 / e010 (queue_r4.sh) train.
# If e012 (OKS sigma 0.2, pose 24) beats e009 single view (0.7784) by >= 0.003, both continue from e012 best.pt with the
# sigma-0.2 YAMLs and pose 24; otherwise they run as queued (from e009, default sigmas). Gates in overrides/ hold them.
cd /workspace/pb/methods/yolo_pose
until grep -q '^EXIT' logs/sw_e012_nms0.7.log 2>/dev/null; do sleep 20; done
F=$(venv/bin/python -c "import json;print(json.load(open('runs/e012/metrics_final_nms0.7.json'))['f1'])" 2>/dev/null || echo 0)
if venv/bin/python -c "import sys; sys.exit(0 if float('$F') >= 0.7814 else 1)"; then
  M=/workspace/pb/methods/yolo_pose/runs/e012/weights/best.pt
  cat > overrides/e011.json <<J
{"model": "$M", "data": "datasets/k12_gi_TR_s20/data.yaml", "kw": {"epochs": 25, "imgsz": 640, "batch": 16, "workers": 6, "cache": "disk", "optimizer": "AdamW", "lr0": 0.001, "warmup_epochs": 0.5, "close_mosaic": 5, "pose": 24}}
J
  cat > overrides/e010.json <<J
{"model": "$M", "data": "datasets/k12_gi_T_s20/data.yaml", "kw": {"epochs": 30, "imgsz": 896, "batch": 8, "workers": 6, "cache": "disk", "optimizer": "AdamW", "lr0": 0.001, "warmup_epochs": 0.5, "close_mosaic": 10, "pose": 24}}
J
  echo "e012 F1 $F >= 0.7814: e011/e010 continue e012 with sigma 0.2, pose 24" > logs/e012_decision.txt
else
  echo "e012 F1 $F < 0.7814: e011/e010 run as queued (from e009, default sigmas)" > logs/e012_decision.txt
fi
rm -f overrides/e011.gate overrides/e010.gate
