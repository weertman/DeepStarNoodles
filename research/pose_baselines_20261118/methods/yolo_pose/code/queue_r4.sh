#!/bin/bash
# Round-3 (orchestrator) queue on pose-a, replaces queue_r3b.sh.
# After e009's single-view sweep (its x4 TTA sweep runs alongside the next training), continue the better of
# e001 / e009 (single-view val F1) with e011 and e010 below.
#  (first, e012: a batch-8 attempt next to e009 ran at the same it/s as batch 16, i.e. half the throughput; aborted, so
#   e012 runs here at batch 16 before e011)
#  e012: e001 best.pt continued 50 epochs exactly like e009, but with OKS sigmas 0.2 (data yaml kpt_oks_sigmas; default
#        1/K = 0.083) and pose gain 24 (12). Hypothesis: the YOLO26 pose assigner sets score targets to keypoint OKS with
#        scale = GT box area, so short arms get low targets for the same pixel error (val: median best score of a
#        within-8-px candidate 0.07 for arms < 40 px vs 0.65 for > 120 px). Our metric's tolerance is absolute (8 px),
#        so a more lenient OKS should rank real short arms above the threshold. Pose gain doubled to partly offset the
#        weaker keypoint-loss gradient at larger sigma (RLE loss is unaffected).
#  e011: 25 epochs on datasets/k12_gi_TR (train x4: original, transposed, and a random 15-75 deg rotated copy of each,
#        tight recomputed boxes). Hypothesis: arm directions between the 8 dihedral views are under-sampled.
#  e010: then 30 epochs at imgsz 896 (upsampled) on k12_gi_T. Hypothesis: trained resolution helps short/packed arms.
cd /workspace/pb/methods/yolo_pose
until grep -q '^EXIT' logs/sw_e009_nms0.7.log 2>/dev/null; do sleep 60; done
F9=$(venv/bin/python -c "import json;print(json.load(open('runs/e009/metrics_final_nms0.7.json'))['f1'])" 2>/dev/null || echo 0)
if venv/bin/python -c "import sys; sys.exit(0 if float('$F9') > 0.7756 else 1)"; then SRC=e009; else SRC=e001; fi
echo "e009 F1 $F9 vs e001 0.7756: continue $SRC" > logs/e011_choice.txt
W=/workspace/pb/methods/yolo_pose/runs/$SRC/weights/best.pt
venv/bin/python code/train.py --exp e012 --data datasets/k12_gi_T_s20/data.yaml --model /workspace/pb/methods/yolo_pose/runs/e001/weights/best.pt -- \
  epochs=50 imgsz=640 batch=16 workers=6 cache=disk optimizer=AdamW lr0=0.001 warmup_epochs=0.5 close_mosaic=10 pose=24 > logs/e012.log 2>&1
echo "EXIT $?" >> logs/e012.log
venv/bin/python code/sweep.py --exp e012 --end2end 0 --iou 0.7 --dedup 6,8,10 --tag final_nms0.7 > logs/sw_e012_nms0.7.log 2>&1
echo "EXIT $?" >> logs/sw_e012_nms0.7.log
tmux new -d -s yp_tta_e012 "venv/bin/python code/sweep_tta.py --exp e012 --tag tta4 --tta 4 --merge 4,5 --confs 0.06,0.08,0.1,0.12,0.14,0.16,0.2 --dedup 7,8,9 > logs/sw_e012_tta4.log 2>&1; echo EXIT \$? >> logs/sw_e012_tta4.log"
venv/bin/python code/train.py --exp e011 --data datasets/k12_gi_TR/data.yaml --model $W -- \
  epochs=25 imgsz=640 batch=16 workers=6 cache=disk optimizer=AdamW lr0=0.001 warmup_epochs=0.5 close_mosaic=5 > logs/e011.log 2>&1
echo "EXIT $?" >> logs/e011.log
venv/bin/python code/sweep.py --exp e011 --end2end 0 --iou 0.7 --dedup 6,8,10 --tag final_nms0.7 > logs/sw_e011_nms0.7.log 2>&1
echo "EXIT $?" >> logs/sw_e011_nms0.7.log
tmux new -d -s yp_tta_e011 "venv/bin/python code/sweep_tta.py --exp e011 --tag tta4 --tta 4 --merge 4,5 --confs 0.06,0.08,0.1,0.12,0.14,0.16,0.2 --dedup 7,8,9 > logs/sw_e011_tta4.log 2>&1; echo EXIT \$? >> logs/sw_e011_tta4.log"
venv/bin/python code/train.py --exp e010 --data datasets/k12_gi_T/data.yaml --model $W -- \
  epochs=30 imgsz=896 batch=8 workers=6 cache=disk optimizer=AdamW lr0=0.001 warmup_epochs=0.5 close_mosaic=10 > logs/e010.log 2>&1
echo "EXIT $?" >> logs/e010.log
venv/bin/python code/sweep.py --exp e010 --imgsz 896 --end2end 0 --iou 0.7 --dedup 6,8,10 --tag final_nms0.7 > logs/sw_e010_nms0.7.log 2>&1
echo "EXIT $?" >> logs/sw_e010_nms0.7.log
venv/bin/python code/sweep_tta.py --exp e010 --imgsz 896 --tag tta4 --tta 4 --merge 4,5 --confs 0.06,0.08,0.1,0.12,0.14,0.16,0.2 --dedup 7,8,9 > logs/sw_e010_tta4.log 2>&1
echo "EXIT $?" >> logs/sw_e010_tta4.log
