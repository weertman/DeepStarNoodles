#!/usr/bin/env bash
# End-to-end check of a finished run's best post_eval setting through harness/run_predictor.py + score.py.
#   bash code/e2e_check.sh runs/<exp> <name>     (run from /workspace/pb/methods/keypoint_rcnn)
# Writes configs/<name>.json (e05_tta4_v3_ow.json with this run's last.pt and the thr / box NMS / poly NMS that
# post_eval chose on its 4-view sweep; central-star filter only if it helped in post_eval) and runs/r6_e2e/{preds,metrics}_<name>.json.
set -e
R=$1; N=$2; MK=/workspace/pb/methods/keypoint_rcnn
venv/bin/python - "$R" "$N" <<'PY'
import json, sys
R, N = sys.argv[1:]
s = json.loads(open(f"{R}/sweep_t4v3.txt").readline())
c = json.load(open("configs/e05_tta4_v3_ow.json"))
c.update(ckpt=f"/workspace/pb/methods/keypoint_rcnn/{R}/last.pt", score_thr=s["thr"], box_nms=s["box_nms"], poly_nms=float(s["poly_nms"]))
f0, f1 = (json.load(open(f"{R}/final/metrics_t4v3{x}.json"))["f1"] for x in ("", "_ow"))
if f1 < f0: c.update(outward=False, base_rel=0.0)   # keep the central-star filter only if it helped this model
json.dump(c, open(f"configs/{N}.json", "w"), indent=1); print(c)
PY
mkdir -p runs/r6_e2e
cd /workspace/pb
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $MK/venv/bin/python harness/run_predictor.py --predictor $MK/code/predictor.py \
  --config $MK/configs/$N.json --labels data/val.jsonl --batch 4 --out $MK/runs/r6_e2e/preds_$N.json
$MK/venv/bin/python harness/score.py --pred $MK/runs/r6_e2e/preds_$N.json --split val --out $MK/runs/r6_e2e/metrics_$N.json
echo "e2e done $N"
