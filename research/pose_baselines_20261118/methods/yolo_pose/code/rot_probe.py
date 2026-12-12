#!/usr/bin/env python3
"""Single rotated view on val: is the drop from the canvas/imgsz or from the rotation itself?
    python rot_probe.py --exp e012 --angles 0,10,20,45 [--canvas 768] [--imgsz 640]"""
import argparse, json, sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent))
import postproc  # noqa: E402
from predictor import Predictor  # noqa: E402
from fasteval import FastEval  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("--exp", required=True); ap.add_argument("--weights")
ap.add_argument("--angles", default="0,45"); ap.add_argument("--canvas", type=int, default=768)
ap.add_argument("--imgsz", type=int, default=640)
a = ap.parse_args()
postproc.ROT_CANVAS = a.canvas
run = Path("/workspace/pb/methods/yolo_pose/runs") / a.exp
rows = [json.loads(l) for l in open("/workspace/pb/data/val.jsonl")]
images = [np.asarray(Image.open(Path("/workspace/pb/data") / r["image"]).convert("RGB")) for r in rows]
pred = Predictor("cuda", weights=a.weights or str(run / "weights/best.pt"), imgsz=a.imgsz, conf=0.01, raw_conf=0.01, iou=0.7,
                 max_det=60, end2end=False)
FE = FastEval(rows)
for ang in [float(x) for x in a.angles.split(",")]:
    v = ("r", ang, 0); cands = []
    for i in range(0, len(images), 8):
        cands += [o[0] for o in pred.raw_views(images[i:i + 8], [v])]
    prepped = FE.prep(cands, min_conf=0.1)
    best = max((FE.evaluate(prepped, c, 7.0) | {"conf": c} for c in (0.15, 0.25, 0.3, 0.4, 0.5)), key=lambda m: m["f1"])
    print("canvas", a.canvas, "angle", ang, {k: round(float(x), 4) for k, x in best.items()}, flush=True)
