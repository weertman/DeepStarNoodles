#!/usr/bin/env python3
"""Train an Ultralytics YOLO26-seg model on arm-band instances.

    venv/bin/python code/train.py --exp e001 --data datasets/rel09_t04/data.yaml --model yolo26n-seg.pt --imgsz 512 --epochs 30 --batch 32
Extra ultralytics args as key=value after --.
"""
import argparse, json, os, sys
import torch
from pathlib import Path
from ultralytics import YOLO

ROOT = Path("/workspace/pb/methods/armseg")

ap = argparse.ArgumentParser()
ap.add_argument("--exp", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--model", default="yolo26n-seg.pt")
ap.add_argument("--imgsz", type=int, default=512)
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--workers", type=int, default=12)
ap.add_argument("extra", nargs="*")
a = ap.parse_args()
if os.environ.get("ARMSEG_MEMFRAC") and torch.cuda.is_available():   # stay inside our share of the shared GPU
    torch.cuda.set_per_process_memory_fraction(float(os.environ["ARMSEG_MEMFRAC"]))
extra = {}
for kv in a.extra:
    k, v = kv.split("=", 1)
    try:
        v = json.loads(v)
    except Exception:
        pass
    extra[k] = v
args = dict(data=str(ROOT / a.data), imgsz=a.imgsz, epochs=a.epochs, batch=a.batch, workers=a.workers,
            project=str(ROOT / "runs"), name=a.exp, exist_ok=True, seed=0, deterministic=False,
            flipud=0.5, fliplr=0.5, degrees=0.0, max_det=100, plots=False, patience=1000, cache=False)
args.update(extra)
print(json.dumps(args))
(ROOT / "runs" / a.exp).mkdir(parents=True, exist_ok=True)
(ROOT / "runs" / a.exp / "train_cmd.json").write_text(json.dumps({"model": a.model, **args}, indent=1))
YOLO(str(ROOT / "weights" / a.model) if (ROOT / "weights" / a.model).exists() else a.model).train(**args)
