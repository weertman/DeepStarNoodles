#!/usr/bin/env python3
"""Resume an Ultralytics run from its last.pt, optionally with a new total epoch count (shortens or lengthens the
linear lr schedule from the current epoch on) and fewer dataloader workers.

    ARMSEG_MEMFRAC=0.225 venv/bin/python code/resume.py --exp e003 --epochs 36 --workers 4
The original last.pt is kept as last_before_resume_<epoch>.pt.
"""
import argparse, os, shutil
from pathlib import Path
import torch
from ultralytics import YOLO

ROOT = Path("/workspace/pb/methods/armseg")
ap = argparse.ArgumentParser()
ap.add_argument("--exp", required=True)
ap.add_argument("--epochs", type=int)
ap.add_argument("--workers", type=int)
a = ap.parse_args()
if os.environ.get("ARMSEG_MEMFRAC") and torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(float(os.environ["ARMSEG_MEMFRAC"]))
last = ROOT / "runs" / a.exp / "weights" / "last.pt"
ck = torch.load(last, map_location="cpu", weights_only=False)
print("checkpoint epoch (0-based, completed):", ck["epoch"], "train_args epochs:", ck["train_args"]["epochs"])
if a.epochs and a.epochs != ck["train_args"]["epochs"]:
    assert a.epochs > ck["epoch"] + 1, "new epoch count must exceed the completed epochs"
    shutil.copy2(last, last.with_name(f"last_before_resume_{ck['epoch']}.pt"))
    ck["train_args"]["epochs"] = a.epochs
    torch.save(ck, last)
    print("set epochs ->", a.epochs)
kw = {"resume": True}
if a.workers:
    kw["workers"] = a.workers
YOLO(str(last)).train(**kw)
