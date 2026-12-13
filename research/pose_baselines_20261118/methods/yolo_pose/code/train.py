#!/usr/bin/env python3
"""Train an Ultralytics YOLO pose model on a converted arm dataset.

    python train.py --exp e001 --data datasets/k12/data.yaml --model yolo26s-pose.pt -- epochs=30 imgsz=640 batch=16
Extra key=value pairs after `--` are passed to model.train (values parsed as JSON when possible).
Outputs go to /workspace/pb/methods/yolo_pose/runs/<exp>/.
"""
import argparse, json, sys, time
from pathlib import Path
from ultralytics import YOLO

ROOT = Path("/workspace/pb/methods/yolo_pose")


def parse(v):
    try:
        return json.loads(v)
    except Exception:
        return v


ap = argparse.ArgumentParser()
ap.add_argument("--exp", required=True); ap.add_argument("--data", required=True)
ap.add_argument("--model", default="yolo26s-pose.pt")
a, rest = ap.parse_known_args()
# A queued job can be redirected without touching the running queue script: if overrides/<exp>.json exists,
# its "exp", "model", "data" replace the arguments and "kw" replaces the key=value list (logged in train_args.json).
ov_file = ROOT / "overrides" / f"{a.exp}.json"
# A gate file overrides/<exp>.gate holds the job until a watcher has written (or decided not to write) the override.
gate = ROOT / "overrides" / f"{a.exp}.gate"
if gate.exists():
    print(f"GATE {gate}: waiting", flush=True)
    while gate.exists():
        time.sleep(30)
override = None
if ov_file.exists():
    override = json.loads(ov_file.read_text())
    print(f"OVERRIDE {ov_file}: {override}", flush=True)
    a.exp = override.get("exp", a.exp); a.model = override.get("model", a.model); a.data = override.get("data", a.data)
    if "kw" in override:
        rest = [f"{k}={v}" for k, v in override["kw"].items()]
kw = dict(kv.split("=", 1) for kv in rest if kv != "--")
kw = {k: parse(v) for k, v in kw.items()}
args = dict(data=a.data, project=str(ROOT / "runs"), name=a.exp, exist_ok=True, workers=12, plots=False,
            fliplr=0.5, flipud=0.5, degrees=10.0, seed=0, deterministic=False)
args.update(kw)
(ROOT / "runs" / a.exp).mkdir(parents=True, exist_ok=True)
(ROOT / "runs" / a.exp / "train_args.json").write_text(json.dumps({"model": a.model, "override": override, **args}, indent=1))
model = YOLO(str(ROOT / "weights" / a.model) if (ROOT / "weights" / a.model).exists() else a.model)
model.train(**args)
