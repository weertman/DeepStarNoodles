#!/usr/bin/env python3
"""Our published pipeline on the exported crops: hydra.pt + tracer.pt, invalid-seed threshold 0.6."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
from PIL import Image
sys.path.insert(0, "$DSN_REPO/CORE")
from deepstarnoodles.hydra import HydraPredictor, HydraInferConfig
from deepstarnoodles.noodle_tracer import load_noodle_tracer_checkpoint, resolve_invalid_seed_threshold, trace_arms_noodle_batch

ap = argparse.ArgumentParser()
ap.add_argument("--labels", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--models", default="$DSN_REPO/MODELS")
ap.add_argument("--device", default="cpu"); ap.add_argument("--batch", type=int, default=8)
a = ap.parse_args()
torch.set_num_threads(32)
root = Path(a.labels).parent
rows = [json.loads(l) for l in open(a.labels)]
hydra = HydraPredictor(Path(a.models) / "hydra.pt", HydraInferConfig(device=a.device))
tracer, params, _, _ = load_noodle_tracer_checkpoint(str(Path(a.models) / "tracer.pt"), device=a.device)
params = resolve_invalid_seed_threshold(params)
out, t0 = {}, time.time()
with torch.no_grad():
    for i in range(0, len(rows), a.batch):
        b = rows[i:i + a.batch]
        imgs = [np.asarray(Image.open(root / r["image"]).convert("RGB")) for r in b]
        x = hydra.preprocess_batch(imgs).to(hydra.device)
        raw, _ = hydra.predict_tensor_batch(x)
        for r, arms in zip(b, trace_arms_noodle_batch(raw, x, tracer, params)):
            out[r["uid"]] = [np.asarray(arm["polyline"], float).round(3).tolist() for arm in arms]
json.dump(out, open(a.out, "w"))
print("crops", len(out), "seconds", round(time.time() - t0, 1))
