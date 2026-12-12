#!/usr/bin/env python3
"""Cache the published Hydra's inputs and raw outputs for every crop of a split (stage-1 decoding hill-climb).

Per crop: <uid>.pt with {"x": float16 [3,512,512] preprocessed image (what the tracer reads),
"raw": float32 [18,512,512] raw Hydra output}. Exactly the tensors HydraPredictor gives the tracer.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
from PIL import Image
sys.path.insert(0, "$CAMPAIGN/core_snapshot")
from deepstarnoodles.hydra import HydraPredictor, HydraInferConfig
ap = argparse.ArgumentParser(); ap.add_argument("--labels", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--models", default="$DSN_REPO/MODELS"); a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
hydra = HydraPredictor(Path(a.models) / "hydra.pt", HydraInferConfig(device="cuda"))
root = Path(a.labels).parent; rows = [json.loads(l) for l in open(a.labels)]
with torch.no_grad():
    for i in range(0, len(rows), 8):
        b = rows[i:i + 8]
        x = hydra.preprocess_batch([np.asarray(Image.open(root / r["image"]).convert("RGB")) for r in b]).to(hydra.device)
        raw, _ = hydra.predict_tensor_batch(x)
        for k, r in enumerate(b):
            torch.save({"x": x[k].half().cpu(), "raw": raw[k].float().cpu()}, out / f"{r['uid']}.pt")
print("cached", len(rows))
