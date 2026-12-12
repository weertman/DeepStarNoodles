#!/usr/bin/env python3
"""Run the published Hydra on every crop of a split; store sigmoid support (ch 0), centreline (1), base (8), tip (9),
butthole (7) as uint8 (N,5,512,512) in ../hydra_maps/<split>_u8.npy. Image-based guide for base refinement."""
import json, sys
from pathlib import Path
import numpy as np, torch
from PIL import Image
B = Path("$CAMPAIGN")
sys.path.insert(0, str(B / "core_snapshot"))
from deepstarnoodles.hydra import HydraPredictor, HydraInferConfig
split = sys.argv[1]; CH = [0, 1, 8, 9, 7]
out = Path(__file__).resolve().parents[1] / "hydra_maps"; out.mkdir(exist_ok=True)
rows = [json.loads(l) for l in open(B / "data" / f"{split}.jsonl")]
hydra = HydraPredictor(Path("$DSN_REPO/MODELS/hydra.pt"), HydraInferConfig(device="cuda"))
M = np.lib.format.open_memmap(out / f"{split}_u8.npy", mode="w+", dtype=np.uint8, shape=(len(rows), len(CH), 512, 512))
with torch.no_grad():
    for i in range(0, len(rows), 8):
        b = rows[i:i + 8]
        x = hydra.preprocess_batch([np.asarray(Image.open(B / "data" / r["image"]).convert("RGB")) for r in b]).to(hydra.device)
        raw, _ = hydra.predict_tensor_batch(x)
        M[i:i + len(b)] = (torch.sigmoid(raw[:, CH].float()) * 255).round().byte().cpu().numpy()
M.flush(); print("done", split, len(rows))
