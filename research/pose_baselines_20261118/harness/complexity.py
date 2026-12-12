#!/usr/bin/env python3
"""Model size and compute of a method's predictor, measured the same way for every method.

    python complexity.py --predictor P.py --config C.json --labels data/val.jsonl --crops 50 --out cx.json [--weights f1 f2 ...]

- parameters: every torch.nn.Module reachable from the Predictor object (attributes, lists, dicts, one level
  of nested objects), de-duplicated by tensor identity; trainable vs frozen (requires_grad) and total.
- weights_mb: size of the weight files passed with --weights.
- gflops_per_crop: torch.utils.flop_counter.FlopCounterMode around predict() on --crops crops, divided by the
  number of crops (counts matmul/conv/attention ops executed by PyTorch: networks plus any torch
  post-processing; numpy/CPU post-processing is not counted and is reported as such).
"""
import argparse, gc, importlib.util, json, os
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.flop_counter import FlopCounterMode

def modules(obj, seen=None, depth=0):
    seen = seen if seen is not None else set()
    if id(obj) in seen or depth > 4: return []
    seen.add(id(obj)); found = []
    if isinstance(obj, torch.nn.Module): return [obj]
    items = []
    if isinstance(obj, dict): items = list(obj.values())
    elif isinstance(obj, (list, tuple, set)): items = list(obj)
    elif hasattr(obj, "__dict__") and not isinstance(obj, (str, bytes, np.ndarray, torch.Tensor)):
        items = list(vars(obj).values())
    for it in items: found += modules(it, seen, depth + 1)
    return found

ap = argparse.ArgumentParser()
ap.add_argument("--predictor", required=True); ap.add_argument("--config"); ap.add_argument("--labels", required=True)
ap.add_argument("--crops", type=int, default=50); ap.add_argument("--device", default="cuda"); ap.add_argument("--batch", type=int, default=1)
ap.add_argument("--out"); ap.add_argument("--weights", nargs="*", default=[])
a = ap.parse_args()
spec = importlib.util.spec_from_file_location("mp", a.predictor); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
cfg = json.loads(Path(a.config).read_text()) if a.config else {}
pred = mod.Predictor(a.device, **cfg)
mods = modules(pred); tensors = {}
for m in mods:
    for p in m.parameters(): tensors[id(p)] = p
    for b in m.buffers(): pass
train = sum(p.numel() for p in tensors.values() if p.requires_grad); total = sum(p.numel() for p in tensors.values())
root = Path(a.labels).parent; rows = [json.loads(l) for l in open(a.labels)][: a.crops]
imgs = [np.asarray(Image.open(root / r["image"]).convert("RGB")) for r in rows]
pred.predict(imgs[:2])                                  # warm-up (compilation, lazy init) outside the count
fc = FlopCounterMode(display=False)
with fc:
    for i in range(0, len(imgs), a.batch): pred.predict(imgs[i:i + a.batch])
flops = fc.get_total_flops()
res = {"predictor": a.predictor, "config": a.config, "torch_modules_found": len(mods),
       "params_total": int(total), "params_trainable_flag": int(train), "params_frozen_flag": int(total - train),
       "weights_mb": round(sum(os.path.getsize(w) for w in a.weights) / 1e6, 2) if a.weights else None,
       "gflops_per_crop": round(flops / len(imgs) / 1e9, 2), "crops_counted": len(imgs),
       "note": "FLOPs count PyTorch ops only; numpy/OpenCV/CPU post-processing not included"}
print(json.dumps(res, indent=1))
if a.out: Path(a.out).write_text(json.dumps(res, indent=1))
