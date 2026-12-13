"""Ensemble cached Hydra outputs: geometry logits (0-9) = weighted mean over the input caches; x and embedding
channels (10-17) from the FIRST cache (the tracer was trained on the published Hydra's embedding space).
    combine_caches.py OUT IN1 IN2 [...] [--w 0.5,0.5]"""
import argparse, os, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import torch
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("ins", nargs="+"); ap.add_argument("--w", default=None)
a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
w = [float(v) for v in a.w.split(",")] if a.w else [1.0 / len(a.ins)] * len(a.ins)
names = sorted(p.name for p in Path(a.ins[0]).glob("*.pt"))
def one(n):
    if (out / n).is_file(): return
    d = [torch.load(Path(i) / n) for i in a.ins]
    g = sum(wi * di["raw"][:10] for wi, di in zip(w, d))
    tmp = out / (n + ".tmp"); torch.save({"x": d[0]["x"], "raw": torch.cat([g, d[0]["raw"][10:]], 0)}, tmp); tmp.rename(out / n)
torch.set_num_threads(1)
with ThreadPoolExecutor(6) as ex: list(ex.map(one, names))
print("combined", len(names), "->", out)
