#!/usr/bin/env python3
"""Uniform weight soup of checkpoints that share an architecture (keys of the first checkpoint; extra keys of the
others, e.g. an o2m score head, are dropped). Args of the first checkpoint are kept.

    python soup.py --out ../runs/soup/s.pt ../runs/r2d_ft_ctrl/ep008.pt ../runs/r3e_ft_dupneg/ep008.pt
"""
import argparse, torch
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("ckpts", nargs="+"); a = ap.parse_args()
sds = [torch.load(c, map_location="cpu", weights_only=False) for c in a.ckpts]
base = sds[0]; out = {}
for k, v in base["model"].items():
    if v.is_floating_point():
        out[k] = sum(s["model"][k].float() for s in sds) / len(sds)
        out[k] = out[k].to(v.dtype)
    else:
        out[k] = v
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
torch.save({"model": out, "epoch": base.get("epoch"), "args": base["args"], "soup_of": a.ckpts}, a.out)
print("soup of", len(sds), "->", a.out)
