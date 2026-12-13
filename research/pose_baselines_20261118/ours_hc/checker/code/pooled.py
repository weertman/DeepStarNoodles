#!/usr/bin/env python3
"""Two-seed pooled paired group bootstrap: pooled.py NAME ctrlA candA ctrlB candB (uses pboot's cached counts)."""
import sys, json, hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pboot
name, *files = sys.argv[1:]
C = [np.load(pboot.CACHE / f"{hashlib.md5(Path(f).read_bytes()).hexdigest()[:12]}.npy") for f in files]
ctrl, cand = C[0] + C[2], C[1] + C[3]
g = np.array([r["split_group_id"] for r in pboot.ROWS]); ug, inv = np.unique(g, return_inverse=True)
ga = np.zeros((len(ug),) + ctrl.shape[1:]); gb = np.zeros_like(ga); np.add.at(ga, inv, ctrl); np.add.at(gb, inv, cand)
idx = np.random.default_rng(20261126).integers(0, len(ug), (2000, len(ug)))
d = pboot.f1(gb[idx].sum(1)) - pboot.f1(ga[idx].sum(1)); row = dict(name=name, files=files)
for k, t in enumerate(pboot.TOLS):
    fa, fb = float(pboot.f1(ga.sum(0))[k]), float(pboot.f1(gb.sum(0))[k])
    row[f"tol{t:g}"] = dict(control=round(fa, 4), candidate=round(fb, 4), delta=round(fb - fa, 4),
                            ci95=[round(float(np.percentile(d[:, k], q)), 4) for q in (2.5, 97.5)], p_le0=round(float((d[:, k] <= 0).mean()), 4))
print(json.dumps(row))
