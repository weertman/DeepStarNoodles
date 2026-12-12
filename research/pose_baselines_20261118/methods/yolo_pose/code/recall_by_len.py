#!/usr/bin/env python3
"""Recall by GT arm length and precision by family for one or more val prediction files (numpy only).
python recall_by_len.py a.json [b.json ...]"""
import json, sys
from pathlib import Path
import numpy as np
B = Path(__file__).resolve().parents[3]
rows = [json.loads(l) for l in open(B / "data/val.jsonl")]
def rs(p, step=2.0):
    p = np.asarray(p, float); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    t = np.arange(0, d[-1] + 1e-9, step); return np.c_[np.interp(t, d, p[:, 0]), np.interp(t, d, p[:, 1])]
def ch(a, b):
    D = np.linalg.norm(a[:, None] - b[None], axis=2); return 0.5 * (D.min(1).mean() + D.min(0).mean())
bins = [0, 40, 80, 120, 1e9]
for f in sys.argv[1:]:
    P = json.load(open(f)); hit = np.zeros(4); tot = np.zeros(4); fam = {}
    for r in rows:
        gt = [np.asarray(g, float) for g in r["arms_gt"]]; g2 = [rs(g) for g in gt]
        pr = [rs(p) for p in P.get(r["uid"], []) if len(p) >= 2]
        pairs = sorted((ch(p, g), i, j) for i, p in enumerate(pr) for j, g in enumerate(g2))
        ui, uj = set(), set()
        for d, i, j in pairs:
            if d > 8: break
            if i in ui or j in uj: continue
            ui.add(i); uj.add(j)
        for j, g in enumerate(gt):
            L = np.linalg.norm(np.diff(g, axis=0), axis=1).sum(); b = np.searchsorted(bins, L) - 1
            tot[b] += 1; hit[b] += j in uj
        fm = fam.setdefault(r["source_family"], np.zeros(3)); fm += [len(ui), len(pr) - len(ui), len(gt) - len(uj)]
    print(Path(f).name, "recall by length <40/40-80/80-120/>120:", " ".join(f"{h/t:.3f}({int(t)})" for h, t in zip(hit, tot)))
    print("   F1 by family:", " ".join(f"{k}:{2*v[0]/(2*v[0]+v[1]+v[2]):.3f}" for k, v in sorted(fam.items())))
