#!/usr/bin/env python3
"""Candidate oracle of an arm run: fraction of val GT arms with any WIDE candidate within 4 / 8 px (paper chamfer cost),
number of WIDE candidates, and the same restricted to short (< 80 px) GT arms.  $PY oracle.py ../runs_arm/NAME [...]"""
import pickle, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from s1fit import ev  # noqa: E402

G = ev.gt("val")
for d in sys.argv[1:]:
    C = pickle.load(open(Path(d) / "val_cands.pkl", "rb"))
    hit4 = hit8 = n = ns = s8 = nc = 0
    for u, g in G.items():
        arms = C[u]["arms"]; nc += len(arms)
        L = np.array([np.linalg.norm(np.diff(x, axis=0), axis=1).sum() for x in g])
        if arms:
            m = ev.cost([a["polyline"] for a in arms], g).min(0)
        else:
            m = np.full(len(g), np.inf)
        hit4 += (m <= 4).sum(); hit8 += (m <= 8).sum(); n += len(g); ns += (L < 80).sum(); s8 += ((m <= 8) & (L < 80)).sum()
    print(f"{Path(d).name}: oracle@8 {hit8 / n:.4f} oracle@4 {hit4 / n:.4f} short(<80) oracle@8 {s8 / ns:.4f} (n {ns}) wide cands {nc}")
