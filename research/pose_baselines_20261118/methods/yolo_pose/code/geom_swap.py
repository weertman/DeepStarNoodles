#!/usr/bin/env python3
"""Probe: ranking from model A, geometry from model B. Fuse x4 views of each; for every A candidate take the keypoints of
the nearest B candidate (24-pt Chamfer < swap_px), keep A's score. Upper-bound-ish check of how much A loses to loose
keypoints. python geom_swap.py --a A.pkl --b B.pkl"""
import argparse, itertools, json, pickle, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from postproc import VIEWS, fuse_views, _fixed
from fasteval import FastEval
ap = argparse.ArgumentParser(); ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
ap.add_argument("--merge", type=float, default=5.0); ap.add_argument("--swap", default="0,6,10,14")
ap.add_argument("--confs", default="0.2,0.25,0.3,0.35,0.4"); ap.add_argument("--dedup", default="6,7,8")
a = ap.parse_args()
rows = [json.loads(l) for l in open("/workspace/pb/data/val.jsonl")]
FE = FastEval(rows); idx = {v: i for i, v in enumerate(VIEWS[8])}
def fuse(pv): return [fuse_views([pv[c][idx[v]] for v in VIEWS[4]], a.merge, 0.01)[:2] for c in range(len(rows))]
FA = fuse(pickle.loads(Path(a.a).read_bytes())); FB = fuse(pickle.loads(Path(a.b).read_bytes()))
confs = [float(x) for x in a.confs.split(",")]
for sw in [float(x) for x in a.swap.split(",")]:
    out = []
    for (sa, ka), (sb, kb) in zip(FA, FB):
        ka = np.array(ka, copy=True)
        if sw > 0 and len(sa) and len(sb):
            RA = np.stack([_fixed(k) for k in ka]); RB = np.stack([_fixed(k) for k in kb])
            D = np.linalg.norm(RA[:, None, :, None] - RB[None, :, None], axis=4)
            C = 0.5 * (D.min(3).mean(2) + D.min(2).mean(2))
            j = C.argmin(1)
            for i in range(len(sa)):
                if C[i, j[i]] < sw: ka[i] = kb[j[i]]
        out.append((sa, ka))
    P = FE.prep(out, min(confs))
    best = max((dict(conf=c, dedup=d, **FE.evaluate(P, c, d)) for c, d in itertools.product(confs, [float(x) for x in a.dedup.split(",")])), key=lambda r: r["f1"])
    print("swap", sw, {k: round(float(v), 4) for k, v in best.items()}, flush=True)
