#!/usr/bin/env python3
"""OKS-scale probe: YOLO26-pose's assigner scores anchors by keypoint OKS with area = GT box area * 0.53 and
sigma = 1/K, so the score target of an arm depends on its box area, i.e. on its length AND its orientation
(an axis-aligned arm has a thin box, a diagonal one a near-square box). Does recall/score follow box 'fill'?
    python oks_probe.py --pkl runs/e001/rawviews_best_640_0.7_0.01.pkl
fill = box area / L^2 of the GT arm (box = extent + 6 px pad as in convert.py).
"""
import argparse, json, pickle, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from postproc import VIEWS, fuse_views
from fasteval import FastEval
ap = argparse.ArgumentParser(); ap.add_argument("--pkl", required=True); ap.add_argument("--tta", type=int, default=1)
a = ap.parse_args()
pv = pickle.loads(Path(a.pkl).read_bytes())
rows = [json.loads(l) for l in open("/workspace/pb/data/val.jsonl")]
FE = FastEval(rows); idx = {v: i for i, v in enumerate(VIEWS[8])}
fused = [fuse_views([pv[c][idx[v]] for v in VIEWS[a.tta]], 4.0, 0.01)[:2] for c in range(len(rows))]
P = FE.prep(fused, 0.01)
recs = []  # per GT arm: length, fill, best score of a candidate within 8 px
for (s, CG, *_), g in zip(P, FE.gts):
    for j, arm in enumerate(g):
        L = np.sum(np.linalg.norm(np.diff(arm, axis=0), axis=1))
        w, h = np.ptp(arm, 0) + 12
        fill = w * h / max(L, 1) ** 2
        near = np.where(CG[:, j] <= 8)[0] if len(s) else []
        recs.append((L, fill, float(s[near].max()) if len(near) else 0.0))
R = np.array(recs)
print("GT arms", len(R))
for lo, hi in [(0, 40), (40, 80), (80, 120), (120, 999)]:
    m = (R[:, 0] >= lo) & (R[:, 0] < hi)
    qs = np.quantile(R[m, 1], [0, 1 / 3, 2 / 3, 1])
    out = []
    for k in range(3):
        mm = m & (R[:, 1] >= qs[k]) & (R[:, 1] <= qs[k + 1])
        out.append(f"fill {qs[k]:.2f}-{qs[k+1]:.2f}: n {mm.sum()} med best-score {np.median(R[mm, 2]):.3f} recall@0.15 {(R[mm, 2] >= 0.15).mean():.2f}")
    print(f"len {lo}-{hi}:", " | ".join(out))
