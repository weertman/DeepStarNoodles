#!/usr/bin/env python3
"""Long GT arms (> min_len px) matched by A but missed by B: B's nearest-candidate Chamfer, and the tip/base error.
python miss_diff.py a.json b.json [min_len]   (numpy only; matching as in harness/score.py)"""
import json, sys
from pathlib import Path
import numpy as np
from recall_by_len import rows, rs, ch
A, Bp = (json.load(open(f)) for f in sys.argv[1:3]); ML = float(sys.argv[3]) if len(sys.argv) > 3 else 120


def match(P, r):
    gt = [np.asarray(g, float) for g in r["arms_gt"]]; g2 = [rs(g) for g in gt]
    pr = [rs(p) for p in P.get(r["uid"], []) if len(p) >= 2]
    C = np.array([[ch(p, g) for g in g2] for p in pr]) if pr else np.zeros((0, len(gt)))
    pairs = sorted((C[i, j], i, j) for i in range(len(pr)) for j in range(len(gt)))
    ui, uj, m = set(), set(), {}
    for d, i, j in pairs:
        if d > 8: break
        if i in ui or j in uj: continue
        ui.add(i); uj.add(j); m[j] = i
    return gt, pr, C, m


out = []
for r in rows:
    gt, pa, Ca, ma = match(A, r); _, pb, Cb, mb = match(Bp, r)
    for j, g in enumerate(gt):
        L = np.linalg.norm(np.diff(g, axis=0), axis=1).sum()
        if L < ML or j not in ma or j in mb: continue
        if len(pb) == 0: out.append((L, np.inf, np.nan, np.nan)); continue
        i = int(np.argmin(Cb[:, j])); p = pb[i]
        out.append((L, Cb[i, j], np.linalg.norm(p[-1] - g[-1]), np.linalg.norm(p[0] - g[0])))
o = np.array(out)
print(f"{len(o)} GT arms > {ML:.0f} px hit by A, missed by B")
if len(o):
    c = o[:, 1]
    print("B nearest Chamfer: <=12 px", int((c <= 12).sum()), "12-20", int(((c > 12) & (c <= 20)).sum()), ">20", int((c > 20).sum()))
    near = o[c <= 20]
    print("for those <= 20 px: median tip err %.1f base err %.1f" % (np.nanmedian(near[:, 2]), np.nanmedian(near[:, 3])))
