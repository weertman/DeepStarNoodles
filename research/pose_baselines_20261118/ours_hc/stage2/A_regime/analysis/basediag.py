#!/usr/bin/env python3
"""Signed end errors of 8-px matches on val: along-arm (positive = prediction stops SHORT of the GT end, negative =
overshoot past it, measured on the GT polyline / its extension) and perpendicular. usage: basediag.py RUN [preds file]"""
import sys, json
from pathlib import Path
import numpy as np
S2 = Path("$CAMPAIGN/ours_hc/stage2")
sys.path[:0] = [str(S2.parent), str(S2)]
from s1fit import ev

run = sys.argv[1]; fn = sys.argv[2] if len(sys.argv) > 2 else "val_preds.json"
P = json.load(open(S2 / "runs" / run / fn)) if not run.startswith("/") else json.load(open(run))
G = ev.gt("val")

def greedy(C, tol):
    m = {}
    if C.size == 0: return m
    order = np.argsort(C, axis=None, kind="stable"); ud = set()
    for f in order:
        i, j = divmod(int(f), C.shape[1])
        if C[i, j] > tol: break
        if i in ud or j in m: continue
        ud.add(i); m[j] = (i, float(C[i, j]))
    return m

def signed(pt, g, end):
    # g ordered base->tip; for 'base', the GT end is g[0] and inward direction is g[0]->g[k]
    g = np.asarray(g, float)
    if end == "tip": g = g[::-1]
    seg = np.diff(g, axis=0); L = np.linalg.norm(seg, axis=1); cum = np.r_[0, np.cumsum(L)]
    # direction at the end over the first ~10 px
    k = min(np.searchsorted(cum, 10.0), len(g) - 1); d = g[k] - g[0]; d /= max(np.linalg.norm(d), 1e-6)
    v = pt - g[0]; along = float(v @ d); perp = float(abs(v[0] * d[1] - v[1] * d[0]))
    return along, perp

rows = {"base": [], "tip": []}
for u, g in G.items():
    ps = [np.asarray(p, float) for p in P.get(u, []) if len(p) >= 2]
    m = greedy(ev.cost(ps, g), 8.0)
    for j, (i, c) in m.items():
        for e, idx in (("base", 0), ("tip", -1)):
            a, p = signed(ps[i][idx], g[j], e); rows[e].append((a, p, c))
out = {}
for e, r in rows.items():
    r = np.array(r); a, p = r[:, 0], r[:, 1]
    out[e] = dict(n=len(r), along_mean=round(float(a.mean()), 2), along_med=round(float(np.median(a)), 2),
                  short_gt4=round(float((a > 4).mean()), 3), over_gt4=round(float((a < -4).mean()), 3),
                  perp_med=round(float(np.median(p)), 2), perp_gt4=round(float((p > 4).mean()), 3),
                  dist_med=round(float(np.median(np.hypot(a, p))), 2))
print(json.dumps(dict(run=run, file=fn, **out)))
