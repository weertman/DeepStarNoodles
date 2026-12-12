#!/usr/bin/env python3
"""Is the lateral error Hydra's or the tracer's? For 8-px matched arms (chain), at GT interior points: the signed
lateral offset (along the GT normal, -8..8 px) of (a) Hydra's centreline ridge (argmax of sigmoid centreline), and
(b) the predicted polyline. usage: ridge.py RUN [split=val]"""
import sys, json
from pathlib import Path
import numpy as np, torch
from scipy.ndimage import map_coordinates
from scipy.spatial.distance import cdist
S2 = Path("$CAMPAIGN/ours_hc/stage2")
sys.path[:0] = [str(S2.parent), str(S2)]
import hc
from hc import _resample_polyline
from s1fit import ev

run = sys.argv[1]
P = json.load(open(S2 / "A_regime/runs" / run / "val_preds.json")) if (S2 / "A_regime/runs" / run).exists() else json.load(open(S2 / "runs" / run / "val_preds.json"))
G = ev.gt("val"); offs = np.arange(-8, 8.25, 0.25)
H, Pd, HP = [], [], []
for u, g in G.items():
    ps = [np.asarray(p, float) for p in P.get(u, []) if len(p) >= 2]
    C = ev.cost(ps, g)
    if C.size == 0: continue
    raw = torch.load(hc.SPLITS["val"][1] / f"{u}.pt")["raw"]; cen = torch.sigmoid(raw[1].float()).numpy()
    order = np.argsort(C, axis=None); ud, ug = set(), set()
    for f in order:
        i, j = divmod(int(f), C.shape[1])
        if C[i, j] > 8: break
        if i in ud or j in ug: continue
        ud.add(i); ug.add(j)
        gr = _resample_polyline(g[j], spacing=4.0)
        if len(gr) < 9: continue
        t = np.gradient(gr, axis=0); t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-6); nrm = np.stack([-t[:, 1], t[:, 0]], 1)
        core = slice(3, len(gr) - 3)
        pts = gr[core][:, None, :] + offs[None, :, None] * nrm[core][:, None, :]
        v = map_coordinates(cen, [pts[..., 1].ravel(), pts[..., 0].ravel()], order=1).reshape(pts.shape[:2])
        h = offs[v.argmax(1)]
        pr = _resample_polyline(ps[i], spacing=0.5); d = pr[None] - gr[core][:, None]
        k = np.argmin((d ** 2).sum(-1), 1); pp = (d[np.arange(len(k)), k] * nrm[core]).sum(1)
        ok = v.max(1) > 0.3
        H += list(h[ok]); Pd += list(pp[ok]); HP += list((pp - h)[ok])
H, Pd, HP = map(np.asarray, (H, Pd, HP))
print(json.dumps(dict(run=run, n_pts=len(H), hydra_ridge_abs_med=round(float(np.median(abs(H))), 2), hydra_ridge_abs_mean=round(float(np.mean(abs(H))), 2),
                      pred_abs_med=round(float(np.median(abs(Pd))), 2), pred_abs_mean=round(float(np.mean(abs(Pd))), 2),
                      pred_minus_ridge_abs_med=round(float(np.median(abs(HP))), 2), corr=round(float(np.corrcoef(H, Pd)[0, 1]), 3))))
