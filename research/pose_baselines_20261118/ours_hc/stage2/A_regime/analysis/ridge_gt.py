"""Hydra centreline ridge offset from GT (no predictions) on a split: ridge_gt.py SPLIT [N]"""
import sys, json
from pathlib import Path
import numpy as np, torch
from scipy.ndimage import map_coordinates
S2 = Path("$CAMPAIGN/ours_hc/stage2")
sys.path[:0] = [str(S2.parent), str(S2)]
import hc
from hc import _resample_polyline
split = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 400
offs = np.arange(-8, 8.25, 0.25); H = []
for r in hc.rows(split)[:N]:
    raw = torch.load(hc.SPLITS[split][1] / f"{r['uid']}.pt")["raw"]; cen = torch.sigmoid(raw[1].float()).numpy()
    for g in r["arms_gt"]:
        gr = _resample_polyline(np.asarray(g, float), spacing=4.0)
        if len(gr) < 9: continue
        t = np.gradient(gr, axis=0); t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-6); nrm = np.stack([-t[:, 1], t[:, 0]], 1)
        core = slice(3, len(gr) - 3); pts = gr[core][:, None, :] + offs[None, :, None] * nrm[core][:, None, :]
        v = map_coordinates(cen, [pts[..., 1].ravel(), pts[..., 0].ravel()], order=1).reshape(pts.shape[:2])
        ok = v.max(1) > 0.3; H += list(offs[v.argmax(1)][ok])
H = np.abs(np.asarray(H))
print(split, N, "ridge |offset| median", round(float(np.median(H)), 2), "mean", round(float(H.mean()), 2), "frac>2", round(float((H > 2).mean()), 3), "n", len(H))
