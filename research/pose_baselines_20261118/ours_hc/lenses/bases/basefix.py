"""Learned base-endpoint corrector (bases lens).

For each traced arm, sample the raw Hydra logits on a grid in the arm's local frame at its base
(t = unit vector from the base toward the trace 8 px in, n = its normal), add a few scalar features,
and predict the annotated base's offset (s along -t... see sign below, n laterally) with a gradient-boosted
regressor fitted on train1000 only.  Then move the polyline's base end.

Sign convention: s > 0 means the GT base lies DISTAL of the predicted base (inside the trace).
"""
import numpy as np, torch
from scipy.ndimage import map_coordinates

SS = np.arange(-16, 13, 2.0)          # along-arm offsets (negative = proximal, beyond the base)
NN = np.arange(-8, 9, 2.0)            # lateral offsets
CH = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]   # support, centre, dx, dy, progress, mouth, madreporite, anus, base, tip (raw logits)

def frame(d, k_px=8.0):
    cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(d, axis=0), axis=1))])
    k = min(int(np.searchsorted(cum, k_px)), len(d) - 1)
    t = d[k] - d[0]; t = t / (np.linalg.norm(t) + 1e-9)
    return t, np.array([-t[1], t[0]]), cum

def arm_features(raw, arms, end="base"):
    """raw: np.float32 [C,H,W] logits (only CH used). Returns X [n_arms, F] and frames."""
    polys = [np.asarray(a["polyline"], np.float64)[::(1 if end == "base" else -1)] for a in arms]
    if not polys: return np.zeros((0, 0)), []
    bases = np.array([p[0] for p in polys]); cen = bases.mean(0) if len(bases) else np.zeros(2)
    radii = np.linalg.norm(bases - cen, axis=1); medr = np.median(radii)
    gs, gn = np.meshgrid(SS, NN, indexing="ij"); gs = gs.ravel(); gn = gn.ravel()
    X, F = [], []
    for a, d, rr in zip(arms, polys, radii):
        t, n, cum = frame(d)
        pts = d[0] + gs[:, None] * t + gn[:, None] * n
        smp = np.stack([map_coordinates(raw[c], [pts[:, 1], pts[:, 0]], order=1, mode="nearest") for c in CH])
        # rotate direction field into the local frame
        dxs, dys = smp[2].copy(), smp[3].copy()
        smp[2] = np.tanh(dxs) * t[0] + np.tanh(dys) * t[1]; smp[3] = np.tanh(dxs) * n[0] + np.tanh(dys) * n[1]
        rad = d[0] - cen; rn = np.linalg.norm(rad) + 1e-9
        sc = [cum[-1], len(d), a.get("steps", 0), a.get("tip_score", 0), a.get("base_score", 0), a.get("state_confidence", 0),
              len(arms), rr, rr - medr, medr, float(np.dot(rad / rn, -t)), float(np.dot(rad / rn, n))]
        X.append(np.concatenate([smp.ravel(), sc])); F.append((t, n))
    return np.asarray(X, np.float32), F

def targets(d, g, t, n):
    v = np.asarray(g[0], float) - d[0]
    return float(np.dot(v, t)), float(np.dot(v, n))

def move_base(d, s, nlat=0.0, blend_px=12.0):
    """Move the base end of polyline d: s>0 trims s px off the base, s<0 extends straight by -s px.
    nlat shifts the new base laterally, fading linearly to 0 over blend_px along the arm."""
    d = np.asarray(d, np.float64)
    t, n, cum = frame(d)
    if s < 0:
        d = np.vstack([d[0] + t * s, d]); cum = np.concatenate([[0], cum - s])
    elif s > 0:
        if cum[-1] - s < 8: return d
        j = int(np.searchsorted(cum, s)); j = max(j, 1)
        tt = (s - cum[j - 1]) / max(cum[j] - cum[j - 1], 1e-9); q = d[j - 1] + tt * (d[j] - d[j - 1])
        d = np.vstack([q, d[j:]]); cum = np.concatenate([[0], cum[j:] - s])
    if nlat:
        w = np.clip(1 - cum / blend_px, 0, 1)
        d = d + (nlat * w)[:, None] * n[None]
    return d
