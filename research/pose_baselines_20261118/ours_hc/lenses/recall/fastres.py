"""Vectorised copy of deepstarnoodles.dataset._resample_polyline (identical output; checked in chk_fastres.py)."""
import numpy as np


def resample_polyline(points, spacing=1.0):
    pts = np.asarray(points, dtype=np.float32)
    if len(pts) < 2:
        return pts
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(cum[-1])
    if total <= 1e-6:
        return pts[:1]
    d = np.arange(0.0, total, max(float(spacing), 0.25), dtype=np.float32)
    if len(d) == 0 or float(d[-1]) < total:
        d = np.concatenate([d, np.asarray([total], dtype=np.float32)])
    si = np.minimum(np.searchsorted(cum[1:], d, side="left"), len(seg) - 1)
    denom = np.maximum(seg[si].astype(np.float64), 1e-6)
    t = ((d - cum[si]) / denom)[:, None]
    return ((1.0 - t) * pts[si] + t * pts[si + 1]).astype(np.float32)
