"""Merge a dropped duplicate trace into the kept one instead of discarding it.

merge_into(K, D): average the overlapping part (each K vertex moves toward its nearest point on D when within r px)
and optionally prepend D's proximal piece if D starts further toward the base and joins K at K's base.
"""
import sys
import numpy as np
sys.path.insert(0, "$CAMPAIGN/core_snapshot")
from deepstarnoodles.dataset import _resample_polyline


def _dense(p, s=1.0):
    p = np.asarray(p, np.float64)
    return _resample_polyline(p, spacing=s) if len(p) >= 2 else p


def merge_into(K, D, r=6.0, w=0.5, extend_base=True, extend_tip=False, join_px=3.0, base_gate=8.0, avg=True):
    K = np.asarray(K, np.float64); D = np.asarray(D, np.float64)
    Dd = _dense(D)
    out = K.copy()
    if avg:
        dist = np.sqrt(((K[:, None] - Dd[None]) ** 2).sum(-1))
        j = dist.argmin(1); dm = dist[np.arange(len(K)), j]
        on = dm < r
        out[on] = K[on] + w * (Dd[j[on]] - K[on])
        out[0], out[-1] = (K[0] + w * (Dd[j[0]] - K[0])) if on[0] else K[0], K[-1]
    if extend_base:
        Kd = _dense(out)
        dk = np.sqrt(((Dd[:, None] - Kd[None]) ** 2).sum(-1)).min(1)
        idx = np.nonzero(dk <= join_px)[0]
        if len(idx) and idx[0] >= 4:  # D has >= 4 px before it joins K
            jn = idx[0]
            if np.linalg.norm(Dd[jn] - out[0]) <= base_gate:
                out = np.concatenate([Dd[:jn:4], out])
    if extend_tip:
        Kd = _dense(out)
        dk = np.sqrt(((Dd[:, None] - Kd[None]) ** 2).sum(-1)).min(1)
        idx = np.nonzero(dk <= join_px)[0]
        if len(idx) and len(Dd) - 1 - idx[-1] >= 4:
            jn = idx[-1]
            if np.linalg.norm(Dd[jn] - out[-1]) <= base_gate:
                out = np.concatenate([out, Dd[jn + 1::4]])
    return _resample_polyline(out.astype(np.float64), spacing=4.0) if len(out) >= 2 else out
