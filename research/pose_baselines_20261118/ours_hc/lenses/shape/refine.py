"""Post-hoc lateral refinement of finished arm polylines onto Hydra's centreline / support maps.

Each polyline (base->tip, xy) is densified, a normal is computed from a smoothed tangent, the map is
sampled along the normal, and a per-point lateral offset is estimated by one of:
  cl_peak  : the centreline-map local maximum nearest the current point (parabolic sub-pixel)
  cl_cent  : centroid of (centreline - floor)+ within +-R (prior-weighted)
  sup_mid  : midpoint of the support>thr run that contains (or is nearest) the point
The offsets are Gaussian-smoothed along the arc, clipped, optionally tapered to zero at the ends, applied,
and the result is resampled at `spacing`.
"""
import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter1d
import sys
sys.path.insert(0, "$CAMPAIGN/core_snapshot")
from deepstarnoodles.dataset import _resample_polyline


def _normals(p, tsig):
    q = gaussian_filter1d(p, tsig, axis=0, mode="nearest") if tsig > 0 and len(p) > 3 else p
    t = np.gradient(q, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
    return np.stack([-t[:, 1], t[:, 0]], 1)


def _sample(img, P):
    return map_coordinates(img, [P[..., 1].ravel(), P[..., 0].ravel()], order=1, mode="constant",
                           cval=0.0).reshape(P.shape[:-1])


def _cl_peak(v, offs, thr):
    """nearest local max (above thr) to offset 0, parabolic refine; nan if none."""
    K, O = v.shape
    c = O // 2
    out = np.full(K, np.nan)
    lm = np.zeros_like(v, bool)
    lm[:, 1:-1] = (v[:, 1:-1] >= v[:, :-2]) & (v[:, 1:-1] >= v[:, 2:]) & (v[:, 1:-1] > thr)
    idx = np.arange(O)
    for k in range(K):
        js = idx[lm[k]]
        if not len(js):
            continue
        j = js[np.argmin(np.abs(js - c))]
        a, b, d = v[k, j - 1], v[k, j], v[k, j + 1]
        den = a - 2 * b + d
        sub = 0.5 * (a - d) / den if abs(den) > 1e-9 else 0.0
        out[k] = offs[j] + np.clip(sub, -0.5, 0.5) * (offs[1] - offs[0])
    return out


def _sup_mid(s, offs, thr):
    K, O = s.shape
    c = O // 2
    out = np.full(K, np.nan)
    st = offs[1] - offs[0]
    for k in range(K):
        m = s[k] > thr
        if not m[c]:
            continue
        lo = c
        while lo > 0 and m[lo - 1]:
            lo -= 1
        hi = c
        while hi < O - 1 and m[hi + 1]:
            hi += 1
        if lo == 0 or hi == O - 1:
            continue  # run not closed within window: no reliable mid
        # sub-pixel edges
        el = offs[lo] - st * (s[k, lo] - thr) / max(s[k, lo] - s[k, lo - 1], 1e-6)
        eh = offs[hi] + st * (s[k, hi] - thr) / max(s[k, hi] - s[k, hi + 1], 1e-6)
        out[k] = 0.5 * (el + eh)
    return out


def refine_polyline(poly, maps, method="cl_peak", R=5.0, ds=1.0, tsig=3.0, osig=3.0, clip=4.0,
                    thr=0.3, taper=0, iters=1, spacing=4.0, keep_ends=False, mix=1.0, cl_floor=0.1,
                    prior=0.0, dead=0.0):
    """maps: (C,H,W) with 0=support prob, 1=centreline prob. Returns refined (N,2) polyline."""
    p = _resample_polyline(np.asarray(poly, np.float32), spacing=ds).astype(np.float64)
    if len(p) < 4:
        return np.asarray(poly, np.float32)
    offs = np.arange(-R, R + 1e-6, 0.5)
    for _ in range(iters):
        nor = _normals(p, tsig / ds)
        P = p[:, None, :] + offs[None, :, None] * nor[:, None, :]
        if method == "cl_peak":
            o = _cl_peak(_sample(maps[1], P), offs, thr)
        elif method == "cl_cent":
            v = np.clip(_sample(maps[1], P) - cl_floor, 0, None)
            if prior > 0:
                v = v * np.exp(-0.5 * (offs / prior) ** 2)[None]
            w = v.sum(1)
            o = np.where(w > 1e-6, (v * offs).sum(1) / np.maximum(w, 1e-9), np.nan)
        elif method == "sup_mid":
            o = _sup_mid(_sample(maps[0], P), offs, thr)
        else:
            raise ValueError(method)
        ok = np.isfinite(o)
        if ok.sum() < 2:
            break
        # fill gaps by interpolation along the arc, then smooth
        k = np.arange(len(o))
        o = np.interp(k, k[ok], o[ok])
        if osig > 0:
            o = gaussian_filter1d(o, osig / ds, mode="nearest")
        if dead > 0:
            o = np.sign(o) * np.maximum(np.abs(o) - dead, 0.0)
        o = np.clip(o, -clip, clip) * mix
        if taper > 0:
            ramp = np.clip(np.minimum(k, k[::-1]) * ds / taper, 0, 1)
            o = o * ramp
        if keep_ends:
            o[0] = o[-1] = 0.0
        p = p + o[:, None] * nor
    return _resample_polyline(p.astype(np.float32), spacing=spacing)


def _gsmooth_oddpad(p, sig):
    """Gaussian smoothing along the arc with point-symmetric (odd) padding at both ends, so straight
    end segments are unchanged and endpoints are not pulled along the tangent."""
    pad = int(np.ceil(4 * sig))
    pad = min(pad, len(p) - 1)
    a = 2 * p[0] - p[1:pad + 1][::-1]
    b = 2 * p[-1] - p[-pad - 1:-1][::-1]
    q = np.concatenate([a, p, b])
    return gaussian_filter1d(q, sig, axis=0, mode="nearest")[pad:pad + len(p)]


def unsharp(poly, sig_px=6.0, lam=1.0, ds=2.0, spacing=4.0, keep_ends=True):
    """De-flatten: p + lam * (p - G_sigma * p).  Pushes points away from their local centre of
    curvature by about lam * sigma^2 * kappa / 2."""
    p = _resample_polyline(np.asarray(poly, np.float32), spacing=ds).astype(np.float64)
    if len(p) < 4:
        return np.asarray(poly, np.float32)
    s = _gsmooth_oddpad(p, sig_px / ds)
    q = p + lam * (p - s)
    if keep_ends:
        q[0], q[-1] = p[0], p[-1]
    return _resample_polyline(q.astype(np.float32), spacing=spacing)


def adjust_ends(poly, base_ext=0.0, tip_ext=0.0, tan_px=8.0, spacing=4.0):
    """Extend (>0) or trim (<0) the base and tip ends along the local tangent (fit over tan_px)."""
    p = _resample_polyline(np.asarray(poly, np.float32), spacing=1.0).astype(np.float64)
    if len(p) < 4:
        return np.asarray(poly, np.float32)
    L = len(p) - 1
    k = int(min(tan_px, L))
    if base_ext < 0:
        p = p[min(int(round(-base_ext)), L - 2):]
    if tip_ext < 0:
        p = p[:len(p) - min(int(round(-tip_ext)), len(p) - 2)]
    if base_ext > 0:
        t = p[0] - p[min(k, len(p) - 1)]; t /= np.linalg.norm(t) + 1e-9
        p = np.vstack([p[0] + base_ext * t, p])
    if tip_ext > 0:
        t = p[-1] - p[-1 - min(k, len(p) - 1)]; t /= np.linalg.norm(t) + 1e-9
        p = np.vstack([p, p[-1] + tip_ext * t])
    return _resample_polyline(p.astype(np.float32), spacing=spacing)
