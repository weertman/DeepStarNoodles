"""Base-refinement geometry (train labels only).

For every crop: human bases b_i = arms_raw[i][0]; arm axis direction at the base (unit vector from the point 10 px
along the arm back to the base, i.e. pointing inward); a disc centre; a smooth closed "base curve" r(theta) fitted
robustly to the human bases in polar coordinates around the centre (Fourier order 0/1/2 by arm count); and each arm's
refined base = the point where the arm's own centreline (extended straight inward along its base tangent, or trimmed
along the polyline) crosses that curve.

The refinement keeps each animal's own typical base radius (the curve is fitted to its bases) and removes the
arm-to-arm scatter along the arm axis; it does not move bases sideways off the annotated centreline.
"""
from __future__ import annotations
import json, math
from pathlib import Path
import numpy as np

B = Path("$CAMPAIGN")


def arclen_cum(p):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]


def point_at(p, s):
    """point at arc length s along polyline p (s may be negative: straight extension along the base tangent)."""
    c = arclen_cum(p)
    if s >= 0:
        s = min(s, c[-1])
        return np.array([np.interp(s, c, p[:, 0]), np.interp(s, c, p[:, 1])])
    d = inward_dir(p)
    return p[0] + d * (-s)


def inward_dir(p, L=10.0):
    """unit vector at the base pointing away from the arm (towards the disc), from the point L px along the arm."""
    c = arclen_cum(p)
    q = np.array([np.interp(min(L, c[-1]), c, p[:, 0]), np.interp(min(L, c[-1]), c, p[:, 1])])
    v = p[0] - q
    n = np.linalg.norm(v)
    return v / n if n > 1e-6 else np.array([0.0, 0.0])


def axis_centre(bases, dirs):
    """least-squares point closest to all inward arm-axis lines (b_i + t d_i)."""
    A = np.zeros((2, 2)); y = np.zeros(2)
    for b, d in zip(bases, dirs):
        P = np.eye(2) - np.outer(d, d)
        A += P; y += P @ b
    try:
        return np.linalg.solve(A + 1e-6 * np.eye(2), y)
    except np.linalg.LinAlgError:
        return bases.mean(0)


def design(theta, K):
    cols = [np.ones_like(theta)]
    for k in range(1, K + 1):
        cols += [np.cos(k * theta), np.sin(k * theta)]
    return np.stack(cols, 1)


def fit_curve(bases, c, K, iters=10, huber=3.0):
    """robust (Huber IRLS) Fourier fit r(theta) to the base radii around centre c. Returns coef, residuals."""
    v = bases - c
    th = np.arctan2(v[:, 1], v[:, 0]); r = np.linalg.norm(v, axis=1)
    X = design(th, K); w = np.ones(len(r))
    for _ in range(iters):
        W = np.sqrt(w)[:, None]
        coef, *_ = np.linalg.lstsq(X * W, r * W[:, 0], rcond=None)
        res = r - X @ coef
        k = huber * max(1.4826 * np.median(np.abs(res)), 1.0) / 2.0   # Huber threshold 1.5 robust sigma (huber=3)
        w = np.where(np.abs(res) <= k, 1.0, k / np.maximum(np.abs(res), 1e-9))
    return coef, res


def curve_r(coef, theta):
    K = (len(coef) - 1) // 2
    return design(np.atleast_1d(theta), K) @ coef


def order_for(n):
    return 0 if n < 4 else (1 if n < 8 else 2)


def points_at(p, ss):
    """vectorised point_at for an array of arc lengths."""
    c = arclen_cum(p); d = inward_dir(p); ss = np.asarray(ss, float)
    pos = np.clip(ss, 0, c[-1])
    q = np.stack([np.interp(pos, c, p[:, 0]), np.interp(pos, c, p[:, 1])], 1)
    neg = ss < 0
    q[neg] = p[0] + d[None] * (-ss[neg])[:, None]
    return q


def refine_arm(p, c, coef, max_move=12.0, step=0.25):
    """signed arc shift s* (negative = base moved inward / arm extended, positive = trimmed) where the arm crosses
    the fitted curve; None if there is no crossing within +-max_move."""
    ss = np.arange(-max_move, max_move + 1e-9, step)
    L = arclen_cum(p)[-1]
    ss = ss[ss < L - 4.0]
    if len(ss) < 2:
        return None
    v = points_at(p, ss) - c
    f = np.linalg.norm(v, axis=1) - curve_r(coef, np.arctan2(v[:, 1], v[:, 0]))
    idx = np.where(np.sign(f[:-1]) != np.sign(f[1:]))[0]
    if len(idx) == 0:
        return None
    s0 = ss[idx] - f[idx] * (ss[idx + 1] - ss[idx]) / (f[idx + 1] - f[idx])
    return float(s0[np.argmin(np.abs(s0))])


def apply_shift(p, s):
    """new polyline with the base moved by arc shift s (s<0 prepend a straight inward extension; s>0 trim)."""
    if abs(s) < 1e-3:
        return p.copy()
    if s < 0:
        return np.vstack([point_at(p, s)[None], p])
    c = arclen_cum(p)
    k = np.searchsorted(c, s, side="right")
    return np.vstack([point_at(p, s)[None], p[k:]])


def crop_geometry(r, centre="axis", K=None):
    arms = [np.asarray(a, np.float64) for a in r["arms_raw"]]
    bases = np.array([a[0] for a in arms]); dirs = np.array([inward_dir(a) for a in arms])
    n = len(arms)
    if centre == "axis":
        c = axis_centre(bases, dirs)
        # guard: the axis centre must sit inside the base cloud's neighbourhood
        if np.linalg.norm(c - bases.mean(0)) > 0.5 * np.median(np.linalg.norm(bases - bases.mean(0), axis=1)) + 5:
            c = bases.mean(0)
    elif centre == "butthole" and r["landmarks"].get("butthole"):
        c = np.asarray(r["landmarks"]["butthole"][0], float)
    else:
        c = bases.mean(0)
    K = order_for(n) if K is None else K
    coef, res = fit_curve(bases, c, K)
    return dict(arms=arms, bases=bases, dirs=dirs, c=c, K=K, coef=coef, res=res)


def ring_ok(g, max_gap_deg=150.0, min_axis_ratio=0.5, rng=(0.4, 2.0)):
    """is the crop's base cloud ring-like (a disc seen roughly face-on)? Edge-on / partial views fail and keep their
    human bases. Returns (ok, reason)."""
    v = g["bases"] - g["c"]; th = np.sort(np.arctan2(v[:, 1], v[:, 0]))
    gaps = np.diff(np.r_[th, th[0] + 2 * np.pi])
    if np.degrees(gaps.max()) > max_gap_deg:
        return False, "gap"
    ev = np.linalg.eigvalsh(np.cov(g["bases"].T))
    if ev[0] <= 0 or np.sqrt(ev[0] / ev[1]) < min_axis_ratio:
        return False, "flat"
    if g["coef"][0] <= 3:
        return False, "small"
    rr = curve_r(g["coef"], np.linspace(-np.pi, np.pi, 72))
    if rr.min() < rng[0] * g["coef"][0] or rr.max() > rng[1] * g["coef"][0]:
        return False, "shape"
    return True, "ok"
