"""Representation ceiling on val GT arms: Chamfer (scorer's definition) of K equal-arc points joined by straight
segments, and of a least-squares cubic B-spline with M control points sampled densely, against the GT arm."""
import sys, numpy as np
sys.path.insert(0, "$CAMPAIGN/ours_hc")
import hc
from scipy.spatial.distance import cdist
from scipy.interpolate import make_lsq_spline
def arc(p):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
def kpts(g, K):
    s = arc(g); t = np.linspace(0, s[-1], K)
    return np.stack([np.interp(t, s, g[:, 0]), np.interp(t, s, g[:, 1])], 1)
def bspl(g, M, k=3):
    s = arc(g); u = s / max(s[-1], 1e-6)
    inner = np.linspace(0, 1, M - k + 1)[1:-1]
    t = np.r_[[0] * (k + 1), inner, [1] * (k + 1)]
    try:
        sp = make_lsq_spline(u, g, t, k=k)
    except Exception:
        return g
    return sp(np.linspace(0, 1, 200))
def ch(a, b):
    a = hc._resample_polyline(a, spacing=2.0); D = cdist(a, b)
    return 0.5 * (D.min(1).mean() + D.min(0).mean())
arms = [np.asarray(g, float) for r in hc.ROWS for g in r["arms_gt"]]
rng = np.random.default_rng(0); idx = rng.choice(len(arms), 1500, replace=False)
arms = [arms[i] for i in idx]
L = np.array([arc(g)[-1] for g in arms])
print("arms", len(arms), "median length", np.median(L), "p90", np.percentile(L, 90))
for name, fn in [("K8", lambda g: kpts(g, 8)), ("K12", lambda g: kpts(g, 12)), ("K16", lambda g: kpts(g, 16)),
                 ("K24", lambda g: kpts(g, 24)), ("K32", lambda g: kpts(g, 32)),
                 ("Bspl M6", lambda g: bspl(g, 6)), ("Bspl M8", lambda g: bspl(g, 8)), ("Bspl M10", lambda g: bspl(g, 10)), ("Bspl M12", lambda g: bspl(g, 12))]:
    c = np.array([ch(fn(g), g) for g in arms])
    long = L >= 140
    print(f"{name:9s} chamfer mean {c.mean():.3f} p95 {np.percentile(c,95):.3f} max {c.max():.2f} | long arms mean {c[long].mean():.3f} p95 {np.percentile(c[long],95):.3f} | frac>1px {np.mean(c>1):.3f}")
