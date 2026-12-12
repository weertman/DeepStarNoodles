"""Signed along-arm offsets of predicted base/tip vs GT for 8-px matches (positive = toward the tip / beyond the tip)."""
import sys, json, numpy as np
sys.path.insert(0, "$CAMPAIGN/ours_hc")
import hc
from hc import _resample_polyline
from scipy.spatial.distance import cdist
P = json.load(open(sys.argv[1])); rows = hc.rows("val"); out = []
for r in rows:
    gt = [np.asarray(g, float) for g in r["arms_gt"]]; dec = [np.asarray(d, float).reshape(-1, 2) for d in P[r["uid"]]]
    pairs = []
    for i, d in enumerate(dec):
        if len(d) < 2: continue
        dd = _resample_polyline(d, spacing=2.0)
        for j, g in enumerate(gt):
            D = cdist(dd, g); pairs.append((0.5 * (D.min(1).mean() + D.min(0).mean()), i, j, dd, g))
    pairs.sort(key=lambda t: t[0]); ud, ug = set(), set()
    for c, i, j, dd, g in pairs:
        if c > 8: break
        if i in ud or j in ug: continue
        ud.add(i); ug.add(j)
        k = min(len(g) - 1, 5); ub = (g[k] - g[0]); ub /= np.linalg.norm(ub) + 1e-9
        ut = (g[-1] - g[-1 - k]); ut /= np.linalg.norm(ut) + 1e-9
        nb = np.array([-ub[1], ub[0]]); nt = np.array([-ut[1], ut[0]])
        db = dd[0] - g[0]; dt = dd[-1] - g[-1]
        out.append((c, db @ ub, db @ nb, dt @ ut, dt @ nt))
a = np.array(out)
for lo, hi in ((0, 4), (4, 8)):
    m = (a[:, 0] >= lo) & (a[:, 0] < hi)
    print(f"cost {lo}-{hi} n {m.sum()}: base along med {np.median(a[m,1]):+.2f} mean {a[m,1].mean():+.2f} (frac distal {np.mean(a[m,1]>0):.2f}) |across| med {np.median(np.abs(a[m,2])):.2f}"
          f" || tip along med {np.median(a[m,3]):+.2f} mean {a[m,3].mean():+.2f} (frac beyond {np.mean(a[m,3]>0):.2f}) |across| med {np.median(np.abs(a[m,4])):.2f}")
