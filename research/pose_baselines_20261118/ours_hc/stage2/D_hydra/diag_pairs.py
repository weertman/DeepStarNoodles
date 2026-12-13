"""Failure decomposition of a val_preds.json: for 8-px matches, split the matcher cost into lateral / base / tip parts."""
import sys, json, numpy as np
sys.path.insert(0, "$CAMPAIGN/ours_hc")
import hc
from hc import _resample_polyline
from scipy.spatial.distance import cdist
P = json.load(open(sys.argv[1])); rows = hc.rows("val")
rec = []
for r in rows:
    gt = [np.asarray(g, float) for g in r["arms_gt"]]; dec = [np.asarray(d, float).reshape(-1, 2) for d in P[r["uid"]]]
    dec = [d for d in dec if len(d) >= 2]
    pairs = []
    for i, d in enumerate(dec):
        dd = _resample_polyline(d, spacing=2.0)
        for j, g in enumerate(gt):
            D = cdist(dd, g); pairs.append((0.5 * (D.min(1).mean() + D.min(0).mean()), i, j, dd, g, D))
    pairs.sort(key=lambda t: t[0]); ud, ug = set(), set()
    for c, i, j, dd, g, D in pairs:
        if c > 8: break
        if i in ud or j in ug: continue
        ud.add(i); ug.add(j)
        # GT raw base->tip orientation: arms_gt[0] base?  measure both ends of pred vs both ends of gt (oriented by pred start)
        b = np.linalg.norm(dd[0] - g[0]); t = np.linalg.norm(dd[-1] - g[-1])
        if b + t > np.linalg.norm(dd[0] - g[-1]) + np.linalg.norm(dd[-1] - g[0]): b, t = np.linalg.norm(dd[0] - g[-1]), np.linalg.norm(dd[-1] - g[0]); flip = 1
        else: flip = 0
        lat = np.median(D.min(1)); Lp = np.sum(np.linalg.norm(np.diff(dd, axis=0), axis=1)); Lg = np.sum(np.linalg.norm(np.diff(g, axis=0), axis=1))
        rec.append((c, b, t, lat, Lp - Lg, Lg, flip))
    nfn = len(gt) - len(ug); nfp = len(dec) - len(ud)
    rec_fn = nfn
a = np.array(rec)
print("n matched@8", len(a), "flipped", a[:, 6].sum())
for lo, hi in ((0, 2), (2, 4), (4, 6), (6, 8)):
    m = (a[:, 0] >= lo) & (a[:, 0] < hi)
    print(f"cost {lo}-{hi}: n {m.sum():5d}  base med {np.median(a[m,1]):5.1f} p75 {np.percentile(a[m,1],75):5.1f} | tip med {np.median(a[m,2]):5.1f} p75 {np.percentile(a[m,2],75):5.1f}"
          f" | lateral med {np.median(a[m,3]):4.2f} | dLen med {np.median(a[m,4]):+5.1f} |dLen| med {np.median(np.abs(a[m,4])):5.1f} | Lg med {np.median(a[m,5]):5.0f}")
m = (a[:, 0] >= 4) & (a[:, 0] < 8)
print("4-8 band: frac base>10", np.mean(a[m,1]>10).round(3), "tip>10", np.mean(a[m,2]>10).round(3), "lat>3", np.mean(a[m,3]>3).round(3), "pred shorter", np.mean(a[m,4]<0).round(3))
