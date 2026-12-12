"""H32b diagnostic: straighten the base end: replace the polyline's first segment (arclength < s0) by the extension
of a line fitted to arclength [s0, s1]; report base error on 8-px matches and F1.   diag_basestraight.py PREDS"""
import sys, json, numpy as np
sys.path[:0] = ["$CAMPAIGN/ours_hc",
                "$CAMPAIGN/ours_hc/stage2"]
import hc
from s1fit import ev
P = json.load(open(sys.argv[1])); rows = {r["uid"]: r for r in hc.rows("val")}
def straighten(p, s0, s1):
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1); c = np.r_[0, np.cumsum(seg)]
    if c[-1] < s1 + 5: return p
    m = (c >= s0) & (c <= s1)
    if m.sum() < 3: return p
    q = p[m]; mu = q.mean(0); _, _, vt = np.linalg.svd(q - mu); d = vt[0]
    if np.dot(p[m][-1] - p[m][0], d) < 0: d = -d
    k = c < s0
    newp = p.copy()
    newp[k] = mu + np.outer(c[k] - c[m].mean(), d)
    return newp
for s0, s1 in ((0, 0), (8, 30), (12, 40), (16, 50), (20, 60)):
    Q = {u: [straighten(np.asarray(a, float), s0, s1) if s0 else np.asarray(a, float) for a in v if len(a) >= 2] for u, v in P.items()}
    s = ev.score_polys(Q, tols=(2, 4, 8))
    print(f"s0 {s0} s1 {s1}: F1@8 {s['f1_8']:.4f} F1@4 {s['f1_4']:.4f} F1@2 {s['f1_2']:.4f}")
