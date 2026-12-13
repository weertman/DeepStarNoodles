"""Train labels (train_sub1000): arms per crop, and how often two arms' anchor points collide, per anchor arc fraction."""
import json, numpy as np
from scipy.spatial.distance import cdist
rows = [json.loads(l) for l in open("$CAMPAIGN/data/train_sub1000.jsonl")]
def arcpt(g, f):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(g, axis=0), axis=1))]; t = f * s[-1]
    return np.array([np.interp(t, s, g[:, 0]), np.interp(t, s, g[:, 1])])
n = np.array([len(r["arms_gt"]) for r in rows])
print("crops", len(rows), "arms", n.sum(), "arms/crop median", np.median(n), "p99", np.percentile(n, 99), "max", n.max())
for f in (0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0):
    c4 = c8 = tot = 0
    for r in rows:
        P = np.array([arcpt(np.asarray(g, float), f) for g in r["arms_gt"]])
        if len(P) < 2: tot += len(P); continue
        D = cdist(P, P); np.fill_diagonal(D, 1e9); m = D.min(1)
        c4 += (m < 4).sum(); c8 += (m < 8).sum(); tot += len(P)
    print(f"anchor at arc fraction {f:.2f} (0 = base): arms with another arm's anchor < 4 px {c4/tot:.4f}, < 8 px {c8/tot:.4f}")
