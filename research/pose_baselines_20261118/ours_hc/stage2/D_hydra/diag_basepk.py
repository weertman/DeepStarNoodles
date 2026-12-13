"""H32 diagnostic: on 8-px matched final arms, is the ensemble base-map peak (or tip-map peak) near the predicted end
closer to the GT end than the predicted end?   diag_basepk.py PREDS CACHE"""
import sys, json, numpy as np, torch
sys.path[:0] = ["$CAMPAIGN/ours_hc",
                "$CAMPAIGN/ours_hc/stage2"]
import hc
from s1fit import ev
from scipy.ndimage import maximum_filter
from pathlib import Path
P = json.load(open(sys.argv[1])); cache = Path(sys.argv[2])
rows = {r["uid"]: r for r in hc.rows("val")}
out = {e: {R: [] for R in (0, 3, 5, 8)} for e in ("base", "tip")}
def greedy(C, tol=8):
    o, ud, ug = [], set(), set()
    for f in np.argsort(C, axis=None):
        i, j = divmod(int(f), C.shape[1])
        if C[i, j] > tol: break
        if i in ud or j in ug: continue
        ud.add(i); ug.add(j); o.append((i, j))
    return o
for u, r in rows.items():
    G = [np.asarray(g, float) for g in r["arms_gt"]]; A = [np.asarray(p, float) for p in P[u] if len(p) >= 2]
    if not G or not A: continue
    raw = torch.load(cache / f"{u}.pt")["raw"].numpy()
    for e, ch, k in (("base", 8, 0), ("tip", 9, -1)):
        m = raw[ch]; pk = (m == maximum_filter(m, 5)) & (m > -2.0)
        ys, xs = np.nonzero(pk); pts = np.stack([xs, ys], 1).astype(float)
        for i, j in greedy(ev.cost(A, G)):
            d0 = A[i][k]; g = G[j][k]
            for R in out[e]:
                q = d0
                if R and len(pts):
                    dd = np.linalg.norm(pts - d0, axis=1); w = np.argmin(dd)
                    if dd[w] <= R: q = pts[w]
                out[e][R].append(np.linalg.norm(q - g))
for e in out:
    print(e, " ".join(f"R{R}: med {np.median(v):.2f} mean {np.mean(v):.2f} <4 {np.mean(np.array(v)<4):.3f}" for R, v in out[e].items()))
