import json, sys, itertools
import numpy as np
sys.path.insert(0, "harness"); sys.path.insert(0, "$DSN_REPO/CORE")
from ours_tta import resample, chamfer
from scipy.spatial.distance import cdist
from deepstarnoodles.dataset import _resample_polyline
rows = [json.loads(l) for l in open("data/val.jsonl")]
V = json.load(open("ours_tta/val_views.json"))
def score(pred):
    tp = fp = fn = 0
    for r in rows:
        gt = [np.asarray(g, float) for g in r["arms_gt"]]; dec = [np.asarray(d, float) for d in pred[r["uid"]] if len(d) >= 2]
        pairs = []
        for i, d in enumerate(dec):
            dd = _resample_polyline(d, spacing=2.0)
            for j, g in enumerate(gt):
                D = cdist(dd, g); pairs.append((0.5 * (D.min(1).mean() + D.min(0).mean()), i, j))
        pairs.sort(); ud, ug, t = set(), set(), 0
        for c, i, j in pairs:
            if c > 8: break
            if i in ud or j in ug: continue
            ud.add(i); ug.add(j); t += 1
        tp += t; fp += len(dec) - t; fn += len(gt) - t
    p, rc = tp / (tp + fp), tp / (tp + fn); return round(p, 4), round(rc, 4), round(2 * p * rc / (p + rc), 4)
for v in range(8):
    print("view", v, "alone", score({u: V[u][v] for u in V}), flush=True)
# precompute pairwise Chamfer among all arms of all 8 views per crop
cache = {}
for u, views in V.items():
    arms = [(vi, np.asarray(a, float)) for vi in range(8) for a in views[vi] if len(a) >= 2]
    rs = [resample(a) for _, a in arms]; n = len(arms); D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = chamfer(rs[i], rs[j])
    cache[u] = (arms, D)
def fuse(u, views, merge, vote):
    arms, D = cache[u]; idx = [i for i, (vi, _) in enumerate(arms) if vi in views]
    parent = {i: i for i in idx}
    def find(i):
        while parent[i] != i: parent[i] = parent[parent[i]]; i = parent[i]
        return i
    for a, b in itertools.combinations(idx, 2):
        if D[a, b] < merge: parent[find(a)] = find(b)
    cl = {}
    for i in idx: cl.setdefault(find(i), []).append(i)
    out = []
    for m in cl.values():
        if len({arms[i][0] for i in m}) >= vote:
            out.append(arms[min(m, key=lambda i: D[i, m].sum())][1].tolist())
    return out
res = []
for name, views in [("x4", {0, 1, 2, 3}), ("x8", set(range(8)))]:
    for merge in (3, 4, 5, 6, 8):
        for vote in range(1, len(views) + 1):
            s = score({u: fuse(u, views, merge, vote) for u in V}); res.append((s[2], name, merge, vote, s)); print(name, merge, vote, s, flush=True)
best = max(res); print("BEST", best)
json.dump([list(r) for r in res], open("ours_tta/sweep_val.json", "w"))
