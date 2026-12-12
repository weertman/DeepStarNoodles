# offline sweep of the single-pass n4 post-processing on val (frozen rule: node peak thr, min_nodes, min_score, dedup)
import json, sys, itertools
from collections import defaultdict
import numpy as np
B = "/workspace/pb"
sys.path.insert(0, "/workspace/pb/core_snapshot")
from deepstarnoodles.evaluate_decode import match_arms
raw = json.load(open(sys.argv[1]))
rows = [json.loads(l) for l in open(B + "/data/val.jsonl")]
def res(p, step=2.0):
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1); s = np.r_[0, np.cumsum(seg)]
    if s[-1] < 1e-6: return p[:1]
    t = np.linspace(0, s[-1], max(2, int(np.ceil(s[-1] / step)) + 1))
    return np.stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])], 1)
def ch(a, b):
    d = np.linalg.norm(a[:, None] - b[None], axis=-1); return 0.5 * (d.min(1).mean() + d.min(0).mean())
pre = {}
for u, arms in raw.items():
    L = []
    for a in arms:
        k = np.asarray(a["k"], float); p = np.asarray(a["p"], float); ok = (k >= 0).all(1) & (p >= 0.05)
        L.append((a["s"], k, p, ok))
    pre[u] = sorted(L, key=lambda a: -a[0])
def run(thr, mn, ms, dd):
    out = {}
    for u, L in pre.items():
        keep, dense = [], []
        for s, k, p, ok in L:
            ok2 = ok & (p >= thr)
            if ok2.sum() < mn or s < ms: continue
            pl = k[ok2]; r = res(pl)
            if dd > 0 and any(ch(r, q) <= dd for q in dense): continue
            keep.append(pl); dense.append(r)
        out[u] = keep
    return out
def score(pred):
    tot = np.zeros(3); g = defaultdict(lambda: np.zeros(3))
    for r in rows:
        gt = [np.asarray(x, np.float32) for x in r["arms_gt"]]
        dec = [np.asarray(d, np.float32) for d in pred[r["uid"]] if len(d) >= 2]
        m = match_arms(dec, gt, 8.0); v = np.array([m["tp"], m["fp"], m["fn"]], float); tot += v; g[r["split_group_id"]] += v
    f = lambda t: 2 * t[0] / (2 * t[0] + t[1] + t[2]) if t[0] else 0.0
    return dict(P=round(tot[0] / (tot[0] + tot[1]), 4), R=round(tot[0] / (tot[0] + tot[2]), 4), F1=round(f(tot), 4), gF1=round(float(np.mean([f(x) for x in g.values()])), 4))
grid = json.loads(sys.argv[2]); best = None
for thr, mn, ms, dd in itertools.product(grid["thr"], grid["mn"], grid["ms"], grid["dd"]):
    s = score(run(thr, mn, ms, dd)); line = dict(thr=thr, min_nodes=mn, min_score=ms, dedup=dd, **s); print(json.dumps(line), flush=True)
    if best is None or s["F1"] > best["F1"]: best = line
print("BEST", json.dumps(best))
