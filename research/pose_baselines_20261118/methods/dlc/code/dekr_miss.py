"""For every GT arm: best symmetric Chamfer over ALL raw DEKR individuals (no thresholds) and that individual's
mean score; splits misses into 'no candidate within 8 px' vs 'candidate exists but scored low'."""
import json, os, pickle, sys, numpy as np
PB = os.environ.get("PB_ROOT", "/workspace/pb")
rows = [json.loads(l) for l in open(f"{PB}/data/val.jsonl")]
raw = pickle.load(open(sys.argv[1], "rb"))
def rs(p, step=2.0):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    if d[-1] <= 0: return p[:1]
    t = np.arange(0, d[-1] + 1e-6, step); return np.c_[np.interp(t, d, p[:, 0]), np.interp(t, d, p[:, 1])]
def ch(a, b):
    d = np.linalg.norm(a[:, None] - b[None], axis=2); return .5 * (d.min(1).mean() + d.min(0).mean())
best, sc, L = [], [], []
for r, q in zip(rows, raw):
    inds = [(rs(i[:, :2]), i[:, 2].mean()) for i in q if (i[:, 0] >= 0).all()]
    for g in r["arms_gt"]:
        g = np.asarray(g); L.append(np.linalg.norm(np.diff(g, axis=0), axis=1).sum())
        if not inds: best.append(99); sc.append(0); continue
        c = [ch(p, g) for p, _ in inds]; j = int(np.argmin(c)); best.append(c[j]); sc.append(inds[j][1])
best, sc, L = map(np.array, (best, sc, L))
print("GT arms", len(best), "| best cand <=8px:", np.mean(best <= 8).round(3), "of which score>=0.2:", np.mean((best <= 8) & (sc >= 0.2)).round(3), "| 8-16px:", np.mean((best > 8) & (best <= 16)).round(3), "| >16:", np.mean(best > 16).round(3))
for lo, hi in ((0, 40), (40, 80), (80, 150), (150, 999)):
    m = (L >= lo) & (L < hi)
    print(f"len {lo}-{hi}: n {m.sum()} cand<=8 {np.mean(best[m] <= 8):.3f} and score>=0.2 {np.mean((best[m] <= 8) & (sc[m] >= 0.2)):.3f}")
