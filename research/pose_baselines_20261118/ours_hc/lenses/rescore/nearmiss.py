import numpy as np, collections
from common import *
from scipy.spatial.distance import cdist
T = load("val", "nodup"); R = {r["uid"]: r for r in hc.ROWS}
out = []
for c in T["crops"]:
    pre = builtin_keep(c["arms"]); idx = np.nonzero(pre)[0]
    if not c["ngt"] or not len(idx): continue
    mm = feats.greedy_match(c["C"][idx], 8); taken = set(mm[mm >= 0])
    gts = [np.asarray(g, float) for g in R[c["uid"]]["arms_gt"]]
    for k, i in enumerate(idx):
        if mm[k] >= 0: continue
        j = int(np.argmin(c["C"][i])); mc = c["C"][i, j]
        if mc > 12 or j in taken: continue
        d = hc._resample_polyline(np.asarray(c["arms"][i]["polyline"], float), spacing=2.0); g = gts[j]
        D = cdist(d, g); p2g, g2p = D.min(1).mean(), D.min(0).mean()
        lp = np.linalg.norm(np.diff(d, axis=0), axis=1).sum(); lg = np.linalg.norm(np.diff(g, axis=0), axis=1).sum()
        out.append((mc, p2g, g2p, lp / lg, lg, np.linalg.norm(d[0] - g[0]), np.linalg.norm(d[-1] - g[-1]), np.median(D.min(1))))
o = np.array(out)
print(len(o)); print("mean cost, p2g, g2p, lenratio, gtlen, base_d, tip_d, median p2g")
print(np.median(o, 0).round(2)); print(np.percentile(o, 25, 0).round(2)); print(np.percentile(o, 75, 0).round(2))
print("len ratio <0.8:", (o[:, 3] < 0.8).mean(), ">1.2:", (o[:, 3] > 1.2).mean(), "gt short (<60px):", (o[:, 4] < 60).mean())
# per-crop concentration
cnt = collections.Counter(); fpc = collections.Counter(); tot = collections.Counter()
for c in T["crops"]:
    pre = builtin_keep(c["arms"]); idx = np.nonzero(pre)[0]
    if not c["ngt"] or not len(idx): continue
    mm = feats.greedy_match(c["C"][idx], 8); taken = set(mm[mm >= 0])
    tot[c["uid"]] = c["ngt"]; fpc[c["uid"]] = int((mm < 0).sum())
    for k, i in enumerate(idx):
        j = int(np.argmin(c["C"][i]))
        if mm[k] < 0 and c["C"][i, j] <= 12 and j not in taken: cnt[c["uid"]] += 1
mc = cnt.most_common(15); print(mc)
print("crops with >=3 nearmiss:", sum(1 for v in cnt.values() if v >= 3), "holding", sum(v for v in cnt.values() if v >= 3), "of", sum(cnt.values()))
print("fp concentration top 20 crops:", sum(v for _, v in fpc.most_common(20)), "of", sum(fpc.values()))
fam = collections.Counter(); famfp = collections.Counter()
for r in hc.ROWS: fam[r["source_family"]] += len(r["arms_gt"]); famfp[r["source_family"]] += fpc.get(r["uid"], 0)
print(fam, famfp)
