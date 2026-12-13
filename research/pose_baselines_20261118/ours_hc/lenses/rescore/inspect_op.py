"""Categorise val FPs kept / TPs dropped at a model's operating point."""
import sys, pickle, numpy as np, collections
from common import *
tag, thr = sys.argv[1], float(sys.argv[2])
M = pickle.load(open(f"{L}/models/{tag}.pkl", "rb")); clf, cols = M["clf"], M["cols"]
T = load("val", "nodup"); names = T["names"]; ci = [names.index(c) for c in cols]
cat = collections.Counter(); ex = collections.defaultdict(list)
for c in T["crops"]:
    pre = builtin_keep(c["arms"])
    if not len(pre): continue
    p = clf.predict_proba(np.nan_to_num(c["X"][:, ci], nan=0, posinf=99, neginf=-99))[:, 1]
    keep = pre & (p >= thr)
    for nm, m in (("before", pre), ("after", keep)):
        idx = np.nonzero(m)[0]
        mm = feats.greedy_match(c["C"][idx], 8) if c["ngt"] else -np.ones(len(idx), int)
        matched_gt = set(mm[mm >= 0])
        for k, i in enumerate(idx):
            if mm[k] >= 0: cat[nm, "TP"] += 1; continue
            mc = c["C"][i].min() if c["ngt"] else 99; j = int(np.argmin(c["C"][i])) if c["ngt"] else -1
            dup = j in matched_gt
            key = (nm, "FP", "nearGT<=12" if mc <= 12 else ("12-20" if mc <= 20 else ">20"), "gt_taken" if dup else "gt_free")
            cat[key] += 1
            if nm == "after": ex[key].append((c["uid"], int(i), round(float(mc), 1), round(float(p[i]), 2)))
for k in sorted(cat): print(k, cat[k])
for k, v in ex.items(): print(k, v[:6])
