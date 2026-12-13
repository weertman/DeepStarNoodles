"""For FN GT arms with a WIDE candidate <= 8 px: why was it dropped (score < thr, or suppressed by a kept arm that
matches another GT / the same GT / nothing)? Also per touching category. usage: fail2.py RUN_DIR"""
import sys, json, pickle
import numpy as np
from scipy.spatial.distance import cdist
S2 = "$CAMPAIGN/ours_hc/stage2"
sys.path.insert(0, S2)
from s1fit import ev
run = sys.argv[1]; thr, dup = 0.65, 0.4
Cd = pickle.load(open(f"{run}/val_cands.pkl", "rb")); G = ev.gt("val")
from collections import Counter
cnt = Counter(); scores = []
for u, g in G.items():
    d = Cd[u]; cand = [np.asarray(a["polyline"], float) for a in d["arms"]]
    if not cand: continue
    keep = d["keep"]; s = d["score"]; Dm = d["dup"]
    Cc = ev.cost(cand, g)
    sel = np.nonzero(keep)[0]
    Cs = Cc[sel]
    # greedy match of selected (pre-EndFix) to GT
    order = np.argsort(Cs, axis=None, kind="stable"); m = {}; ug = set()
    for f in order:
        i, j = divmod(int(f), Cs.shape[1])
        if Cs[i, j] > 8: break
        if i in m or j in ug: continue
        m[i] = j; ug.add(j)
    matched_gt = set(m.values()); sel_gt = {sel[i]: j for i, j in m.items()}
    touch = []
    for j, gj in enumerate(g):
        dist = gj[int(0.3 * len(gj)):]; others = [gk for k, gk in enumerate(g) if k != j]
        touch.append(bool(others) and min(cdist(dist, o).min() for o in others) < 6.0)
    for j in range(len(g)):
        if j in matched_gt: continue
        good = np.nonzero(Cc[:, j] <= 8)[0]
        if not len(good): continue
        i = good[np.argmax(s[good])]
        t = "touch" if touch[j] else "free"
        if s[i] < thr: cnt[(t, "low_score")] += 1; scores.append(s[i]); continue
        if keep[i]: cnt[(t, "kept_but_lost_matching")] += 1; continue
        k = sel[np.argmax(Dm[i, sel])] if len(sel) else None
        if k is None or Dm[i, k] <= dup: cnt[(t, "other")] += 1; continue
        if k in sel_gt: cnt[(t, "suppressed_by_arm_matching_other_gt")] += 1
        else:
            cg = Cc[k].min(); jj = int(Cc[k].argmin())
            cnt[(t, "suppressed_by_unmatched_arm" + ("_near_this_gt" if jj == j and cg < 16 else ""))] += 1
for k, v in sorted(cnt.items()): print(k, v)
print("low-score quantiles", np.percentile(scores, [10, 25, 50, 75, 90]).round(3) if scores else None)
