"""FN GT arms (final chain @8): does a WIDE walker start at its tip (<=10 px) and where does it go?
hop = walker's cost to some OTHER GT arm < its cost to this one (it crossed onto a neighbour)."""
import sys, json, pickle
import numpy as np
from scipy.spatial.distance import cdist
from collections import Counter
S2 = "$CAMPAIGN/ours_hc/stage2"
sys.path.insert(0, S2)
from s1fit import ev
run = sys.argv[1]
P = json.load(open(f"{run}/val_preds.json")); Cd = pickle.load(open(f"{run}/val_cands.pkl", "rb")); G = ev.gt("val")
cnt = Counter(); hop_dev = []
for u, g in G.items():
    preds = [np.asarray(p, float) for p in P.get(u, []) if len(p) >= 2]
    C = ev.cost(preds, g)
    order = np.argsort(C, axis=None, kind="stable") if C.size else []; mg = set(); ud = set()
    for f in order:
        i, j = divmod(int(f), C.shape[1])
        if C[i, j] > 8: break
        if i in ud or j in mg: continue
        ud.add(i); mg.add(j)
    cand = [np.asarray(a["polyline"], float) for a in Cd[u]["arms"]]
    Cc = ev.cost(cand, g) if cand else np.zeros((0, len(g)))
    for j, gj in enumerate(g):
        dist = gj[int(0.3 * len(gj)):]; others = [gk for k, gk in enumerate(g) if k != j]
        t = "touch" if (others and min(cdist(dist, o).min() for o in others) < 6.0) else "free"
        if j in mg: continue
        starts = [i for i, c in enumerate(cand) if np.linalg.norm(c[-1] - gj[-1]) <= 10]
        if not starts: cnt[(t, "no_walker_at_tip")] += 1; continue
        best = min(starts, key=lambda i: Cc[i, j])
        if Cc[best, j] <= 8: cnt[(t, "walker_ok_<=8(selection)")] += 1; continue
        hop = [i for i in starts if len(g) > 1 and Cc[i].argmin() != j]
        if len(hop) == len(starts): cnt[(t, "all_tip_walkers_hop_to_other_arm")] += 1
        elif Cc[best, j] <= 16: cnt[(t, "walker_near_miss_8-16")] += 1
        else: cnt[(t, "walker_bad_>16")] += 1
for k, v in sorted(cnt.items()): print(k, v)
