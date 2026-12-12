"""Hop FNs: is the arm the walker crossed onto present in the pass-1 selection (seed > 8 px away)? i.e. would the
pass-2 mask carry the information."""
import sys, json, pickle
import numpy as np
from collections import Counter
S2 = "$CAMPAIGN/ours_hc/stage2"
sys.path.insert(0, S2)
from s1fit import ev
run = sys.argv[1]
P = json.load(open(f"{run}/val_preds.json")); Cd = pickle.load(open(f"{run}/val_cands.pkl", "rb")); G = ev.gt("val")
cnt = Counter()
for u, g in G.items():
    preds = [np.asarray(p, float) for p in P.get(u, []) if len(p) >= 2]
    C = ev.cost(preds, g); mg = set(); ud = set()
    for f in (np.argsort(C, axis=None, kind="stable") if C.size else []):
        i, j = divmod(int(f), C.shape[1])
        if C[i, j] > 8: break
        if i in ud or j in mg: continue
        ud.add(i); mg.add(j)
    arms = Cd[u]["arms"]; keep = Cd[u]["keep"]
    cand = [np.asarray(a["polyline"], float) for a in arms]
    if not cand: continue
    Cc = ev.cost(cand, g); sel = np.nonzero(keep)[0]
    for j, gj in enumerate(g):
        if j in mg: continue
        starts = [i for i, c in enumerate(cand) if np.linalg.norm(c[-1] - gj[-1]) <= 10]
        if not starts or min(Cc[i, j] for i in starts) <= 8: continue
        if not all(len(g) > 1 and Cc[i].argmin() != j for i in starts): continue
        i = min(starts, key=lambda i: Cc[i].min()); k = int(Cc[i].argmin())
        # selected arms near arm k (cost <= 8) whose tip end is > 8 px from walker i's tip end
        cov = [s for s in sel if Cc[s, k] <= 8 and np.linalg.norm(cand[s][-1] - cand[i][-1]) > 8]
        cnt["hop_total"] += 1
        cnt["other_arm_selected_and_masked" if cov else ("other_arm_selected_but_excluded" if any(Cc[s, k] <= 8 for s in sel) else "other_arm_not_selected")] += 1
print(dict(cnt))
