"""GT arms matched (8 px) in run A but not in run B: seed-to-GT-tip distance of A's matched candidate, and B's best
candidate from the same seed (cost, stop reason). usage: lost.py RUN_A RUN_B"""
import sys, json, pickle
import numpy as np
from collections import Counter
S2 = "$CAMPAIGN/ours_hc/stage2"
sys.path.insert(0, S2)
from s1fit import ev
A, Bn = sys.argv[1], sys.argv[2]
G = ev.gt("val")
def matched(run):
    P = json.load(open(f"{run}/val_preds.json")); out = {}
    for u, g in G.items():
        preds = [np.asarray(p, float) for p in P.get(u, []) if len(p) >= 2]
        C = ev.cost(preds, g); m = {}; ud = set()
        for f in (np.argsort(C, axis=None, kind="stable") if C.size else []):
            i, j = divmod(int(f), C.shape[1])
            if C[i, j] > 8: break
            if i in ud or j in m: continue
            ud.add(i); m[j] = preds[i]
        out[u] = m
    return out
MA, MB = matched(A), matched(Bn)
CA = pickle.load(open(f"{A}/val_cands.pkl", "rb")); CB = pickle.load(open(f"{Bn}/val_cands.pkl", "rb"))
cnt = Counter(); dists = []; lostn = gain = 0
for u, g in G.items():
    for j in range(len(g)):
        a, b = j in MA[u], j in MB[u]
        if a and not b:
            lostn += 1
            # seeds of A candidates within 8 px of GT j
            ca = [x for x in CA[u]["arms"] if ev.cost([x["polyline"]], [g[j]])[0, 0] <= 8]
            if not ca: cnt["A_no_cand?"] += 1; continue
            s = min(ca, key=lambda x: ev.cost([x["polyline"]], [g[j]])[0, 0])["seed_xy"] if "seed_xy" in ca[0] else None
            if s is None: cnt["no_seed_info"] += 1; continue
            d = float(np.linalg.norm(s - g[j][-1])); dists.append(d)
            cb = [x for x in CB[u]["arms"] if np.linalg.norm(x["seed_xy"] - s) < 1e-3]
            if not cb: cnt["B_seed_gives_no_arm"] += 1; continue
            x = cb[0]; c = ev.cost([x["polyline"]], [g[j]])[0, 0]
            cnt[f"B_same_seed_cost{'<=8' if c <= 8 else ('8-16' if c <= 16 else '>16')}_{x['stop_reason']}"] += 1
        elif b and not a: gain += 1
print("lost", lostn, "gained", gain); print(dict(cnt))
if dists: print("seed->GT tip dist pct", np.percentile(dists, [10, 25, 50, 75, 90]).round(1))
