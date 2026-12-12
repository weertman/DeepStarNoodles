"""For the hop cases of run A (published): cost to own arm j of the same-seed walker in run B. usage: hopfix.py A B"""
import sys, json, pickle
import numpy as np
from collections import Counter
S2 = "$CAMPAIGN/ours_hc/stage2"
sys.path.insert(0, S2)
from s1fit import ev
A, Bn = sys.argv[1:3]
P = json.load(open(f"{A}/val_preds.json")); CA = pickle.load(open(f"{A}/val_cands.pkl", "rb")); CB = pickle.load(open(f"{Bn}/val_cands.pkl", "rb")); G = ev.gt("val")
cnt = Counter(); dj = []
for u, g in G.items():
    preds = [np.asarray(p, float) for p in P.get(u, []) if len(p) >= 2]
    C = ev.cost(preds, g); mg = set(); ud = set()
    for f in (np.argsort(C, axis=None, kind="stable") if C.size else []):
        i, j = divmod(int(f), C.shape[1])
        if C[i, j] > 8: break
        if i in ud or j in mg: continue
        ud.add(i); mg.add(j)
    cand = [np.asarray(a["polyline"], float) for a in CA[u]["arms"]]
    if not cand: continue
    Cc = ev.cost(cand, g)
    candB = CB[u]["arms"]; polB = [np.asarray(a["polyline"], float) for a in candB]
    CcB = ev.cost(polB, g) if polB else np.zeros((0, len(g)))
    for j, gj in enumerate(g):
        if j in mg: continue
        starts = [i for i, c in enumerate(cand) if np.linalg.norm(c[-1] - gj[-1]) <= 10]
        if not starts or min(Cc[i, j] for i in starts) <= 8: continue
        if not all(len(g) > 1 and Cc[i].argmin() != j for i in starts): continue
        startsB = [i for i, c in enumerate(polB) if np.linalg.norm(c[-1] - gj[-1]) <= 10]
        a0 = min(Cc[i, j] for i in starts)
        if not startsB: cnt["B_no_walker"] += 1; continue
        b0 = min(CcB[i, j] for i in startsB); dj.append(b0 - a0)
        cnt["B_fixed<=8" if b0 <= 8 else ("B_closer" if b0 < a0 - 1 else ("B_worse" if b0 > a0 + 1 else "B_same"))] += 1
print(dict(cnt), "median change of cost to own arm", np.median(dj).round(2) if dj else None)
