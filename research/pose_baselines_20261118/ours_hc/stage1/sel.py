"""Selection-only experiments on precomputed candidate scores (CPU, no geometry changes)."""
import numpy as np, pickle
import lib, ev

def greedy(s, D, thr, dup):
    keep = np.zeros(len(s), bool)
    for i in np.argsort(-s, kind="stable"):
        if s[i] < thr: break
        k = np.nonzero(keep)[0]
        if len(k) and D[i, k].max() > dup: continue
        keep[i] = True
    return keep

def run(pre, score_fn, D_fn, thr, dup):
    sel = {}
    for u, r in pre.items():
        if r["n"] == 0: sel[u] = np.zeros(0, bool); continue
        sel[u] = greedy(score_fn(r), D_fn(r), thr, dup)
    return sel

def score(pre, sel, split="val"):
    return ev.score_sel({u: r["C"] for u, r in pre.items()}, sel, split)
