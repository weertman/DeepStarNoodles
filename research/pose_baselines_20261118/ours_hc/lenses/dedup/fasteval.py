"""Fast scoring of arm subsets: reuse the per-arm x GT Chamfer matrix of the raw (unsuppressed) trace.

score_subset(keep) with keep = {uid: [arm indices]} gives exactly hc.score on those arms (same greedy match).
Only valid for subsets of the raw arms (no modified polylines); modified polylines go through hc.score.
"""
import sys, pickle
import numpy as np
sys.path.insert(0, "$CAMPAIGN/ours_hc")
import hc
from pathlib import Path
D = Path(__file__).resolve().parent


class Split:
    def __init__(self, split="val", name="nosup"):
        self.split = split
        self.raw = pickle.load(open(D / f"raw/{split}_{name}.pkl", "rb"))
        self.L = pickle.load(open(D / f"raw/{split}_{name}_labels.pkl", "rb"))
        self.ngt = {r["uid"]: len(r["arms_gt"]) for r in hc.rows(split)}

    def score_subset(self, keep, tols=(4, 8)):
        out = {}
        for tol in tols:
            tp = fp = fn = 0
            for u, idx in keep.items():
                C = self.L[u]["C"]
                idx = list(idx)
                n = self.ngt[u]
                if not idx or n == 0:
                    fp += len(idx); fn += n; continue
                sub = C[idx]
                pairs = sorted((sub[a, j], a, j) for a in range(len(idx)) for j in range(n) if sub[a, j] <= tol)
                ud, ug, t = set(), set(), 0
                for c, a, j in pairs:
                    if a in ud or j in ug: continue
                    ud.add(a); ug.add(j); t += 1
                tp += t; fp += len(idx) - t; fn += n - t
            p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
            out[f"p_{tol}"], out[f"r_{tol}"], out[f"f1_{tol}"] = round(p, 4), round(r, 4), round(2 * p * r / max(p + r, 1e-9), 4)
        return out
