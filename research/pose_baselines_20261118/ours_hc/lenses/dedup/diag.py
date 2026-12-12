"""Diagnostics: label each raw (unsuppressed) arm against GT and characterise duplicate pairs.

Labels per arm, from the scorer's own 8 px greedy matching run on a given prediction set:
  TP    matched
  DUP   unmatched, but within tol Chamfer of some GT (that GT is taken by another arm or unmatched)
  FP    unmatched, no GT within tol
"""
import sys, json, pickle
import numpy as np
sys.path.insert(0, "$CAMPAIGN/ours_hc")
import hc
from scipy.spatial.distance import cdist
from deepstarnoodles.dataset import _resample_polyline


def costs(arms, gt):
    C = np.full((len(arms), len(gt)), np.inf)
    for i, a in enumerate(arms):
        dd = _resample_polyline(np.asarray(a["polyline"], float), spacing=2.0)
        for j, g in enumerate(gt):
            D = cdist(dd, g)
            C[i, j] = 0.5 * (D.min(1).mean() + D.min(0).mean())
    return C


def match(C, tol):
    pairs = sorted((C[i, j], i, j) for i in range(C.shape[0]) for j in range(C.shape[1]))
    ud, ug, m = set(), set(), {}
    for c, i, j in pairs:
        if c > tol: break
        if i in ud or j in ug: continue
        ud.add(i); ug.add(j); m[i] = j
    return m


def label(arms, gt, tol=8.0, C=None):
    C = costs(arms, gt) if C is None else C
    m = match(C, tol)
    lab = []
    for i in range(len(arms)):
        if i in m: lab.append("TP")
        elif C.shape[1] and C[i].min() <= tol: lab.append("DUP")
        else: lab.append("FP")
    return lab, m, C


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "val"
    name = sys.argv[2] if len(sys.argv) > 2 else "nosup"
    raw = pickle.load(open(f"raw/{split}_{name}.pkl", "rb"))
    out = {}
    for r in hc.rows(split):
        gt = [np.asarray(g, float) for g in r["arms_gt"]]
        arms = raw[r["uid"]]
        lab, m, C = label(arms, gt)
        out[r["uid"]] = dict(lab=lab, C=C, m=m)
    pickle.dump(out, open(f"raw/{split}_{name}_labels.pkl", "wb"))
