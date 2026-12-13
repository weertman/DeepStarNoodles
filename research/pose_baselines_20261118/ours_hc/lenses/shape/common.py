"""Shared helpers for the shape lens: load captured arms, score, per-pair diagnostics."""
import sys, json, pickle
from pathlib import Path
import numpy as np
sys.path.insert(0, "$CAMPAIGN/ours_hc")
import hc
from scipy.spatial.distance import cdist
from deepstarnoodles.dataset import _resample_polyline
from deepstarnoodles.decode import _smooth_resample

HERE = Path(__file__).parent
TOLS = (2, 3, 4, 5, 6, 8)


def load_arms(split="val"):
    return pickle.load(open(HERE / f"arms_{split}.pkl", "rb"))


def score_all(preds, split="val"):
    return hc.score(preds, tols=TOLS, split=split)


def gt_rows(split="val"):
    return {r["uid"]: r for r in hc.rows(split)}


def chamfer_parts(d, g):
    dd = _resample_polyline(np.asarray(d, float), spacing=2.0)
    D = cdist(dd, g)
    return D.min(1).mean(), D.min(0).mean()


def matched_pairs(preds, split="val", tol=8):
    """Greedy match exactly like hc._match at one tolerance; returns [(uid, i, j, cost)]."""
    out = []
    for r in hc.rows(split):
        gt = [np.asarray(g, float) for g in r["arms_gt"]]
        dec = [np.asarray(d, float).reshape(-1, 2) for d in preds[r["uid"]]]
        idx = [k for k, d in enumerate(dec) if len(d) >= 2]
        pairs = []
        for i in idx:
            dd = _resample_polyline(dec[i], spacing=2.0)
            for j, g in enumerate(gt):
                D = cdist(dd, g)
                pairs.append((0.5 * (D.min(1).mean() + D.min(0).mean()), i, j))
        pairs.sort()
        ud, ug = set(), set()
        for c, i, j in pairs:
            if c > tol:
                break
            if i in ud or j in ug:
                continue
            ud.add(i); ug.add(j); out.append((r["uid"], i, j, c))
    return out
