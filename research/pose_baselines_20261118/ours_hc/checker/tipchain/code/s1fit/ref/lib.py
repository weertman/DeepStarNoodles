"""Shared helpers for the bases lens: matching pairs, base/length geometry, scoring."""
import sys, json, pickle
from pathlib import Path
import numpy as np
sys.path.insert(0, "$CAMPAIGN/ours_hc")
import hc
from hc import _resample_polyline
from scipy.spatial.distance import cdist
L = Path(__file__).parent

def load_trace(split, name):
    return pickle.load(open(L / "traces" / f"{split}_{name}.pkl", "rb"))["arms"]

def rows_by_uid(split):
    return {r["uid"]: r for r in hc.rows(split)}

def match_pairs(dec, gt, tol=8.0):
    """Same greedy matcher as hc._match; returns list of (i_dec, j_gt, cost)."""
    if not dec or not gt: return []
    pairs = []
    for i, d in enumerate(dec):
        dd = _resample_polyline(np.asarray(d, float), spacing=2.0)
        for j, g in enumerate(gt):
            D = cdist(dd, g); pairs.append((0.5 * (D.min(1).mean() + D.min(0).mean()), i, j))
    pairs.sort(); ud, ug, out = set(), set(), []
    for c, i, j in pairs:
        if c > tol: break
        if i in ud or j in ug: continue
        ud.add(i); ug.add(j); out.append((i, j, c))
    return out

def arclen(p):
    p = np.asarray(p, float)
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) if len(p) > 1 else 0.0

def project_s(pt, poly):
    """Arc-length position of the projection of pt onto poly, and the lateral distance."""
    poly = np.asarray(poly, float); a, b = poly[:-1], poly[1:]
    ab = b - a; l2 = (ab ** 2).sum(1) + 1e-12
    t = np.clip(((pt - a) * ab).sum(1) / l2, 0, 1)
    q = a + t[:, None] * ab; d = np.linalg.norm(q - pt, axis=1); k = int(np.argmin(d))
    cum = np.concatenate([[0], np.cumsum(np.sqrt(l2))])
    return float(cum[k] + t[k] * np.sqrt(l2[k])), float(d[k])

def geometry(preds, split="val", tol=8.0):
    """Per matched pair: base offset along GT (+ = distal of GT base), base dist, length ratio."""
    R = rows_by_uid(split); out = []
    for u, r in R.items():
        gt = [np.asarray(g, float) for g in r["arms_gt"]]
        dec = [np.asarray(d, float).reshape(-1, 2) for d in preds[u]]
        dec = [d for d in dec if len(d) >= 2]
        for i, j, c in match_pairs(dec, gt, tol):
            d, g = dec[i], gt[j]
            sb, lat = project_s(d[0], g)
            out.append(dict(uid=u, i=i, j=j, cost=c, base_off=sb if sb > 0 else -float(np.linalg.norm(d[0] - g[0])) if np.dot(d[0] - g[0], g[1] - g[0]) < 0 else sb,
                            base_dist=float(np.linalg.norm(d[0] - g[0])), tip_dist=float(np.linalg.norm(d[-1] - g[-1])),
                            len_ratio=arclen(d) / max(arclen(g), 1e-6), gt_len=arclen(g)))
    return out

def summarize(preds, split="val"):
    s = hc.score(preds, tols=(2, 4, 8), split=split)
    G = geometry(preds, split)
    bo = np.array([g["base_off"] for g in G]); bd = np.array([g["base_dist"] for g in G]); lr = np.array([g["len_ratio"] for g in G])
    s.update(n_match=len(G), base_off=round(float(bo.mean()), 3), base_off_med=round(float(np.median(bo)), 3),
             base_dist=round(float(bd.mean()), 3), base_reach5=round(float((bd <= 5).mean()), 4),
             len_ratio=round(float(lr.mean()), 4), n_pred=int(sum(len(v) for v in preds.values())))
    return s

def log_result(rec):
    with open(L / "results.jsonl", "a") as f: f.write(json.dumps(rec) + "\n")
