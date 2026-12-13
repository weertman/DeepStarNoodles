"""Fast exact re-implementation of hc.score (paper matcher) with cached per-crop cost matrices."""
import sys, json, pickle
import numpy as np
from scipy.spatial.distance import cdist
sys.path.insert(0, "$CAMPAIGN/ours_hc")
import hc
from hc import _resample_polyline
ST = "$CAMPAIGN/ours_hc/stage1"
TOLS = (2, 3, 4, 5, 6, 8)
_GT = {}
def gt(split):
    if split not in _GT:
        _GT[split] = {r["uid"]: [np.asarray(g, float) for g in r["arms_gt"]] for r in hc.rows(split)}
    return _GT[split]

def cost(polys, G):
    """(n_pred, n_gt) chamfer cost of the scorer. polys: list of (k,2)."""
    polys = [np.asarray(p, float).reshape(-1, 2) for p in polys]
    if not polys or not G: return np.zeros((len(polys), len(G)))
    R = [_resample_polyline(p, spacing=2.0) if len(p) >= 2 else p for p in polys]
    cp = np.array([len(r) for r in R]); sp = np.r_[0, np.cumsum(cp)[:-1]]
    cg = np.array([len(g) for g in G]); sg = np.r_[0, np.cumsum(cg)[:-1]]
    D = cdist(np.concatenate(R), np.concatenate(G))
    a = np.minimum.reduceat(D, sg, axis=1)              # pred pt -> nearest in each GT
    a = np.add.reduceat(a, sp, axis=0) / cp[:, None]
    b = np.minimum.reduceat(D, sp, axis=0)              # GT pt -> nearest in each pred
    b = (np.add.reduceat(b, sg, axis=1) / cg[None, :])
    return 0.5 * (a + b)

def match_counts(C, tols=TOLS, valid=None):
    n, m = C.shape
    if n == 0 or m == 0: return np.array([(0, n, m)] * len(tols))
    order = np.argsort(C, axis=None, kind="stable"); cs = C.ravel()[order]
    out = []
    for tol in tols:
        k = np.searchsorted(cs, tol, side="right")
        ud = np.zeros(n, bool); ug = np.zeros(m, bool); tp = 0
        for f in order[:k]:
            i, j = divmod(int(f), m)
            if ud[i] or ug[j]: continue
            ud[i] = ug[j] = True; tp += 1
        out.append((tp, n - tp, m - tp))
    return np.array(out)

def score_polys(preds, split="val", tols=TOLS):
    G = gt(split); tot = np.zeros((len(tols), 3))
    for u, g in G.items():
        ps = [np.asarray(p, float).reshape(-1, 2) for p in preds.get(u, [])]
        ps = [p for p in ps if len(p) >= 2]
        tot += match_counts(cost(ps, g), tols)
    return summarize(tot, tols)

def summarize(tot, tols=TOLS):
    out = {}
    for t, (tp, fp, fn) in zip(tols, tot):
        p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        out[f"p_{t}"], out[f"r_{t}"], out[f"f1_{t}"] = round(p, 4), round(r, 4), round(2 * p * r / max(p + r, 1e-9), 4)
    return out

def score_sel(Cs, sel, split="val", tols=TOLS):
    """Cs: {uid: C for all candidates}; sel: {uid: bool mask or index array}."""
    tot = np.zeros((len(tols), 3))
    for u, C in Cs.items():
        tot += match_counts(C[sel[u]], tols)
    return summarize(tot, tols)

def short(s):
    return {k: s[k] for k in ("p_8", "r_8", "f1_8", "p_4", "r_4", "f1_4") if k in s}

def log(row, path=ST + "/results.jsonl"):
    open(path, "a").write(json.dumps(row) + "\n")
