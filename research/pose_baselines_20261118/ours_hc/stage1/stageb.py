"""Stage B: selected arm sets -> optional shape second-stage scores -> EndFix geometry -> score at 2-8 px."""
import sys, json, pickle, time, numpy as np
from threadpoolctl import threadpool_limits
import lib, ev, sel
import endfix, fastfilter

def selected(arms, pre, sf, df, thr, dup):
    S = sel.run(pre, sf, df, thr, dup)
    return {u: [a for a, k in zip(arms[u], S[u]) if k] for u in arms}

def apply_chain(split, sets, fix=None, shape=True):
    """sets: {uid: arms}. Returns (fixed sets, shape second-stage scores per uid)."""
    SF = fastfilter.ArmFilter.load(); out, ps = {}, {}
    with threadpool_limits(1):
        for u, raw in lib.iter_raw(split, list(sets)):
            A = sets[u]
            if shape:
                ps[u] = SF.clf.predict_proba(fastfilter.crop_features(A, raw.numpy()[fastfilter.CH]))[:, 1] if A else np.zeros(0)
            out[u] = fix(raw[:10], A) if (fix is not None and A) else A
    return out, ps

def polys(sets, mask=None):
    return {u: [a["polyline"] for i, a in enumerate(A) if mask is None or mask[u][i]] for u, A in sets.items()}
