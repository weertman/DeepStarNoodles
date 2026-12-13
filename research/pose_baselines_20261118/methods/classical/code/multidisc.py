"""Round 3: two-pass decoding over several disc hypotheses.
Hypotheses: the default disc (largest centre-weighted component of p_disc > t), every other disc component, local
maxima of the smoothed disc map, and the crop centre. For each hypothesis the disc map is restricted to a
neighbourhood of that centre (plus a small disk), the union decoder runs, and the hypothesis whose selected arms
have the largest summed trace-classifier margin wins."""
import pickle
import numpy as np
import cv2
from scipy import ndimage as ndi
from trace_clf import candidates, trace_features, _CLF_CACHE
from track import _disc


def hypotheses(p_disc, t=0.5, max_h=4, min_sep=25.0):
    pd = cv2.GaussianBlur(p_disc.astype(np.float32), (0, 0), 1.0)
    disc, c0, rd0 = _disc(pd, t)
    H = [(c0, rd0, True)]
    m = pd > t
    lab, n = ndi.label(m)
    if n:
        idx = range(1, n + 1)
        sizes = np.asarray(ndi.sum(m, lab, idx)); com = np.array(ndi.center_of_mass(m, lab, idx)).reshape(-1, 2)
        for k in np.argsort(-sizes):
            if sizes[k] < 40:
                break
            H.append((com[k][::-1].copy(), float(np.sqrt(sizes[k] / np.pi)), False))
    ps = cv2.GaussianBlur(p_disc.astype(np.float32), (0, 0), 6.0)
    mx = (ps == ndi.maximum_filter(ps, 31)) & (ps > 0.15)
    ys, xs = np.nonzero(mx)
    for k in np.argsort(-ps[ys, xs])[:4]:
        H.append((np.array([xs[k], ys[k]], np.float64), 15.0, False))
    H.append((np.array([255.5, 255.5]), 15.0, False))
    out = []
    for c, r, d in H:
        if all(np.linalg.norm(c - o[0]) >= min_sep for o in out):
            out.append((c, r, d))
        if len(out) >= max_h:
            break
    return out


def restrict(p_disc, c, r):
    H, W = p_disc.shape
    yy, xx = np.mgrid[0:H, 0:W]
    d2 = (xx - c[0]) ** 2 + (yy - c[1]) ** 2
    disk = (d2 <= max(r, 8.0) ** 2 * 0.5).astype(np.float32)
    near = d2 <= (2.5 * max(r, 8.0)) ** 2
    return np.where(near, np.maximum(p_disc, 0.6 * disk), 0).astype(np.float32)


def select(polys, pr, thr, nms_frac, nms_r):
    m = np.zeros((512, 512), np.uint8); out = []
    for k in np.argsort(-pr):
        if pr[k] < thr:
            break
        q = polys[k]; qi = np.clip(np.round(q).astype(int), 0, 511)
        if m[qi[:, 1], qi[:, 0]].mean() > nms_frac:
            continue
        out.append(k)
        cv2.polylines(m, [np.round(q).astype(np.int32)], False, 1, thickness=2 * nms_r + 1)
    return out


def union_multi(p_tube, p_disc, trace_clf=None, clf_thr=0.3, nms_frac=0.3, nms_r=3, max_h=4, crit="margin",
                bonus=0.0, return_all=False, **cfg):
    if trace_clf not in _CLF_CACHE:
        _CLF_CACHE[trace_clf] = pickle.load(open(trace_clf, "rb"))
    d = _CLF_CACHE[trace_clf]
    ccfg = {**d["cfg"], **{k: v for k, v in cfg.items() if k != "method"}}
    res = []
    for hi, (c, r, is_def) in enumerate(hypotheses(p_disc, max_h=max_h)):
        pdh = p_disc if is_def else restrict(p_disc, c, r)
        polys, meta = candidates(p_tube, pdh, ccfg)
        if not polys:
            res.append(([], -1e9 if not is_def else 0.0)); continue
        pr = d["clf"].predict_proba(trace_features(polys, meta))[:, 1]
        sel = select(polys, pr, clf_thr, nms_frac, nms_r)
        if crit == "margin":
            sc = float(np.sum(pr[sel] - clf_thr))
        elif crit == "sum":
            sc = float(np.sum(pr[sel]))
        else:
            sc = float(np.sum(np.maximum(pr[sel] - 0.5, 0)))
        if is_def:
            sc += bonus
        res.append(([polys[k] for k in sel], sc))
    if return_all:
        return res
    return max(res, key=lambda x: x[1])[0]
