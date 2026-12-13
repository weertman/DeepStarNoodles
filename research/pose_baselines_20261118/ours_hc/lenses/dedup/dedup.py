"""Learned duplicate suppression for the noodle tracer (lens "dedup", 2026-11-20).

Replaces the tracer's built-in `_suppress_duplicates_and_fragments`.  Trace with
`suppress_duplicates=False`, then call

    arms = dedup_arms(arms, raw18)            # raw18: the (18,H,W) raw Hydra output of that crop (torch or numpy)

Steps (no GT; both logistic models fitted on train1000 only, coefficients in dedup_models.json):
  1. arm quality q = logistic(21 features: tracer scores + Hydra fields sampled along the polyline)
  2. drop arms with q < Q_MIN (0.2)
  3. greedy NMS in descending q: drop an arm if, for some kept arm within 15 px (min vertex separation), the pair
     model p_dup = logistic(20 symmetric pair features: Chamfer, overlap fractions, tip/base offsets,
     lengths, identity distance, tip scores ...) exceeds P_DUP (0.3).
"""
import json
from pathlib import Path
import numpy as np

_M = json.load(open(Path(__file__).resolve().parent / "dedup_models.json"))
Q_MIN, P_DUP, CAND_SEP = 0.2, 0.3, 15.0


def _logit(m, X):
    z = ((np.asarray(X, float) - m["mean"]) / m["scale"]) @ np.asarray(m["coef"]) + m["intercept"]
    return 1.0 / (1.0 + np.exp(-z))


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def _bilinear(raw, pts):
    """sample all channels of raw (C,H,W; torch or numpy) at pts (M,2 xy) -> (C,M); edge-clamped like mode='nearest'."""
    H, W = raw.shape[-2:]
    x = np.clip(pts[:, 0], 0, W - 1); y = np.clip(pts[:, 1], 0, H - 1)
    x0 = np.minimum(np.floor(x).astype(np.int64), W - 2); y0 = np.minimum(np.floor(y).astype(np.int64), H - 2)
    fx = (x - x0)[None]; fy = (y - y0)[None]
    if hasattr(raw, "detach"):
        import torch
        ix = torch.as_tensor(np.stack([x0, x0 + 1, x0, x0 + 1])); iy = torch.as_tensor(np.stack([y0, y0, y0 + 1, y0 + 1]))
        v = raw[:, iy, ix].float().cpu().numpy().astype(np.float64)
    else:
        v = np.asarray(raw)[:, np.stack([y0, y0, y0 + 1, y0 + 1]), np.stack([x0, x0 + 1, x0, x0 + 1])].astype(np.float64)
    return (v[:, 0] * (1 - fx) * (1 - fy) + v[:, 1] * fx * (1 - fy) + v[:, 2] * (1 - fx) * fy + v[:, 3] * fx * fy)


def _q10(x):
    s = np.sort(x); g = 0.1 * (len(s) - 1); lo = int(g)
    return s[lo] + (g - lo) * (s[min(lo + 1, len(s) - 1)] - s[lo])     # == np.quantile(x, 0.1)


def arm_features(arms, raw18, centre=(255.5, 255.5)):
    polys = [np.asarray(a["polyline"], np.float64) for a in arms]
    ends = np.cumsum([len(p) for p in polys])[:-1]
    V = _bilinear(raw18[:18], np.concatenate(polys))           # (18, M)
    rows = []
    for a, p, v in zip(arms, polys, np.split(V, ends, axis=1)):
        sup, cl = _sig(v[0]), _sig(v[1])
        if len(p) > 2:   # == np.gradient(p, axis=0)
            t = np.empty_like(p); t[1:-1] = 0.5 * (p[2:] - p[:-2]); t[0] = p[1] - p[0]; t[-1] = p[-1] - p[-2]
        else:
            t = np.gradient(p, axis=0) if len(p) > 1 else np.zeros_like(p)
        t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
        dx, dy = v[2], v[3]
        align = np.abs((t[:, 0] * dx + t[:, 1] * dy) / (np.sqrt(dx ** 2 + dy ** 2) + 1e-9)).mean()
        pr = _sig(v[4])
        E = v[10:18].T
        n = len(p); h = max(n // 3, 1)
        rows.append([a["tip_score"], a["base_score"], a["length_px"], a["state_confidence"], a["steps"],
                     cl.mean(), cl.min(), _q10(cl), sup.mean(), sup.min(), align, pr[0], pr[-1],
                     float((np.diff(pr) >= -0.02).mean()) if n > 1 else 1.0,
                     _sig(v[9, -1]), _sig(v[8, 0]),
                     float(E.std(0).mean()), float(np.linalg.norm(E.mean(0) - a["identity"])),
                     float(np.linalg.norm(E[:h].mean(0) - E[-h:].mean(0))),
                     float(np.linalg.norm(p[0] - centre)), float(np.linalg.norm(p[-1] - centre))])
    return np.asarray(rows, float)


def pair_features(a, b, d):
    """d: vertex distance matrix between a and b polylines."""
    pa, pb = np.asarray(a["polyline"], float), np.asarray(b["polyline"], float)
    if len(pa) > len(pb):
        a, b, pa, pb, d = b, a, pb, pa, d.T
    na, nb = d.min(1), d.min(0)
    def tan(p):
        k = min(3, len(p) - 1); v = p[-1] - p[-1 - k]; return v / (np.linalg.norm(v) + 1e-9)
    la, lb = a["length_px"], b["length_px"]
    return [0.5 * (na.mean() + nb.mean()), (na <= 4).mean(), (nb <= 4).mean(), float(np.linalg.norm(pa[-1] - pb[-1])),
            float(np.linalg.norm(pa[0] - pb[0])), float(np.linalg.norm(a["identity"] - b["identity"])), float(d.min()),
            na[-1], nb[-1], na[0], nb[0], la, lb, la / max(lb, 1e-6), (na > 4).mean() * la, (nb > 4).mean() * lb,
            a["tip_score"], b["tip_score"], float(na.max()), float(tan(pa) @ tan(pb))]


def dedup_arms(arms, raw18, q_min=Q_MIN, p_dup=P_DUP):
    if not arms:
        return arms
    q = _logit(_M["arm"], arm_features(arms, raw18))
    n = len(arms)
    polys = [np.asarray(a["polyline"], float) for a in arms]
    # candidate pairs: min vertex separation <= 15 px (bbox prefilter, then exact)
    lo = np.array([p.min(0) for p in polys]); hi = np.array([p.max(0) for p in polys])
    P = {}
    feats, keys = [], []
    for i in range(n):
        for k in range(i + 1, n):
            if np.any(lo[i] - hi[k] > CAND_SEP) or np.any(lo[k] - hi[i] > CAND_SEP):
                continue
            d = np.sqrt(((polys[i][:, None] - polys[k][None]) ** 2).sum(-1))
            if d.min() > CAND_SEP:
                continue
            f = pair_features(arms[i], arms[k], d)
            if not (f[0] < 12 or f[1] >= 0.25):   # same candidate gate as training (Chamfer<12 or short-arm overlap>=0.25)
                continue
            feats.append(f); keys.append((i, k))
    if feats:
        for key, v in zip(keys, _logit(_M["pair"], feats)):
            P[key] = v
    kept = []
    for i in np.argsort(-q, kind="stable"):
        if q[i] < q_min:
            continue
        if any(P.get((min(i, j), max(i, j)), 0.0) > p_dup for j in kept):
            continue
        kept.append(int(i))
    return [arms[i] for i in kept]


def dedup_simple(arms, chamfer_px=6.0, overlap=0.5):
    """GT-free, unfitted alternative: greedy by tip score; drop an arm whose symmetric Chamfer to a kept arm is
    < chamfer_px or whose vertices lie >= `overlap` within 4 px of it (fraction of the arm with fewer vertices)."""
    order = sorted(range(len(arms)), key=lambda i: arms[i]["tip_score"], reverse=True)
    polys = [np.asarray(a["polyline"], float) for a in arms]
    kept = []
    for i in order:
        drop = False
        for j in kept:
            d = np.sqrt(((polys[i][:, None] - polys[j][None]) ** 2).sum(-1))
            na, nb = d.min(1), d.min(0)
            ov = (na <= 4).mean() if len(polys[i]) <= len(polys[j]) else (nb <= 4).mean()
            if 0.5 * (na.mean() + nb.mean()) < chamfer_px or ov >= overlap:
                drop = True; break
        if not drop:
            kept.append(i)
    return [arms[i] for i in kept]
