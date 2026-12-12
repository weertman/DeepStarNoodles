"""Keypoint (arm base, arm tip, landmark) evaluation helpers on VALIDATION (track 3).

GT: data/val.jsonl, arms_raw first point = base, last point = tip; landmarks mouth / madreporite / butthole
(at most one each per crop). Predicted points that fall inside an `ignore` polygon (unannotated neighbouring stars)
are dropped before matching (the arm scorer does not do this; `use_ignore=False` reproduces that convention).
Matching: one-to-one per crop, maximum cardinality within radius r, ties broken by minimum total distance
(linear_sum_assignment with a large cost outside r).
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.ndimage import maximum_filter
from matplotlib.path import Path as MPath

B = Path("$CAMPAIGN")
KP = B / "ours_hc/keypoints"
ROWS = [json.loads(l) for l in open(B / "data/val.jsonl")]
UIDS = [r["uid"] for r in ROWS]
LM = ("mouth", "madreporite", "butthole")
HYDRA_CH = {"mouth": 5, "madreporite": 6, "butthole": 7, "base": 8, "tip": 9}

def arclen(p):
    p = np.asarray(p, float); return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) if len(p) > 1 else 0.0

def gt():
    """{uid: dict(base (n,2), tip (n,2), len (n,), nn_base (n,), nn_tip (n,), n_arms, fam, lm {name: (k,2)}, ign [MPath])}"""
    out = {}
    for r in ROWS:
        arms = [np.asarray(a, float) for a in r["arms_raw"]]
        b = np.array([a[0] for a in arms]).reshape(-1, 2); t = np.array([a[-1] for a in arms]).reshape(-1, 2)
        def nn(P):
            if len(P) < 2: return np.full(len(P), np.inf)
            D = np.linalg.norm(P[:, None] - P[None], axis=2); np.fill_diagonal(D, np.inf); return D.min(1)
        out[r["uid"]] = dict(base=b, tip=t, len=np.array([arclen(a) for a in arms]), nn_base=nn(b), nn_tip=nn(t),
                             n_arms=len(arms), fam=r["source_family"],
                             lm={k: np.asarray(r["landmarks"].get(k, []), float).reshape(-1, 2) for k in LM},
                             ign=[MPath(np.asarray(p, float)) for p in r.get("ignore", []) if len(p) >= 3])
    return out

def drop_ignored(P, ign):
    P = np.asarray(P, float).reshape(-1, 2)
    if not len(P) or not ign: return P
    keep = np.ones(len(P), bool)
    for pth in ign:
        keep &= ~pth.contains_points(P[:, :2])
    return P[keep]

def match(P, G, r):
    """One-to-one matching within r. Returns (pi, gi, d) arrays of matched pairs."""
    if len(P) == 0 or len(G) == 0:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0)
    D = np.linalg.norm(P[:, None, :2] - G[None, :, :2], axis=2)
    C = np.where(D <= r, D, 1e6)
    pi, gi = linear_sum_assignment(C)
    ok = D[pi, gi] <= r
    return pi[ok], gi[ok], D[pi[ok], gi[ok]]

def prf(tp, npred, ngt):
    p = tp / max(npred, 1); rc = tp / max(ngt, 1)
    return p, rc, 2 * p * rc / max(p + rc, 1e-9)

def evaluate_points(pred, G, kind, radii=(2, 4, 6, 8), use_ignore=True):
    """pred {uid: (n,>=2) points}; kind 'base'|'tip'|landmark name. Pooled P/R/F1 per radius, plus per-GT records
    at each radius: matched flag and error (for strata) and matched errors at r=8 and 16."""
    res = {}
    tot = {r: [0, 0, 0] for r in radii}
    per_gt = {r: [] for r in radii}
    errs8, errs16 = [], []
    for u in UIDS:
        g = G[u]; Gp = g[kind] if kind in ("base", "tip") else g["lm"][kind]
        P = np.asarray(pred.get(u, np.zeros((0, 2))), float); P = P[:, :2] if P.ndim == 2 else P.reshape(-1, 2)
        if use_ignore: P = drop_ignored(P, g["ign"])
        for r in radii:
            pi, gi, d = match(P, Gp, r)
            tot[r][0] += len(pi); tot[r][1] += len(P); tot[r][2] += len(Gp)
            m = np.zeros(len(Gp), bool); m[gi] = True
            per_gt[r].append(m)
        _, _, d8 = match(P, Gp, 8); errs8.append(d8)
        _, _, d16 = match(P, Gp, 16); errs16.append(d16)
    for r in radii:
        p, rc, f = prf(*tot[r]); res[r] = dict(p=round(p, 4), r=round(rc, 4), f1=round(f, 4), tp=tot[r][0], npred=tot[r][1], ngt=tot[r][2])
    return dict(prf=res, matched={r: np.concatenate(per_gt[r]) if per_gt[r] else np.zeros(0, bool) for r in radii},
                err8=np.concatenate(errs8), err16=np.concatenate(errs16))

def strata(G, kind):  # crowd bins per kind: CROWD_BINS
    """Per-GT stratum labels in UIDS order: arm length bin, crowding bin (nearest other same-kind GT point), arms-in-crop bin, family."""
    L, C, N, F = [], [], [], []
    for u in UIDS:
        g = G[u]
        L += list(np.digitize(g["len"], [40, 80, 160])); C += list(np.digitize(g["nn_" + kind], CROWD_BINS[kind]))
        N += [0 if g["n_arms"] <= 7 else 1 if g["n_arms"] <= 12 else 2] * g["n_arms"]; F += [g["fam"]] * g["n_arms"]
    return dict(len=np.array(L), crowd=np.array(C), narms=np.array(N), fam=np.array(F))
LEN_LAB = ["<40", "40-80", "80-160", ">=160"]; NARM_LAB = ["3-7", "8-12", "13+"]
CROWD_BINS = {"base": [4, 7, 10], "tip": [10, 20, 40]}
CROWD_LABS = {"base": ["<4", "4-7", "7-10", ">=10"], "tip": ["<10", "10-20", "20-40", ">=40"]}

# ------------------------------------------------------------------ peaks
def peaks(heat, thr=0.02, nms=3, subpix="none"):
    """Local maxima of a [0,1] heat map (512x512) with greedy radius NMS (deepstarnoodles.decode.find_peaks logic).
    subpix: 'none' (integer pixel), 'quad' (separable 3-point parabola on log heat), 'cent' (5x5 heat-weighted centroid)."""
    k = 2 * int(nms) + 1
    pooled = maximum_filter(heat.astype(np.float32), size=k, mode="constant", cval=-np.inf)
    ys, xs = np.nonzero((heat >= pooled - 1e-6) & (heat >= thr))
    if len(xs) == 0: return np.zeros((0, 3), np.float32)
    s = heat[ys, xs]; order = np.argsort(-s); taken = np.zeros(len(xs), bool); keep = []
    for i in order:
        if taken[i]: continue
        keep.append(i); taken |= (xs - xs[i]) ** 2 + (ys - ys[i]) ** 2 <= nms * nms
    xs, ys, s = xs[keep].astype(float), ys[keep].astype(float), s[keep]
    H, W = heat.shape
    if subpix == "quad":
        lh = np.log(np.clip(heat, 1e-6, 1))
        for i in range(len(xs)):
            x, y = int(xs[i]), int(ys[i])
            if 0 < x < W - 1:
                a, b, c = lh[y, x - 1], lh[y, x], lh[y, x + 1]; den = a - 2 * b + c
                if den < 0: xs[i] += float(np.clip(0.5 * (a - c) / den, -1, 1))
            if 0 < y < H - 1:
                a, b, c = lh[y - 1, x], lh[y, x], lh[y + 1, x]; den = a - 2 * b + c
                if den < 0: ys[i] += float(np.clip(0.5 * (a - c) / den, -1, 1))
    elif subpix == "cent":
        for i in range(len(xs)):
            x, y = int(xs[i]), int(ys[i]); x0, x1, y0, y1 = max(0, x - 2), min(W, x + 3), max(0, y - 2), min(H, y + 3)
            w = heat[y0:y1, x0:x1].astype(float); w = np.clip(w - 0.5 * heat[y, x], 0, None)
            yy, xx = np.mgrid[y0:y1, x0:x1]
            if w.sum() > 0: xs[i], ys[i] = (w * xx).sum() / w.sum(), (w * yy).sum() / w.sum()
    return np.stack([xs, ys, s], 1).astype(np.float32)

def sigmoid(z): return 1.0 / (1.0 + np.exp(-z))

def hydra_maps(uid, chans=(5, 6, 7, 8, 9)):
    import torch
    raw = torch.load(B / f"ours_hc/cache_val/{uid}.pt")["raw"]
    return {c: sigmoid(raw[c].numpy().astype(np.float64)).astype(np.float32) for c in chans}

_FUSED = None
def fused_maps(uid):
    """Fused network (E22) logits at stride 3.2 (160x160) -> bilinear (align_corners=False) to 512 -> sigmoid, as Hydra does."""
    global _FUSED
    import torch, torch.nn.functional as F
    if _FUSED is None:
        z = np.load(KP / "cache/fused_val_kp.npz"); _FUSED = {u: i for i, u in enumerate(z["uids"])}, z["logits"]
    idx, L = _FUSED
    t = torch.from_numpy(L[idx[uid]].astype(np.float32))[None]
    up = F.interpolate(t, size=(512, 512), mode="bilinear", align_corners=False)[0].numpy()
    return {5 + i: sigmoid(up[i].astype(np.float64)).astype(np.float32) for i in range(5)}

# ------------------------------------------------------------------ curves
CURVE_METHODS = {
    "published": B / "anchor/ours_val.json",
    "stage1": B / "ours_hc/stage1/val_preds.json",
    "fused_E22": B / "ours_hc/fused/stage1/best/val_preds_r3.json",
    "yolo_pose": B / "methods/yolo_pose/final/val_preds_base.json",
    "keypoint_rcnn": B / "methods/keypoint_rcnn/final/val_preds_base.json",
    "sleap": B / "methods/sleap/final/val_preds_base.json",
    "dlc": B / "methods/dlc/final/val_preds_base.json",
    "armseg": B / "methods/armseg/final/val_preds_base.json",
    "classical": B / "methods/classical/final/val_preds_base.json",
}
def load_curves(name):
    d = json.load(open(CURVE_METHODS[name]))
    return {u: [np.asarray(a, float).reshape(-1, 2) for a in d.get(u, []) if len(a) >= 2] for u in UIDS}

def curve_ends(curves):
    return ({u: np.array([a[0] for a in v]).reshape(-1, 2) for u, v in curves.items()},
            {u: np.array([a[-1] for a in v]).reshape(-1, 2) for u, v in curves.items()})

# ------------------------------------------------------------------ arm matching (paper matcher, returns pairs)
sys.path.insert(0, str(B / "ours_hc"))
def arm_pairs(curves, tol=8.0):
    """Paper matcher (hc._match logic) at one tolerance; returns {uid: [(i_pred, j_gt, cost)]}."""
    import hc
    from scipy.spatial.distance import cdist
    out = {}
    for r in ROWS:
        gts = [np.asarray(g, float) for g in r["arms_gt"]]; dec = curves[r["uid"]]
        pairs = []
        for i, d in enumerate(dec):
            dd = hc._resample_polyline(np.asarray(d, float), spacing=2.0)
            for j, g in enumerate(gts):
                D = cdist(dd, g); pairs.append((0.5 * (D.min(1).mean() + D.min(0).mean()), i, j))
        pairs.sort(); ud, ug, res = set(), set(), []
        for c, i, j in pairs:
            if c > tol: break
            if i in ud or j in ug: continue
            ud.add(i); ug.add(j); res.append((i, j, c))
        out[r["uid"]] = res
    return out

def densify(p, step=1.0):
    p = np.asarray(p, float); seg = np.linalg.norm(np.diff(p, axis=0), axis=1); s = np.r_[0, np.cumsum(seg)]
    if s[-1] < 1e-9: return p[:1].copy()
    n = max(2, int(np.ceil(s[-1] / step)) + 1); q = np.linspace(0, s[-1], n)
    return np.stack([np.interp(q, s, p[:, 0]), np.interp(q, s, p[:, 1])], 1)

def set_end(poly, pt, which):
    """Move one end of a polyline to `pt`: cut the curve at the point nearest to `pt` (searched in the end's half of the
    arc) and join `pt` to it (straight extension when `pt` lies beyond the end)."""
    q = densify(poly, 1.0); n = len(q); pt = np.asarray(pt, float)[:2]
    if which == "base":
        k = int(np.argmin(np.linalg.norm(q[: max(1, n // 2)] - pt, axis=1)))
        return np.vstack([pt, q[k:]]) if k < n - 1 else np.vstack([pt, q[-2:]])
    k = n // 2 + int(np.argmin(np.linalg.norm(q[n // 2:] - pt, axis=1)))
    return np.vstack([q[: k + 1], pt]) if k > 0 else np.vstack([q[:2], pt])
