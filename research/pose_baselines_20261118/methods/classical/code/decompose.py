"""Probability maps -> central star mask -> skeleton graph -> one polyline per arm (disc boundary -> tip)."""
import numpy as np
import cv2
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from skimage.morphology import skeletonize

DEFAULTS = dict(
    t_tube=0.5, t_disc=0.5, blur=1.0, close_r=1, min_area=30, disc_min_area=40,
    keep_gap=12.0, disc_dilate=2, spur_len=12.0, min_arm_len=10.0, dedupe_px=4.0,
    smooth=2, center_prior=0.0, fill_holes=1,
)


def _disc_mask(p_disc, P):
    H, W = p_disc.shape
    m = p_disc > P["t_disc"]
    lab, n = ndi.label(m)
    c = np.array([(H - 1) / 2, (W - 1) / 2])
    if n:
        sizes = ndi.sum(m, lab, range(1, n + 1))
        com = np.array(ndi.center_of_mass(m, lab, range(1, n + 1)))
        d = np.linalg.norm(com - c, axis=1)
        score = sizes / (1.0 + (d / 64.0) ** 2)
        k = int(np.argmax(score))
        if sizes[k] >= P["disc_min_area"]:
            disc = lab == k + 1
            disc = ndi.binary_fill_holes(disc)
            return disc
    # fallback: small disc at the probability-weighted centre of the disc map near the image centre
    yy, xx = np.mgrid[0:H, 0:W]
    w = p_disc * np.exp(-((yy - c[0]) ** 2 + (xx - c[1]) ** 2) / (2 * 80.0 ** 2))
    if w.sum() > 1e-6:
        cy, cx = (w * yy).sum() / w.sum(), (w * xx).sum() / w.sum()
    else:
        cy, cx = c
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= 8 ** 2


def _graph(sk):
    ys, xs = np.nonzero(sk)
    idx = -np.ones(sk.shape, np.int64)
    idx[ys, xs] = np.arange(len(ys))
    rows, cols, w = [], [], []
    H, W = sk.shape
    for dy, dx, d in ((0, 1, 1.0), (1, 0, 1.0), (1, 1, 2 ** 0.5), (1, -1, 2 ** 0.5)):
        y2, x2 = ys + dy, xs + dx
        ok = (y2 >= 0) & (y2 < H) & (x2 >= 0) & (x2 < W)
        j = np.full(len(ys), -1)
        j[ok] = idx[y2[ok], x2[ok]]
        ok = j >= 0
        rows += [np.arange(len(ys))[ok]]; cols += [j[ok]]; w += [np.full(ok.sum(), d)]
    r = np.concatenate(rows); c = np.concatenate(cols); ww = np.concatenate(w)
    G = coo_matrix((np.r_[ww, ww], (np.r_[r, c], np.r_[c, r])), shape=(len(ys), len(ys))).tocsr()
    return G, ys, xs


def _smooth(poly, k):
    if k <= 0 or len(poly) < 2 * k + 2:
        return poly
    pad = np.r_[np.repeat(poly[:1], k, 0), poly, np.repeat(poly[-1:], k, 0)]
    ker = np.ones(2 * k + 1) / (2 * k + 1)
    out = np.stack([np.convolve(pad[:, i], ker, mode="valid") for i in range(2)], 1)
    out[0], out[-1] = poly[0], poly[-1]
    return out


def _length(p):
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) if len(p) > 1 else 0.0


def _chamfer(a, b):
    d = np.linalg.norm(a[:, None] - b[None], axis=2)
    return 0.5 * (d.min(1).mean() + d.min(0).mean())


def decompose(p_tube, p_disc, **cfg):
    P = {**DEFAULTS, **cfg}
    if P["blur"] > 0:
        p_tube = cv2.GaussianBlur(p_tube.astype(np.float32), (0, 0), P["blur"])
        p_disc = cv2.GaussianBlur(p_disc.astype(np.float32), (0, 0), P["blur"])
    disc = _disc_mask(p_disc, P)
    arm = p_tube > P["t_tube"]
    if P["close_r"] > 0:
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * P["close_r"] + 1,) * 2)
        arm = cv2.morphologyEx(arm.astype(np.uint8), cv2.MORPH_CLOSE, se) > 0
    fg = arm | disc
    if P.get("fill_holes", 1):
        fg = ndi.binary_fill_holes(fg)
    lab, n = ndi.label(fg, structure=np.ones((3, 3)))
    if n == 0:
        return []
    # keep components touching or near the disc
    dist_disc = ndi.distance_transform_edt(~disc)
    keep = np.zeros(n + 1, bool)
    mins = ndi.minimum(dist_disc, lab, range(1, n + 1))
    sizes = ndi.sum(fg, lab, range(1, n + 1))
    keep[1:] = (np.asarray(mins) <= P["keep_gap"]) & (np.asarray(sizes) >= P["min_area"])
    fg = keep[lab]
    sk = skeletonize(fg)
    dd = disc
    if P["disc_dilate"] > 0:
        dd = ndi.binary_dilation(disc, iterations=int(P["disc_dilate"]))
    sk &= ~dd
    if sk.sum() == 0:
        return []
    G, ys, xs = _graph(sk)
    deg = np.diff(G.indptr)
    # roots: skeleton pixels next to the dilated disc (one per contact cluster), else nearest pixel per component
    ring = ndi.binary_dilation(dd, iterations=1) & sk
    from scipy.sparse.csgraph import connected_components
    ncomp, comp = connected_components(G, directed=False)
    dpx = dist_disc[ys, xs]
    roots = set(np.nonzero(ring[ys, xs])[0].tolist())
    for c in range(ncomp):
        members = np.nonzero(comp == c)[0]
        if not any(m in roots for m in members):
            roots.add(int(members[np.argmin(dpx[members])]))
    roots = np.array(sorted(roots))
    dist, pred, src = dijkstra(G, directed=False, indices=roots, min_only=True, return_predecessors=True)
    leaves = [i for i in np.nonzero(deg <= 1)[0] if i not in set(roots.tolist()) and np.isfinite(dist[i])]
    # spur pruning: a leaf's private branch = path back until a node with deg >= 3 (or a root)
    rootset = set(roots.tolist())
    paths = []
    for lf in leaves:
        path = [lf]; cur = lf
        while pred[cur] >= 0:
            cur = pred[cur]; path.append(cur)
        paths.append(path)
    # private branch length: from leaf to first node shared with another path (junction)
    count = {}
    for p in paths:
        for v in p:
            count[v] = count.get(v, 0) + 1
    polys = []
    for p in paths:
        pts = np.stack([xs[p], ys[p]], 1).astype(np.float32)[::-1]  # root -> leaf
        priv = [v for v in p if count[v] == 1]
        priv_len = len(priv)
        shared = len(p) - priv_len
        if shared > 0 and priv_len < P["spur_len"]:
            continue
        if _length(pts) < P["min_arm_len"]:
            continue
        if P.get("t_mean", 0) > 0 and float(p_tube[ys[p], xs[p]].mean()) < P["t_mean"]:
            continue
        polys.append(_smooth(pts, int(P["smooth"])))
    # remove near-duplicates (keep longer)
    polys.sort(key=_length, reverse=True)
    out = []
    for q in polys:
        qs = q[:: max(1, len(q) // 60)]
        if any(_chamfer(qs, o[:: max(1, len(o) // 60)]) < P["dedupe_px"] for o in out):
            continue
        out.append(q)
    return out
