"""Disc localisation by ranking candidate centres (classical, learned with gradient-boosted trees).

Candidates: local maxima of the smoothed disc map, local maxima of a radial-arm score, and the crop centre.
Features per candidate: smoothed disc probability at several scales, disc component size, distance to the crop
centre, and the arm-centre (tube) map sampled on circles around the candidate (mean, coverage, number of
crossings = arms leaving the candidate radially). Label: candidate within max(10 px, 0.6 r) of the annotated disc
centre (mean of the arm bases).
The chosen centre is turned into a cleaned disc map: the disc probability restricted to a neighbourhood of the
centre, plus a small disk so a disc always exists there.

python disc_loc.py train --probs runs/X/heldout_probs.npz --split train --out runs/X/disc_loc.pkl
python disc_loc.py eval --probs runs/X/val_probs.npz --model runs/X/disc_loc.pkl
"""
import argparse, json, pickle, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import cv2
from scipy import ndimage as ndi

DATA = Path("$CAMPAIGN/data")
ANG = np.linspace(0, 2 * np.pi, 72, endpoint=False)
RADII = (12, 18, 26, 36, 50, 70)
TOL = 15.0


def _sample(M, xs, ys):
    xi = np.clip(np.round(xs).astype(int), 0, M.shape[1] - 1)
    yi = np.clip(np.round(ys).astype(int), 0, M.shape[0] - 1)
    inside = (xs >= 0) & (xs < M.shape[1]) & (ys >= 0) & (ys < M.shape[0])
    return np.where(inside, M[yi, xi], 0.0), inside


def candidates(pt, pd):
    g8 = cv2.GaussianBlur(pd, (0, 0), 6)
    pts = []
    mx = ndi.maximum_filter(g8, size=21)
    ys, xs = np.nonzero((g8 == mx) & (g8 > 0.05))
    order = np.argsort(-g8[ys, xs])[:12]
    pts += [(float(xs[k]), float(ys[k])) for k in order]
    # radial-arm score on a coarse grid (stride 8): tube coverage on circles of radius 26 and 40
    gt_ = cv2.GaussianBlur(pt, (0, 0), 2)
    grid = np.arange(16, 512, 8, dtype=np.float32)
    gx, gy = np.meshgrid(grid, grid)
    sc = np.zeros(gx.shape, np.float32)
    for r in (26, 40):
        for a in ANG[::2]:
            v, _ = _sample(gt_, gx + r * np.cos(a), gy + r * np.sin(a))
            sc += v
    smx = ndi.maximum_filter(sc, size=5)
    yy, xx = np.nonzero(sc == smx)
    order = np.argsort(-sc[yy, xx])[:8]
    pts += [(float(gx[yy[k], xx[k]]), float(gy[yy[k], xx[k]])) for k in order]
    pts.append((255.5, 255.5))
    # merge near-duplicates (< 6 px)
    out = []
    for p in pts:
        if all((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 > 36 for q in out):
            out.append(p)
    return np.array(out, np.float32)


def features(pt, pd, P):
    g = {s: cv2.GaussianBlur(pd, (0, 0), s) for s in (2, 6, 12, 24)}
    gt_ = cv2.GaussianBlur(pt, (0, 0), 2)
    lab, n = ndi.label(pd > 0.5)
    sizes = np.bincount(lab.ravel()) if n else np.zeros(1)
    F = []
    gmax = {s: float(g[s].max()) + 1e-6 for s in g}
    for x, y in P:
        xi, yi = int(round(x)), int(round(y))
        f = [g[s][yi, xi] for s in g] + [g[s][yi, xi] / gmax[s] for s in g]
        cl = lab[yi, xi]
        if cl == 0 and n:
            # nearest component within 10 px
            win = lab[max(0, yi - 10):yi + 11, max(0, xi - 10):xi + 11]
            ids = win[win > 0]
            cl = int(np.bincount(ids).argmax()) if len(ids) else 0
        area = float(sizes[cl]) if cl else 0.0
        f += [area, area / max(sizes[1:].max() if n else 1, 1), np.hypot(x - 255.5, y - 255.5) / 256.0, x / 512, y / 512]
        r_est = max(np.sqrt(area / np.pi), 6.0)
        for r in RADII + tuple(k * r_est for k in (1.5, 2.5, 4.0)):
            v, ins = _sample(gt_, x + r * np.cos(ANG), y + r * np.sin(ANG))
            on = v > 0.5
            f += [float(v.mean()), float(on.mean()), float((on & ~np.roll(on, 1)).sum()), float(ins.mean())]
        v, _ = _sample(pd, x + r_est * 2 * np.cos(ANG), y + r_est * 2 * np.sin(ANG))
        f += [float(v.mean()), r_est]
        F.append(f)
    F = np.array(F, np.float32)
    # within-crop relative features
    rel = F[:, [0, 1, 2, 3, 8]] - F[:, [0, 1, 2, 3, 8]].max(0, keepdims=True)
    return np.concatenate([F, rel], 1)


def gt_centre(row):
    b = np.array([a[0] for a in row["arms_gt"]], np.float32)
    c = b.mean(0)
    r = float(np.linalg.norm(b - c, axis=1).mean())
    return c, r


def clean_disc(pd, c, r_est):
    """Disc map restricted to a neighbourhood of centre c, plus a small disk at c."""
    yy, xx = np.mgrid[0:pd.shape[0], 0:pd.shape[1]]
    d2 = (xx - c[0]) ** 2 + (yy - c[1]) ** 2
    R = max(2.5 * r_est, 20.0)
    disk = (d2 <= max(0.6 * r_est, 5.0) ** 2).astype(np.float32)
    return np.where(d2 <= R * R, np.maximum(pd, 0.6 * disk), 0).astype(np.float32)


_M = {}


def locate(pt, pd, model):
    if model not in _M:
        _M[model] = pickle.load(open(model, "rb"))
    clf = _M[model]["clf"]
    P = candidates(pt, pd)
    F = features(pt, pd, P)
    s = clf.predict_proba(F)[:, 1]
    k = int(np.argmax(s))
    r_est = float(F[k, -6])  # r_est column (before the 5 relative features)
    return P[k], r_est, float(s[k])


Z = None; ROWS = None


def _init(path, split):
    global Z, ROWS
    z = np.load(path); Z = (z["uids"], z["tube"], z["disc"])
    rows = {json.loads(l)["uid"]: json.loads(l) for l in open(DATA / f"{split}.jsonl")}
    ROWS = [rows[u] for u in Z[0]]


def _work(i):
    pt = Z[1][i].astype(np.float32); pd = Z[2][i].astype(np.float32)
    P = candidates(pt, pd); F = features(pt, pd, P)
    c, r = gt_centre(ROWS[i])
    d = np.linalg.norm(P - c[None], axis=1)
    y = d <= max(TOL, r)
    return F, y, d, i


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode"); ap.add_argument("--probs"); ap.add_argument("--split", default="train")
    ap.add_argument("--out"); ap.add_argument("--model"); ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    split = a.split if a.mode == "train" else "val"
    n = len(np.load(a.probs)["uids"])
    with Pool(a.procs, initializer=_init, initargs=(a.probs, split)) as pool:
        res = pool.map(_work, range(n), chunksize=4)
    hit = np.mean([r[1].any() for r in res])
    print(f"crops {n} candidates/crop {np.mean([len(r[1]) for r in res]):.1f} any-candidate-hit {hit:.3f}")
    if a.mode == "train":
        from sklearn.ensemble import HistGradientBoostingClassifier
        X = np.concatenate([r[0] for r in res]); y = np.concatenate([r[1] for r in res])
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, early_stopping=True,
                                             validation_fraction=0.15, n_iter_no_change=30, random_state=0).fit(X, y)
        pickle.dump({"clf": clf}, open(a.out, "wb"))
        print("saved", a.out, "iters", clf.n_iter_)
    else:
        clf = pickle.load(open(a.model, "rb"))["clf"]
        err = []
        for F, y, d, i in res:
            s = clf.predict_proba(F)[:, 1]
            err.append(d[int(np.argmax(s))])
        err = np.array(err)
        print("chosen-centre error px quartiles", np.percentile(err, [50, 75, 90]).round(1), "frac > 30 px", (err > 30).mean().round(3))
