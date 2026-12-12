"""Numpy-only post-processing for the YOLO26-pose arm baseline (shared by predictor.py and sweep.py)."""
import numpy as np


def resample(p, step=2.0):
    p = np.asarray(p, np.float64)
    if len(p) < 2:
        return p
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    if s[-1] < 1e-6:
        return p[:1]
    t = np.linspace(0, s[-1], max(int(np.ceil(s[-1] / step)) + 1, 2))
    return np.stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])], 1)


def chamfer(a, b):
    d = np.linalg.norm(a[:, None] - b[None], axis=2)
    return 0.5 * (d.min(1).mean() + d.min(0).mean())


def chaikin(p, n):
    for _ in range(n):
        if len(p) < 3:
            return p
        q = 0.75 * p[:-1] + 0.25 * p[1:]
        r = 0.25 * p[:-1] + 0.75 * p[1:]
        mid = np.empty((2 * len(q), 2)); mid[0::2] = q; mid[1::2] = r
        p = np.concatenate([p[:1], mid[1:-1], p[-1:]])
    return p


def is_dup(cham, tip, dedup_px, dedup_hard=0.0, dedup_tip=0.0):
    """Duplicate rule. dedup_tip == 0: Chamfer < dedup_px. Otherwise a pair is a duplicate when Chamfer < dedup_hard,
    or Chamfer < dedup_px and the tips are closer than dedup_tip (neighbouring arms share a base but part at the tips)."""
    if cham >= dedup_px:
        return False
    if dedup_tip <= 0:
        return True
    return cham < dedup_hard or tip < dedup_tip


def rel_scores(scores, rel_k=3, rel_b=0.0):
    """Per-crop relative score: s / ref^rel_b, ref = mean of the crop's top rel_k scores (floor 0.05).
    Adapts the threshold to crops where the model is unsure of every arm (rel_b = 0: unchanged)."""
    scores = np.asarray(scores, np.float64)
    if rel_b <= 0 or not len(scores):
        return scores
    top = np.sort(scores)[::-1][:int(rel_k)]
    return scores / max(float(top.mean()), 0.05) ** rel_b


def postprocess(scores, kpts, kconf, conf=0.25, dedup_px=0.0, kpt_conf=0.0, smooth=0, max_det=60,
                dedup_hard=0.0, dedup_tip=0.0, rel_k=3, rel_b=0.0, **_):
    """scores (N,), kpts (N,K,2), kconf (N,K) or None -> list of polylines."""
    scores = rel_scores(scores, rel_k, rel_b)
    order = np.argsort(-scores)
    out, dense = [], []
    for i in order:
        if scores[i] < conf or len(out) >= max_det:
            break
        p = kpts[i].astype(np.float64)
        if kpt_conf > 0 and kconf is not None:
            keep = np.nonzero(kconf[i] >= kpt_conf)[0]
            last = keep.max() if len(keep) else 1
            p = p[: max(last + 1, 2)]
        if smooth:
            p = chaikin(p, int(smooth))
        if dedup_px > 0:
            d = resample(p, 2.0)
            if any(is_dup(chamfer(d, e), np.linalg.norm(p[-1] - q[-1]), dedup_px, dedup_hard, dedup_tip)
                   for e, q in zip(dense, out)):
                continue
            dense.append(d)
        out.append(p)
    return out


# ---------------------------------------------------------------- test-time augmentation
# A view is either a dihedral (t, fx, fy) tuple (transpose, flip x, flip y; same 512 frame), or a rotation
# ("r", angle_deg, fx): flip x first, then rotate about the crop centre by angle_deg into a larger CANVAS x CANVAS
# frame filled grey 114 (nothing is cut off; the predictor scales imgsz with the canvas so arms keep their scale).
ROT_CANVAS = 768
ROT8 = [("r", a, fx) for fx in (0, 1) for a in (45, 135, 225, 315)]
VIEWS = {1: [(0, 0, 0)], 2: [(0, 0, 0), (0, 1, 0)], 4: [(0, 0, 0), (0, 1, 0), (0, 0, 1), (0, 1, 1)],
         8: [(t, fx, fy) for t in (0, 1) for fx in (0, 1) for fy in (0, 1)]}
VIEWS[16] = VIEWS[8] + ROT8
VIEWS["f4r4"] = VIEWS[4] + ROT8[:4]          # 4 flips + 4 rotations by 45 + k*90 deg
VIEWS["r2"] = [(0, 0, 0), ("r", 45, 0)]
VIEWS["f2r2"] = [(0, 0, 0), (0, 1, 0), ("r", 45, 0), ("r", 45, 1)]


def _rot_M(ang, size=512, canvas=None, pixel_index=False):
    """Affine map crop -> canvas. Keypoints are continuous coordinates (pixel i spans [i, i+1]); cv2.warpAffine works
    on pixel indices (pixel i at i), so the image warp uses the centre shifted by -0.5."""
    import cv2
    canvas = ROT_CANVAS if canvas is None else canvas
    c = size / 2.0 - (0.5 if pixel_index else 0.0)
    M = cv2.getRotationMatrix2D((c, c), float(ang), 1.0)
    M[:, 2] += (canvas - size) / 2.0
    return M


def view_image(im, v):
    if len(v) == 4 or v[0] == "r":
        import cv2
        _, ang, fx = v[:3]
        if fx:
            im = im[:, ::-1]
        im = np.ascontiguousarray(im)
        return cv2.warpAffine(im, _rot_M(ang, im.shape[0], pixel_index=True), (ROT_CANVAS, ROT_CANVAS), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(114, 114, 114))
    t, fx, fy = v
    if t:
        im = im.transpose(1, 0, 2)
    if fx:
        im = im[:, ::-1]
    if fy:
        im = im[::-1]
    return np.ascontiguousarray(im)


def unview_points(xy, v, size=512):
    """Map keypoints (..., 2) predicted on view_image(im, v) back to the original crop."""
    xy = np.array(xy, np.float64, copy=True)
    if v[0] == "r":
        import cv2
        _, ang, fx = v[:3]
        Mi = cv2.invertAffineTransform(_rot_M(ang, size))
        xy = xy @ Mi[:, :2].T + Mi[:, 2]
        if fx:
            xy[..., 0] = size - xy[..., 0]
        return xy
    t, fx, fy = v
    if fy:
        xy[..., 1] = size - xy[..., 1]
    if fx:
        xy[..., 0] = size - xy[..., 0]
    if t:
        xy = xy[..., ::-1].copy()
    return xy


def _fixed(p, n=24):
    p = np.asarray(p, np.float64)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    if s[-1] < 1e-6:
        return np.repeat(p[:1], n, 0)
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])], 1)


def fuse_views(per_view, merge_px=6.0, min_raw=0.01, kp="mean"):
    kp_mode = kp
    """per_view: list over views of (scores (N,), kpts (N,K,2) already in original coords).
    Greedy clustering by symmetric Chamfer (24-pt resampling), at most one member per view per cluster.
    Fused score = sum of member scores / number of views; keypoints = score-weighted mean.
    Returns (scores (M,), kpts (M,K,2), kconf None)."""
    nv = len(per_view)
    items = [(float(s), kp, vi) for vi, (sc, xy) in enumerate(per_view) for s, kp in zip(sc, xy) if s >= min_raw]
    items.sort(key=lambda x: -x[0])
    reps, mem = [], []  # reps: (C, 24, 2)
    for s, kp, vi in items:
        d = _fixed(kp)
        j = -1
        if reps:
            R = np.stack(reps)
            D = np.linalg.norm(R[:, :, None] - d[None, None], axis=3)  # C,24,24
            ch = 0.5 * (D.min(2).mean(1) + D.min(1).mean(1))
            for c in np.argsort(ch):
                if ch[c] >= merge_px:
                    break
                if vi not in mem[c][2]:
                    j = int(c); break
            if j < 0 and ch.min() < merge_px:
                continue  # a duplicate from a view already in its cluster: drop
        if j < 0:
            reps.append(d); mem.append([[s], [kp], {vi}])
        else:
            mem[j][0].append(s); mem[j][1].append(kp); mem[j][2].add(vi)
    if not mem:
        return np.zeros(0), np.zeros((0, 1, 2)), None
    sc = np.array([sum(m[0]) / nv for m in mem])
    if kp_mode == "top":  # keypoints of the highest-scoring member
        kps = np.stack([m[1][0] for m in mem])
    elif kp_mode == "median":
        kps = np.stack([np.median(np.stack(m[1]), axis=0) for m in mem])
    else:
        kps = np.stack([np.average(np.stack(m[1]), axis=0, weights=np.asarray(m[0])) for m in mem])
    return sc, kps, None
