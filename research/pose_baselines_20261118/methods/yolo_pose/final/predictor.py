"""Frozen predictor for the YOLO26-pose arm baseline (common interface of harness/run_predictor.py).

Method: Ultralytics YOLO26s-pose, one detected object = one arm, its K = 12 keypoints = the arm polyline from
base to tip. Frozen experiment e011-pad64-tta8-rel (see README.md):
  1. each 512 x 512 crop gets a 64-px grey (114) border (640 x 640 canvas, run at imgsz 800 = the 1.25x pixel scale
     the model was trained at);
  2. the canvas is run in all 8 dihedral views (identity, flips, transpose); keypoints are mapped back;
  3. candidates of the 8 views are clustered greedily by symmetric Chamfer distance (< merge_px, at most one member
     per view); fused score = sum of member scores / 8, fused keypoints = score-weighted mean;
  4. per-crop relative score s / mean(top rel_k fused scores)^rel_b, threshold `conf`, Chamfer de-duplication
     (dedup_px) closest-score first; the K keypoints joined by straight segments are the output polyline.

Everything after image decoding happens in predict(). All views of all images in a call go through the network
in chunks of `chunk` images (one ultralytics predict call per chunk), so batch size 1 already runs 8 images at once.

This file is self-contained (numpy + ultralytics + torch). It is a trimmed copy of code/predictor.py and
code/postproc.py restricted to what the frozen config uses (rotation views and unused post-processing removed);
the arithmetic is unchanged.
"""
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent

# dihedral views (transpose, flip x, flip y) of a square image
VIEWS = {1: [(0, 0, 0)], 2: [(0, 0, 0), (0, 1, 0)], 4: [(0, 0, 0), (0, 1, 0), (0, 0, 1), (0, 1, 1)],
         8: [(t, fx, fy) for t in (0, 1) for fx in (0, 1) for fy in (0, 1)]}


def view_image(im, v):
    t, fx, fy = v
    if t:
        im = im.transpose(1, 0, 2)
    if fx:
        im = im[:, ::-1]
    if fy:
        im = im[::-1]
    return np.ascontiguousarray(im)


def unview_points(xy, v, size=512):
    """Map keypoints (..., 2) predicted on view_image(im, v) back to the original crop (continuous coordinates)."""
    xy = np.array(xy, np.float64, copy=True)
    t, fx, fy = v
    if fy:
        xy[..., 1] = size - xy[..., 1]
    if fx:
        xy[..., 0] = size - xy[..., 0]
    if t:
        xy = xy[..., ::-1].copy()
    return xy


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


def rel_scores(scores, rel_k=3, rel_b=0.0):
    """Per-crop relative score: s / ref^rel_b, ref = mean of the crop's top rel_k scores (floor 0.05)."""
    scores = np.asarray(scores, np.float64)
    if rel_b <= 0 or not len(scores):
        return scores
    top = np.sort(scores)[::-1][:int(rel_k)]
    return scores / max(float(top.mean()), 0.05) ** rel_b


def postprocess(scores, kpts, conf=0.25, dedup_px=0.0, smooth=0, max_det=60, rel_k=3, rel_b=0.0):
    """scores (N,), kpts (N,K,2) -> list of polylines (score order, duplicates removed)."""
    scores = rel_scores(scores, rel_k, rel_b)
    order = np.argsort(-scores)
    out, dense = [], []
    for i in order:
        if scores[i] < conf or len(out) >= max_det:
            break
        p = kpts[i].astype(np.float64)
        if smooth:
            p = chaikin(p, int(smooth))
        if dedup_px > 0:
            d = resample(p, 2.0)
            if any(chamfer(d, e) < dedup_px for e in dense):
                continue
            dense.append(d)
        out.append(p)
    return out


def _fixed(p, n=24):
    p = np.asarray(p, np.float64)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    if s[-1] < 1e-6:
        return np.repeat(p[:1], n, 0)
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])], 1)


def fuse_views(per_view, merge_px=6.0, min_raw=0.01, kp_mode="mean"):
    """per_view: list over views of (scores (N,), kpts (N,K,2) in original coordinates).
    Greedy clustering by symmetric Chamfer (24-pt resampling), at most one member per view per cluster.
    Fused score = sum of member scores / number of views; keypoints = score-weighted mean (or median / top)."""
    nv = len(per_view)
    items = [(float(s), kp, vi) for vi, (sc, xy) in enumerate(per_view) for s, kp in zip(sc, xy) if s >= min_raw]
    items.sort(key=lambda x: -x[0])
    reps, mem = [], []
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
        return np.zeros(0), np.zeros((0, 1, 2))
    sc = np.array([sum(m[0]) / nv for m in mem])
    if kp_mode == "top":
        kps = np.stack([m[1][0] for m in mem])
    elif kp_mode == "median":
        kps = np.stack([np.median(np.stack(m[1]), axis=0) for m in mem])
    else:
        kps = np.stack([np.average(np.stack(m[1]), axis=0, weights=np.asarray(m[0])) for m in mem])
    return sc, kps


def _resolve(path):
    """Config paths: absolute, or relative to /workspace/pb, or relative to this file's folder (local copies)."""
    p = Path(path)
    for c in ([p] if p.is_absolute() else [Path("/workspace/pb") / p, HERE / p]) + [HERE / "weights" / p.name]:
        if c.exists():
            return str(c)
    raise FileNotFoundError(path)


class Predictor:
    def __init__(self, device="cuda", weights="weights/best.pt", imgsz=640, conf=0.35, iou=0.7, max_det=60,
                 end2end=False, half=True, tta=8, merge_px=6.0, min_raw=0.01, kp="mean", pad=64,
                 dedup_px=7.0, smooth=0, rel_k=3, rel_b=0.25, chunk=32, **unused):
        if unused:
            raise ValueError(f"unknown config keys: {sorted(unused)}")
        self.model = YOLO(_resolve(weights))
        self.device, self.pad, self.chunk = device, int(pad), int(chunk)
        self.views = VIEWS[int(tta)]
        self.merge_px, self.min_raw, self.kp = float(merge_px), float(min_raw), kp
        raw_conf = min(min_raw, conf) if len(self.views) > 1 else conf
        canvas = 512 + 2 * self.pad  # keep the 512-crop pixel scale imgsz/512 on the padded canvas
        self.kw = dict(imgsz=int(np.ceil(canvas * imgsz / 512 / 32 - 1e-6)) * 32, conf=raw_conf, iou=iou,
                       max_det=max(max_det, 60), half=half, device=device, verbose=False,
                       nms=False if end2end else None)  # ultralytics 8.4: nms=False -> NMS-free head, None -> NMS head
        self.post = dict(conf=conf, dedup_px=dedup_px, smooth=smooth, max_det=max_det, rel_k=rel_k, rel_b=rel_b)
        self.predict([np.zeros((512, 512, 3), np.uint8)])  # warm-up (fuses the model, builds the predictor)

    @torch.inference_mode()
    def _net(self, canvases):
        """canvases: list of padded RGB views -> list of (scores, keypoints in padded-canvas coordinates)."""
        out = []
        for i in range(0, len(canvases), self.chunk):
            res = self.model.predict([c[..., ::-1] for c in canvases[i:i + self.chunk]], **self.kw)  # BGR in
            for r in res:
                if r.keypoints is not None and r.boxes is not None and len(r.boxes):
                    out.append((r.boxes.conf.float().cpu().numpy(), r.keypoints.xy.float().cpu().numpy()))
                else:
                    out.append((np.zeros(0), np.zeros((0, 1, 2))))
        return out

    def predict(self, images):
        p, nv = self.pad, len(self.views)
        canvases = []
        for im in images:
            for v in self.views:
                w = view_image(im, v)
                canvases.append(np.pad(w, ((p, p), (p, p), (0, 0)), constant_values=114) if p else w)
        raw = self._net(canvases)
        polys = []
        for i, im in enumerate(images):
            per_view = []
            for j, v in enumerate(self.views):
                sc, xy = raw[i * nv + j]
                per_view.append((sc, unview_points(xy - p, v, im.shape[0]) if len(sc) else xy))
            if nv > 1:
                sc, kps = fuse_views(per_view, self.merge_px, self.min_raw, self.kp)
            else:
                sc, kps = per_view[0]
            polys.append(postprocess(sc, kps, **self.post))
        return polys
