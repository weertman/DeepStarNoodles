"""Arm instance segmentation (Ultralytics YOLO26-seg) + mask centreline extraction. Frozen version (armseg/final).

Predictor(device, **config) with config = final/config.json (16-member ensemble X1: two YOLO26-seg models x two
input sizes x four flips, agreement-weighted mask vote, then skeleton -> longest path -> smoothed polyline).
predict(list of uint8 RGB 512x512) -> per image list of N x 2 polylines (512-px coords, base -> tip).

Relative weight paths in the config resolve against PB_ROOT (env) or, by default, the folder three levels above
this file (final -> armseg -> methods -> pb), i.e. /workspace/pb on the pods.
Identical to code/predictor.py (round 6/7 development version) except: path resolution, and the members that
share (weights, imgsz) run as one batched network call over all their flips (group_members, chunk images per call).
"""
import os
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from skimage.morphology import skeletonize

DEFAULTS = dict(weights=None, imgsz=512, conf=0.25, iou=0.7, retina=True, half=True, max_det=100,
                mask_nms=0.3, nms_mode="iou", min_area=20, min_len=8.0, extend=0.0, smooth=2.0, step=2.0,
                largest_cc=True, orient=True, tta=0, mask_thr=0.5, box_pad=0.0, cl_nms=0.0, far_ratio=0.0, far_abs=10.0,
                split=0.0, split_min=12.0, members=None, fuse="vote", fmask="avg", mconf=0.05, fuse_cpu=False,
                group_members=True, chunk=64)

ROOT = Path(os.environ.get("PB_ROOT") or Path(__file__).resolve().parents[3])


def _resolve(p):
    p = Path(p)
    return str(p if p.is_absolute() else ROOT / p)


def patch_mask_decoder(mask_thr=0.5, box_pad=0.0):
    """Replace ultralytics' retina-mask decoder: threshold the mask probability at mask_thr (default 0.5 = stock)
    and crop to the predicted box grown by box_pad px on every side (0 = stock)."""
    import math
    import torch.nn.functional as F
    from ultralytics.utils import ops
    if not hasattr(ops, "_stock_pmn"):
        ops._stock_pmn = ops.process_mask_native
    if mask_thr == 0.5 and box_pad == 0:
        ops.process_mask_native = ops._stock_pmn
        return
    t = float(math.log(mask_thr / (1 - mask_thr)))

    def pmn(protos, masks_in, bboxes, shape):
        c, mh, mw = protos.shape
        h, w = shape
        if masks_in.shape[0] == 0:
            return torch.zeros((0, h, w), dtype=torch.uint8, device=masks_in.device)
        coeffs = (masks_in @ protos.float().view(c, -1)).view(1, -1, mh, mw)
        gain = min(4 * mh / h, 4 * mw / w)
        pad = (4 * mh - max(round(h * gain), 1)) | (4 * mw - max(round(w * gain), 1))
        f = 4 // math.gcd(4, pad | pad // 2)
        cc = F.interpolate(coeffs, scale_factor=f, mode="bilinear") if f > 1 else coeffs
        m = (ops.scale_masks(cc, shape)[0] > t).to(torch.uint8)
        b = bboxes.clone()
        b[:, :2] -= box_pad; b[:, 2:] += box_pad
        return ops.crop_mask(m, b)
    ops.process_mask_native = pmn


def longest_skeleton_path(sk):
    ys, xs = np.nonzero(sk)
    n = len(ys)
    if n == 0:
        return None
    if n == 1:
        return np.array([[xs[0], ys[0]]], np.float64)
    idx = -np.ones(sk.shape, np.int64); idx[ys, xs] = np.arange(n)
    H, W = sk.shape
    rows, cols, w = [], [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        y2 = ys + dy; x2 = xs + dx
        ok = (y2 >= 0) & (y2 < H) & (x2 >= 0) & (x2 < W)
        j = np.full(n, -1); j[ok] = idx[y2[ok], x2[ok]]
        ok = j >= 0
        rows.append(np.arange(n)[ok]); cols.append(j[ok]); w.append(np.full(ok.sum(), np.hypot(dy, dx)))
    r = np.concatenate(rows); c = np.concatenate(cols); ww = np.concatenate(w)
    G = coo_matrix((ww, (r, c)), shape=(n, n)).tocsr()
    d0 = dijkstra(G, directed=False, indices=0)
    d0[~np.isfinite(d0)] = -1
    a = int(np.argmax(d0))
    da, pred = dijkstra(G, directed=False, indices=a, return_predecessors=True)
    da[~np.isfinite(da)] = -1
    b = int(np.argmax(da))
    path = [b]
    while path[-1] != a and pred[path[-1]] >= 0:
        path.append(pred[path[-1]])
    path = np.array(path[::-1])
    return np.stack([xs[path], ys[path]], 1).astype(np.float64)


def resample(p, step):
    if len(p) < 2:
        return p
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    if s[-1] <= 0:
        return p[:1]
    t = np.arange(0, s[-1] + 1e-6, step)
    if t[-1] < s[-1] - 1e-6:
        t = np.append(t, s[-1])
    return np.stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])], 1)


def smooth_poly(p, sigma):
    if sigma <= 0 or len(p) < 5:
        return p
    q = ndimage.gaussian_filter1d(p, sigma, axis=0, mode="nearest")
    q[0], q[-1] = p[0], p[-1]
    return q


def centreline(m, cfg):
    """m: bool HxW mask -> polyline (N x 2) or None."""
    ry = np.flatnonzero(m.any(1))
    if len(ry) == 0:
        return None
    rx = np.flatnonzero(m.any(0))
    y0, y1, x0, x1 = max(ry[0] - 2, 0), ry[-1] + 3, max(rx[0] - 2, 0), rx[-1] + 3
    sub = m[y0:y1, x0:x1]
    if cfg["largest_cc"]:
        lab, nl = ndimage.label(sub)
        if nl > 1:
            sizes = np.bincount(lab.ravel())[1:]
            sub = lab == (1 + int(np.argmax(sizes)))
    if sub.sum() < cfg["min_area"]:
        return None
    sk = skeletonize(sub)
    p = longest_skeleton_path(sk)
    if p is None:
        return None
    p = p + np.array([x0, y0], np.float64)
    if cfg["extend"] > 0 and len(p) >= 2:
        dt = ndimage.distance_transform_edt(np.pad(sub, 1))[1:-1, 1:-1]
        ext = []
        for end, back in ((0, min(6, len(p) - 1)), (len(p) - 1, max(len(p) - 7, 0))):
            e = p[end]; v = e - p[back]; nv = np.linalg.norm(v)
            if nv < 1e-6:
                ext.append(None); continue
            d = dt[int(e[1]) - y0, int(e[0]) - x0] * cfg["extend"]
            ext.append(e + v / nv * d)
        if ext[0] is not None:
            p = np.vstack([ext[0][None], p])
        if ext[1] is not None:
            p = np.vstack([p, ext[1][None]])
    p = resample(p, 1.0)
    p = smooth_poly(p, cfg["smooth"])
    p = resample(p, cfg["step"])
    L = np.linalg.norm(np.diff(p, axis=0), axis=1).sum() if len(p) > 1 else 0
    if L < cfg["min_len"]:
        return None
    return p


def mask_nms(masks, scores, thr, mode="iou"):
    """masks: (N,H,W) bool torch on device, scores (N,). Greedy NMS on mask IoU (or overlap over smaller)."""
    if thr >= 1 or len(masks) <= 1:
        return list(range(len(masks)))
    order = torch.argsort(scores, descending=True)
    f = masks[order].flatten(1).float()
    inter = f @ f.T
    area = f.sum(1)
    if mode == "iom":
        iou = inter / torch.minimum(area[:, None], area[None, :]).clamp(min=1)
    else:
        iou = inter / (area[:, None] + area[None, :] - inter).clamp(min=1)
    keep = []
    sup = torch.zeros(len(order), dtype=torch.bool, device=masks.device)
    iou = iou.cpu().numpy(); supn = sup.cpu().numpy()
    for i in range(len(order)):
        if supn[i]:
            continue
        keep.append(int(order[i]))
        supn |= iou[i] > thr
    return keep


def orient_base_to_tip(polys):
    if not polys:
        return polys
    c = np.mean(np.vstack([p.mean(0, keepdims=True) for p in polys]), 0)
    return [p if np.linalg.norm(p[0] - c) <= np.linalg.norm(p[-1] - c) else p[::-1] for p in polys]


def _mean_nn(a, b):
    d = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))
    return float(d.min(1).mean())


def split_through_centre(polys, ratio, min_len):
    """A mask covering two neighbouring arms gives a U-shaped centreline tip -> disc -> tip. Split a line at its point
    nearest the animal centre (mean of line midpoints) when that point is interior (>= min_len px of arc on both
    sides) and closer to the centre than ratio x the nearer end."""
    if len(polys) < 2:
        return polys
    c = np.mean(np.vstack([p.mean(0, keepdims=True) for p in polys]), 0)
    out = []
    for p in polys:
        if len(p) < 5:
            out.append(p); continue
        d = np.linalg.norm(p - c, axis=1)
        k = int(np.argmin(d))
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        if s[k] >= min_len and s[-1] - s[k] >= min_len and d[k] < ratio * min(d[0], d[-1]):
            out.append(p[k::-1].copy()); out.append(p[k:].copy())
        else:
            out.append(p)
    return out


def short_conf_filter(polys, scores, cfg):
    """Length-dependent confidence: keep a line if score >= conf, or if score >= conf_short and the line is short
    (length < short_rel x median length of the lines that pass conf). polys may contain None (dropped)."""
    L = [np.linalg.norm(np.diff(p, axis=0), axis=1).sum() if p is not None and len(p) > 1 else 0.0 for p in polys]
    ref = [l for p, l, s in zip(polys, L, scores) if p is not None and s >= cfg["conf"]]
    lim = cfg.get("short_rel", 0.6) * (float(np.median(ref)) if ref else 0.0)
    if cfg.get("short_abs", 0) > 0:
        lim = max(lim, cfg["short_abs"])
    return [p for p, l, s in zip(polys, L, scores) if p is not None and (s >= cfg["conf"] or l < lim)]


def finalize(polys, cfg):
    """polys in descending score order -> centreline NMS (drop a line lying along a better one: one-sided mean
    NN distance <= cl_nms px), orient base->tip, drop lines whose base is far from the animal centre."""
    if cfg.get("cl_nms", 0) > 0:
        kept = []
        for p in polys:
            if all(_mean_nn(p, q) > cfg["cl_nms"] for q in kept):
                kept.append(p)
        polys = kept
    if cfg.get("split", 0) > 0:
        polys = split_through_centre(polys, cfg["split"], cfg.get("split_min", 12.0))
    if cfg["orient"]:
        polys = orient_base_to_tip(polys)
    if cfg.get("far_ratio", 0) > 0 and len(polys) >= 3:
        c = np.median(np.stack([p[0] for p in polys]), 0)
        polys = [p if np.linalg.norm(p[0] - c) <= np.linalg.norm(p[-1] - c) else p[::-1] for p in polys]
        d = np.array([np.linalg.norm(p[0] - c) for p in polys])
        lim = cfg["far_ratio"] * np.median(d) + cfg["far_abs"]
        polys = [p for p, di in zip(polys, d) if di <= lim]
    return polys


def vote_fuse(masks, scores, mid, n_members, thr, conf, fmask="avg", floor=0.05, fthr=0.5):
    """Agreement-weighted fusion of masks pooled over ensemble/TTA members (torch, on device).
    Greedy clusters in descending score: a leader absorbs every unassigned mask with IoU > thr; fused score = sum over
    members of the best absorbed score of that member / n_members; keep clusters with fused score >= conf; mask = pixel
    majority of the members' best masks (fmask avg) or the leader's mask (top). Returns (masks, scores), score-sorted."""
    sel = scores >= floor
    masks, scores, mid = masks[sel], scores[sel], mid[sel]
    if len(scores) == 0:
        return masks, scores
    o = torch.argsort(scores, descending=True)
    masks, scores, mid = masks[o], scores[o], mid[o]
    if masks.is_cuda and masks.shape[0] * masks.shape[1] * masks.shape[2] * 4 <= 2 ** 31:
        # pairwise mask IoU as a dense 0/1 product on the GPU (exact: 0/1 inputs are exact even in TF32, fp32
        # accumulation of counts < 2^24; the same numbers as the sparse host product below, which is the fallback)
        f = masks.flatten(1).float()
        inter = (f @ f.T).cpu().numpy(); ar = np.diag(inter).copy()
        del f
    else:
        # pairwise mask IoU as a sparse product on the CPU (exact)
        nz = masks.flatten(1).nonzero().cpu().numpy()
        A = coo_matrix((np.ones(len(nz), np.float32), (nz[:, 0], nz[:, 1])), shape=(len(masks), masks.shape[1] * masks.shape[2])).tocsr()
        inter = (A @ A.T).toarray(); ar = np.asarray(A.sum(1)).ravel()
    iou = inter / np.maximum(ar[:, None] + ar[None] - inter, 1)
    sc = scores.float().cpu().numpy(); md = mid.cpu().numpy()
    used = np.zeros(len(sc), bool)
    out_m, out_s = [], []
    for j in range(len(sc)):
        if used[j]:
            continue
        mem = np.nonzero((~used) & (iou[j] > thr))[0]
        mem = np.union1d(mem, [j]); used[mem] = True
        best = {}
        for k in mem:                           # mem ascending = descending score: first seen is best
            best.setdefault(int(md[k]), int(k))
        s = sum(sc[k] for k in best.values()) / n_members
        if s < conf:
            continue
        if fmask == "avg" and len(best) > 1:
            idx = torch.as_tensor(list(best.values()), device=masks.device)
            out_m.append(masks[idx].float().mean(0) >= fthr)
        else:
            out_m.append(masks[j])
        out_s.append(s)
    if not out_m:
        return masks[:0], scores[:0]
    s = torch.as_tensor(out_s); o = torch.argsort(s, descending=True)
    return torch.stack(out_m)[o.to(masks.device)], s[o]


class Predictor:
    def __init__(self, device="cuda", **config):
        from ultralytics import YOLO
        config = dict(config)
        if config.get("weights"):
            config["weights"] = _resolve(config["weights"])
        if config.get("members"):
            config["members"] = [{**m, "weights": _resolve(m["weights"])} for m in config["members"]]
        if os.environ.get("ARMSEG_MEMFRAC") and torch.cuda.is_available():   # development only: share of the shared GPU
            torch.cuda.set_per_process_memory_fraction(float(os.environ["ARMSEG_MEMFRAC"]))
        self.cfg = {**DEFAULTS, **config}
        if str(device) == "cpu":
            self.cfg["half"] = False
        self.device = device
        patch_mask_decoder(self.cfg["mask_thr"], self.cfg["box_pad"])
        if self.cfg.get("members"):
            # ensemble / TTA: members = [{"weights", "imgsz", "flip": none|h|v|hv|t|th|tv|thv (t = transpose first)}]
            self.models = {}
            for mem in self.cfg["members"]:
                if mem["weights"] not in self.models:
                    self.models[mem["weights"]] = YOLO(mem["weights"]); self.models[mem["weights"]].to(device)
        else:
            self.model = YOLO(self.cfg["weights"])
            self.model.to(device)

    def _member_raw(self, model, imgsz, code, bgr):
        tr = code.startswith("t"); code = code[1:] if tr else code
        fl = {"none": (), "": (), "h": (1,), "v": (0,), "hv": (0, 1)}[code]
        batch = [b.transpose(1, 0, 2) if tr else b for b in bgr]
        batch = [np.ascontiguousarray(np.flip(b, axis=fl)) if fl else np.ascontiguousarray(b) for b in batch]
        res = model.predict(batch, imgsz=imgsz, conf=self.cfg["mconf"], iou=self.cfg["iou"], retina_masks=self.cfg["retina"],
                            quantize=16 if self.cfg["half"] else 32, max_det=self.cfg["max_det"], device=self.device, verbose=False)
        out = []
        for r in res:
            if r.masks is None or len(r.boxes) == 0:
                out.append(None); continue
            m = r.masks.data > 0.5
            if m.shape[-2:] != (512, 512):
                m = torch.nn.functional.interpolate(m[None].float(), size=(512, 512), mode="bilinear")[0] > 0.5
            if fl:
                m = torch.flip(m, dims=tuple(d + 1 for d in fl))
            if tr:
                m = m.transpose(1, 2)
            out.append((m, r.boxes.conf.float()))
        return out

    def _group_raw(self, model, imgsz, codes, bgr):
        """All flips of one (model, imgsz) in one batched call (chunks of cfg chunk images). Returns {code: per-image
        list of (masks, scores) or None}, masks un-flipped to the original frame."""
        def tf(code):
            tr = code.startswith("t"); c = code[1:] if tr else code
            return tr, {"none": (), "": (), "h": (1,), "v": (0,), "hv": (0, 1)}[c]
        batch = []
        for code in codes:
            tr, fl = tf(code)
            for b in bgr:
                b = b.transpose(1, 0, 2) if tr else b
                batch.append(np.ascontiguousarray(np.flip(b, axis=fl)) if fl else np.ascontiguousarray(b))
        res = []
        ch = max(int(self.cfg.get("chunk", 64)), 1)
        for i in range(0, len(batch), ch):
            res += model.predict(batch[i:i + ch], imgsz=imgsz, conf=self.cfg["mconf"], iou=self.cfg["iou"],
                                 retina_masks=self.cfg["retina"], quantize=16 if self.cfg["half"] else 32,
                                 max_det=self.cfg["max_det"], device=self.device, verbose=False)
        out = {}
        for ci, code in enumerate(codes):
            tr, fl = tf(code)
            lst = []
            for r in res[ci * len(bgr):(ci + 1) * len(bgr)]:
                if r.masks is None or len(r.boxes) == 0:
                    lst.append(None); continue
                m = r.masks.data > 0.5
                if m.shape[-2:] != (512, 512):
                    m = torch.nn.functional.interpolate(m[None].float(), size=(512, 512), mode="bilinear")[0] > 0.5
                if fl:
                    m = torch.flip(m, dims=tuple(d + 1 for d in fl))
                if tr:
                    m = m.transpose(1, 2)
                lst.append((m, r.boxes.conf.float()))
            out[code] = lst
        return out

    def _all_member_raw(self, bgr):
        """Per member (in config order) the per-image raw results."""
        mems = self.cfg["members"]
        if not self.cfg.get("group_members", True):
            return [self._member_raw(self.models[m["weights"]], m["imgsz"], m.get("flip", "none"), bgr) for m in mems]
        groups = {}
        for m in mems:
            groups.setdefault((m["weights"], m["imgsz"]), []).append(m.get("flip", "none"))
        got = {g: self._group_raw(self.models[g[0]], g[1], codes, bgr) for g, codes in groups.items()}
        return [got[(m["weights"], m["imgsz"])][m.get("flip", "none")] for m in mems]

    def predict_members(self, images):
        bgr = [np.ascontiguousarray(im[:, :, ::-1]) for im in images]
        pooled = [[] for _ in images]
        for mi, raw in enumerate(self._all_member_raw(bgr)):
            mem = self.cfg["members"][mi]
            for k, r in enumerate(raw):
                if r is not None:
                    m_, s_ = (r[0].cpu(), r[1].cpu()) if self.cfg.get("fuse_cpu") else r   # fuse on the host: bounds GPU memory
                    pooled[k].append((m_, s_, torch.full_like(s_, mi, dtype=torch.long)))
        out = []
        cfg = self.cfg
        for lst in pooled:
            if not lst:
                out.append([]); continue
            m, s = vote_fuse(torch.cat([x[0] for x in lst]), torch.cat([x[1] for x in lst]), torch.cat([x[2] for x in lst]),
                             len(cfg["members"]), cfg["mask_nms"], cfg["conf"], cfg["fmask"], cfg["mconf"],
                             cfg.get("fmask_thr", 0.5))
            mk = m.cpu().numpy()
            polys = [p for p in (centreline(x, cfg) for x in mk) if p is not None]
            out.append(finalize(polys, cfg))
        return out

    def _raw1(self, bgr):
        res = self.model.predict(bgr, imgsz=self.cfg["imgsz"], conf=self.cfg["conf"], iou=self.cfg["iou"],
                                 retina_masks=self.cfg["retina"], quantize=16 if self.cfg["half"] else 32, max_det=self.cfg["max_det"],
                                 device=self.device, verbose=False)
        out = []
        for r in res:
            if r.masks is None or len(r.boxes) == 0:
                out.append((None, None)); continue
            m = r.masks.data > 0.5
            if m.shape[-2:] != (512, 512):
                m = torch.nn.functional.interpolate(m[None].float(), size=(512, 512), mode="bilinear")[0] > 0.5
            out.append((m, r.boxes.conf))
        return out

    def raw(self, images):
        """Return per image (masks bool torch (N,512,512) on device, scores torch (N,)).
        tta: 0 none, 1 + horizontal flip, 2 + horizontal and vertical flips (masks un-flipped and pooled; mask NMS merges)."""
        bgr = [np.ascontiguousarray(im[:, :, ::-1]) for im in images]
        out = self._raw1(bgr)
        flips = [(-1,), (-2,), (-2, -1)][: {0: 0, 1: 1, 2: 3}[int(self.cfg.get("tta", 0))]]
        for fl in flips:
            ax = {-1: 1, -2: 0}
            fimgs = [np.ascontiguousarray(np.flip(b, axis=tuple(ax[a] for a in fl))) for b in bgr]
            for k, (m, s) in enumerate(self._raw1(fimgs)):
                if m is None:
                    continue
                m = torch.flip(m, dims=fl)
                m0, s0 = out[k]
                out[k] = (m, s) if m0 is None else (torch.cat([m0, m]), torch.cat([s0, s]))
        return out

    def post(self, masks, scores, cfg=None):
        cfg = cfg or self.cfg
        if masks is None:
            return []
        sel = scores >= cfg["conf"]
        masks, scores = masks[sel], scores[sel]
        keep = mask_nms(masks, scores, cfg["mask_nms"], cfg["nms_mode"])
        mk = masks[keep].cpu().numpy()
        polys = [p for p in (centreline(m, cfg) for m in mk) if p is not None]
        return finalize(polys, cfg)

    def predict(self, images):
        if self.cfg.get("members"):
            return self.predict_members(images)
        return [self.post(m, s) for m, s in self.raw(images)]
