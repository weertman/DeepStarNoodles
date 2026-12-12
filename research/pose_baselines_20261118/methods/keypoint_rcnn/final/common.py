"""Shared pieces for the Keypoint R-CNN arm baseline: label encoding, augmentation, model, post-processing.

Task encoding: every annotated arm is one instance of class "arm" with a box (bbox of the arm centreline,
padded) and K keypoints spaced evenly by arc length from base (k=0) to tip (k=K-1).
"""
import json, math
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision
from torchvision.models.detection import keypointrcnn_resnet50_fpn, KeypointRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.rpn import RPNHead
from torchvision.models.detection.keypoint_rcnn import KeypointRCNNPredictor, KeypointRCNNHeads

S = 512


def resample(poly, k):
    """K points evenly spaced by arc length along a polyline (base->tip)."""
    p = np.asarray(poly, np.float64).reshape(-1, 2)
    if len(p) == 1:
        return np.repeat(p, k, 0)
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    if s[-1] < 1e-6:
        return np.repeat(p[:1], k, 0)
    t = np.linspace(0, s[-1], k)
    return np.stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])], 1)


def chaikin(p, n=2):
    p = np.asarray(p, np.float64)
    for _ in range(n):
        if len(p) < 3:
            break
        q = p[:-1] * 0.75 + p[1:] * 0.25
        r = p[:-1] * 0.25 + p[1:] * 0.75
        mid = np.empty((2 * len(q), 2)); mid[0::2] = q; mid[1::2] = r
        p = np.concatenate([p[:1], mid, p[-1:]])
    return p


def load_rows(root, split):
    return [json.loads(l) for l in open(Path(root) / f"{split}.jsonl")]


def arms_to_target(arms_kp, pad, vis=None):
    """arms_kp: list of K x 2 arrays (512 px). Returns boxes, keypoints (N,K,3)."""
    boxes, kps = [], []
    for i, a in enumerate(arms_kp):
        v = np.ones(len(a)) if vis is None else vis[i]
        if v.sum() < 2:
            continue
        pts = a[v > 0]
        x0, y0 = pts.min(0) - pad; x1, y1 = pts.max(0) + pad
        x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, S), min(y1, S)
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        boxes.append([x0, y0, x1, y1])
        kps.append(np.concatenate([a, v[:, None] * 1.0], 1))
    K = arms_kp[0].shape[0] if arms_kp else 1
    return (np.asarray(boxes, np.float32).reshape(-1, 4), np.asarray(kps, np.float32).reshape(-1, K, 3))


class ArmDataset(torch.utils.data.Dataset):
    def __init__(self, root, rows, K, train, pad=8.0, rot_deg=180.0, rot_p=0.7, mask_ignore=False,
                 smooth=True, color=True, scale_jit=0.15, photo=1, zoom_p=0.0, zoom_lo=0.4):
        self.root, self.rows, self.K, self.train, self.pad = Path(root), rows, K, train, pad
        self.rot_deg, self.rot_p, self.mask_ignore, self.color, self.scale_jit = rot_deg, rot_p, mask_ignore, color, scale_jit
        self.photo = photo
        self.zoom_p, self.zoom_lo = zoom_p, zoom_lo   # round 7: zoom-out (small stars at the frame edge are missed)
        self.arms = [[resample(chaikin(a) if smooth else a, K) for a in r["arms_raw"]] for r in rows]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = cv2.cvtColor(cv2.imread(str(self.root / r["image"])), cv2.COLOR_BGR2RGB)
        arms = [a.copy() for a in self.arms[i]]
        if self.train and self.mask_ignore and r.get("ignore"):
            fill = tuple(int(c) for c in img.reshape(-1, 3).mean(0))
            for poly in r["ignore"]:
                cv2.fillPoly(img, [np.asarray(poly, np.int32).reshape(-1, 2)], fill)
        vis = None
        if self.train:
            # flips (identity keypoint permutation: base->tip order is unchanged)
            if np.random.rand() < 0.5:
                img = img[:, ::-1]; arms = [np.stack([S - a[:, 0], a[:, 1]], 1) for a in arms]
            if np.random.rand() < 0.5:
                img = img[::-1]; arms = [np.stack([a[:, 0], S - a[:, 1]], 1) for a in arms]
            img = np.ascontiguousarray(img)
            ang = np.random.uniform(-self.rot_deg, self.rot_deg) if np.random.rand() < self.rot_p else 0.0
            sc = np.exp(np.random.uniform(-self.scale_jit, self.scale_jit)) if self.scale_jit > 0 else 1.0
            shift = np.zeros(2)
            if self.zoom_p > 0 and np.random.rand() < self.zoom_p:   # zoom out + random shift (star off-centre)
                sc = np.random.uniform(self.zoom_lo, 0.85); shift = np.random.uniform(-1, 1, 2) * (1 - sc) * S / 2
            if ang != 0.0 or sc != 1.0:
                M = cv2.getRotationMatrix2D((S / 2, S / 2), ang, sc); M[:, 2] += shift
                img = cv2.warpAffine(img, M, (S, S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                     borderValue=tuple(int(c) for c in img.reshape(-1, 3).mean(0)))
                arms = [a @ M[:, :2].T + M[:, 2] for a in arms]
            vis = [((a[:, 0] >= 0) & (a[:, 0] < S) & (a[:, 1] >= 0) & (a[:, 1] < S)).astype(np.float64) for a in arms]
            if self.color:
                f = img.astype(np.float32)
                f = f * np.random.uniform(0.75, 1.25) + np.random.uniform(-20, 20)
                f = f * np.random.uniform(0.9, 1.1, size=3)[None, None]
                if self.photo >= 2:   # round 2: low-contrast / blurry footage (starseg, starseg_lab are the weak families)
                    if np.random.rand() < 0.3:   # contrast towards the mean
                        f = f.mean() + (f - f.mean()) * np.random.uniform(0.4, 1.0)
                    if np.random.rand() < 0.3:   # gamma
                        f = 255.0 * (np.clip(f, 0, 255) / 255.0) ** np.random.uniform(0.6, 1.6)
                    if np.random.rand() < 0.2:   # grey
                        f = np.repeat(f.mean(2, keepdims=True), 3, 2)
                    if np.random.rand() < 0.25:  # blur
                        f = cv2.GaussianBlur(f, (0, 0), np.random.uniform(0.5, 2.0))
                    if np.random.rand() < 0.25:  # sensor noise
                        f = f + np.random.normal(0, np.random.uniform(2, 8), f.shape).astype(np.float32)
                img = np.clip(f, 0, 255).astype(np.uint8)
        boxes, kps = arms_to_target(arms, self.pad, vis)
        t = {"boxes": torch.from_numpy(boxes), "labels": torch.ones(len(boxes), dtype=torch.int64),
             "keypoints": torch.from_numpy(kps)}
        return torch.from_numpy(img).permute(2, 0, 1).float().div(255), t


def collate(b):
    return tuple(zip(*b))


def build_model(K, min_size=512, max_size=None, anchor_sizes=(16, 32, 64, 128, 256),
                aspect_ratios=(0.25, 0.5, 1.0, 2.0, 4.0), det_per_img=100, box_nms=0.7, score_thresh=0.05,
                rpn_post_train=2000, rpn_post_test=1000, box_batch=512, pretrained=True, kp_res=56, kp_roi=14, backbone="resnet50", **_):
    max_size = max_size or min_size
    w = KeypointRCNN_ResNet50_FPN_Weights.COCO_V1 if pretrained else None
    m = keypointrcnn_resnet50_fpn(weights=w, weights_backbone=None, min_size=min_size, max_size=max_size,
                                  box_detections_per_img=det_per_img, box_nms_thresh=box_nms,
                                  box_score_thresh=score_thresh, rpn_post_nms_top_n_train=rpn_post_train,
                                  rpn_post_nms_top_n_test=rpn_post_test, box_batch_size_per_image=box_batch)
    ag = AnchorGenerator(tuple((s,) for s in anchor_sizes), (tuple(aspect_ratios),) * len(anchor_sizes))
    if backbone != "resnet50":   # round 5: deeper torchvision ResNet body (ImageNet weights); FPN, RPN and heads keep
        # the COCO keypoint weights (the FPN input channels C2-C5 are the same for ResNet-50/101/152)
        from torchvision.models.detection.backbone_utils import _resnet_fpn_extractor
        from torchvision.ops.misc import FrozenBatchNorm2d
        body = torchvision.models.get_model(backbone, weights="DEFAULT" if pretrained else None, norm_layer=FrozenBatchNorm2d)
        m.backbone.body = _resnet_fpn_extractor(body, 3).body
    m.rpn.anchor_generator = ag
    na = ag.num_anchors_per_location()[0]
    if na != 3:
        old = m.rpn.head
        new = RPNHead(256, na)
        new.conv.load_state_dict(old.conv.state_dict())   # keep the pretrained shared conv
        m.rpn.head = new
    m.roi_heads.keypoint_predictor = KeypointRCNNPredictor(512, K)
    if kp_res != 56:   # predictor upsamples 14->28 (deconv) ->56 (x2 interp); allow a larger heatmap
        m.roi_heads.keypoint_predictor.up_scale = kp_res // 28
    if kp_roi != 14:   # finer keypoint RoIAlign grid (heatmap = 4 x kp_roi); head convs are size-agnostic
        from torchvision.ops import MultiScaleRoIAlign
        m.roi_heads.keypoint_roi_pool = MultiScaleRoIAlign(["0", "1", "2", "3"], kp_roi, 2)
    return m


def raw_detections(model, images, device, amp=True):
    """images: list of uint8 HxWx3. Returns list of dicts with numpy boxes/scores/keypoints/kp_scores."""
    x = [torch.from_numpy(np.ascontiguousarray(im)).to(device).permute(2, 0, 1).float().div(255) for im in images]
    with torch.inference_mode(), torch.autocast("cuda", enabled=amp and device.startswith("cuda")):
        out = model(x)
    res = [{k: v.float().cpu().numpy() for k, v in o.items()} for o in out]
    if KP_DECODE["on"] and KP_DECODE["gamma"]:
        res = [rescore(d, KP_DECODE["gamma"]) for d in res]
    return res


def polyline_dist(a, b):
    """Symmetric mean nearest-neighbour distance between two densely resampled polylines."""
    d = np.linalg.norm(a[:, None] - b[None], axis=2)
    return 0.5 * (d.min(1).mean() + d.min(0).mean())


def dense(p, step=2.0):
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1); L = seg.sum()
    n = max(2, int(math.ceil(L / step)) + 1)
    return resample(p, n)


def center_filter(polys, outward=True, base_rel=0.0):
    """Round 3: central-star consistency (uses predictions only).  Centre = median predicted base (>= 3 arms).
    outward: drop arms whose tip is closer to the centre than their base (reversed / neighbour arms);
    base_rel > 0: drop arms whose base is farther than base_rel x median predicted arm length from the centre."""
    if len(polys) < 3 or not (outward or base_rel):
        return polys
    c = np.median([p[0] for p in polys], 0)
    Lm = np.median([np.linalg.norm(np.diff(p, axis=0), axis=1).sum() for p in polys])
    out = []
    for p in polys:
        db = np.linalg.norm(p[0] - c)
        if outward and np.linalg.norm(p[-1] - c) < db:
            continue
        if base_rel and db > base_rel * Lm:
            continue
        out.append(p)
    return out


def _mean_dist_matrix(A, B, n=24):
    """Symmetric mean NN distance between every polyline of A (Na, K, 2) and of B (Nb, K, 2), each resampled to n
    points by arc length (same metric as code/nms_sweep.py)."""
    PA = np.stack([resample(k, n) for k in A]).astype(np.float32); PB_ = np.stack([resample(k, n) for k in B]).astype(np.float32)
    d = np.linalg.norm(PA[:, None, :, None] - PB_[None, :, None, :], axis=-1)      # Na, Nb, n, n
    return 0.5 * (d.min(3).mean(2) + d.min(2).mean(2))


def postprocess_vote(det, score_thr=0.8, poly_nms=9.0, vote=9.0, vote_floor=0.6, vote_pw=1.0):
    """Round 8: polyline NMS + polyline voting (keypoint analogue of box voting).  Candidates above score_thr are
    kept greedily by score unless within poly_nms px (mean symmetric NN distance, 24-point resampling) of a kept
    arm; each kept arm is then replaced by the score^pw-weighted keypoint-wise mean of itself and every candidate
    with score >= vote_floor whose nearest kept arm it is, within vote px.  Chosen on val (code/vote_sweep.py)."""
    s = det["scores"]; cand = np.where(s >= min(score_thr, vote_floor))[0]
    if len(cand) == 0 or s[cand].max() < score_thr:
        return []
    cand = cand[np.argsort(-s[cand])]; sc = s[cand]; kp = det["keypoints"][cand][..., :2].astype(np.float64)
    D = pairwise_poly_dist(kp, 24)   # same metric as _mean_dist_matrix, torch.cdist (GPU when available)
    sel = []
    for i in range(int((sc >= score_thr).sum())):
        if not any(D[i, j] < poly_nms for j in sel):
            sel.append(i)
    if vote <= 0:
        return [kp[i] for i in sel]
    Ds = D[:, sel]; near = Ds.argmin(1); dmin = Ds.min(1)
    out = []
    for a, i in enumerate(sel):
        mem = np.union1d(np.where((near == a) & (dmin < vote) & (sc >= vote_floor))[0], [i])
        w = sc[mem] ** vote_pw
        out.append((kp[mem] * w[:, None, None]).sum(0) / w.sum())
    return out


def postprocess(det, score_thr=0.5, box_nms=0.7, poly_nms=6.0, min_len=0.0, smooth=0, outward=False, base_rel=0.0,
                vote=0.0, vote_floor=0.6, vote_pw=1.0):
    """det: raw detections of one image. Returns list of K x 2 polylines.  vote > 0: postprocess_vote (round 8;
    box NMS, smoothing and min_len are not applied on that path)."""
    if vote > 0:
        return center_filter(postprocess_vote(det, score_thr, poly_nms, vote, vote_floor, vote_pw), outward, base_rel)
    s = det["scores"]; keep = np.where(s >= score_thr)[0]
    if len(keep) == 0:
        return []
    if box_nms < 1.0:
        k2 = torchvision.ops.nms(torch.from_numpy(det["boxes"][keep]), torch.from_numpy(s[keep]), box_nms).numpy()
        keep = keep[k2]
    keep = keep[np.argsort(-s[keep])]
    polys = [det["keypoints"][i][:, :2].astype(np.float64) for i in keep]
    if smooth:
        polys = [chaikin(p, smooth) for p in polys]
    out, dens = [], []
    for p in polys:
        dp = dense(p)
        if min_len > 0 and np.linalg.norm(np.diff(p, axis=0), axis=1).sum() < min_len:
            continue
        if poly_nms > 0 and any(polyline_dist(dp, q) < poly_nms for q in dens):
            continue
        out.append(p); dens.append(dp)
    return center_filter(out, outward, base_rel)


def _flip_det(d, hf, vf, tr=0):
    """Map detections of a view back to the original frame (undo the flips, then the transpose)."""
    d = {k: v.copy() for k, v in d.items()}
    if hf:
        d["keypoints"][..., 0] = S - d["keypoints"][..., 0]
        d["boxes"][:, [0, 2]] = S - d["boxes"][:, [2, 0]]
    if vf:
        d["keypoints"][..., 1] = S - d["keypoints"][..., 1]
        d["boxes"][:, [1, 3]] = S - d["boxes"][:, [3, 1]]
    if tr:
        d["keypoints"][..., [0, 1]] = d["keypoints"][..., [1, 0]]
        d["boxes"] = d["boxes"][:, [1, 0, 3, 2]]
    return d


def view_image(im, hf, vf, tr=0):
    """Round 7: view = optional transpose (x <-> y), then vertical / horizontal flip.  8 views = the dihedral group D4."""
    x = im.transpose(1, 0, 2) if tr else im
    x = x[::-1] if vf else x
    return np.ascontiguousarray(x[:, ::-1] if hf else x)


def unview_xy(xy, hf, vf, tr=0):
    """Inverse of view_image for a (..., 2) torch/numpy array of x, y (in place on a copy)."""
    xy = xy.clone() if hasattr(xy, "clone") else xy.copy()
    if hf: xy[..., 0] = S - xy[..., 0]
    if vf: xy[..., 1] = S - xy[..., 1]
    if tr: xy = xy[..., [1, 0]]
    return xy


def view_list(n):
    return [tuple(v) + (0,) * (3 - len(v)) for v in VIEWS[n]]


def pairwise_poly_dist(kps, n=24, device=None):
    """Symmetric mean NN distance between every pair of keypoint polylines, each resampled to n points by arc length.
    torch.cdist on the flattened point sets (GPU if available), chunked over rows."""
    P = torch.from_numpy(np.stack([resample(k, n) for k in kps]).astype(np.float32))      # N, n, 2
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    P = P.to(dev); N = len(P); flat = P.reshape(-1, 2); D = torch.empty(N, N, device=dev)
    for a in range(0, N, 128):
        d = torch.cdist(P[a:a + 128].reshape(-1, 2), flat).reshape(-1, n, N, n)            # b, n, N, n
        D[a:a + 128] = 0.5 * (d.min(3).values.mean(1) + d.min(1).values.mean(2))
    return D.cpu().numpy()


def fuse_views(dets, fuse_dist=10.0, min_score=0.3, count_pow=1.0):
    """Fuse detections of one image from several flipped views (already mapped back).  Greedy by score:
    a cluster takes every unassigned detection from another view within fuse_dist (symmetric mean NN, px),
    at most one per view; keypoints = score-weighted mean (base->tip order is flip-invariant);
    score = sum of member scores / number of views (a detection seen in one view only is down-weighted)."""
    nv = len(dets)
    allk, alls, allv = [], [], []
    for v, d in enumerate(dets):
        keep = d["scores"] >= min_score
        allk += list(d["keypoints"][keep]); alls += list(d["scores"][keep]); allv += [v] * int(keep.sum())
    if not allk:
        K = dets[0]["keypoints"].shape[1] if dets[0]["keypoints"].ndim == 3 else 1
        return {"boxes": np.zeros((0, 4), np.float32), "scores": np.zeros(0, np.float32),
                "keypoints": np.zeros((0, K, 3), np.float32), "keypoints_scores": np.zeros((0, K), np.float32)}
    allk = np.stack(allk); alls = np.asarray(alls); allv = np.asarray(allv)
    order = np.argsort(-alls)
    D = pairwise_poly_dist(allk[..., :2])
    used = np.zeros(len(allk), bool); ok, os_ = [], []
    rank = np.empty(len(order), int); rank[order] = np.arange(len(order))
    for i in order:
        if used[i]:
            continue
        used[i] = True; mem = [i]
        c = np.where(~used & (D[i] < fuse_dist) & (allv != allv[i]))[0]
        if len(c):
            c = c[np.argsort(rank[c])]
            _, first = np.unique(allv[c], return_index=True)    # best-scored candidate of each other view
            mem += list(c[first]); used[c[first]] = True
        w = alls[mem][:, None, None]
        ok.append((allk[mem] * w).sum(0) / w.sum()); os_.append(alls[mem].mean() * (len(mem) / nv) ** count_pow)   # count_pow 1 = sum / nv (round 8 option)
    kp = np.stack(ok).astype(np.float32); sc = np.asarray(os_, np.float32)
    xy = kp[..., :2]; boxes = np.concatenate([xy.min(1) - 8, xy.max(1) + 8], 1).clip(0, S)
    o = np.argsort(-sc)
    return {"boxes": boxes[o], "scores": sc[o], "keypoints": kp[o], "keypoints_scores": kp[o][..., 2]}


VIEWS = {1: [(0, 0)], 2: [(0, 0), (1, 0)], 4: [(0, 0), (1, 0), (0, 1), (1, 1)],
         8: [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1)]}


def raw_detections_tta(model, images, device, n_views=4, fuse_dist=10.0, amp=True, return_views=False):
    """Flip TTA.  model may be a list (round-3 ensemble): every view of every model is fused together."""
    if isinstance(model, (list, tuple)):
        per_view = [pv for m in model for pv in raw_detections_tta(m, images, device, n_views, fuse_dist, amp, True)]
        if return_views:
            return per_view
        return [fuse_views([pv[i] for pv in per_view], fuse_dist) for i in range(len(images))]
    per_view = []
    for hf, vf, tr in view_list(n_views):
        ims = [view_image(im, hf, vf, tr) for im in images]
        per_view.append([_flip_det(d, hf, vf, tr) for d in raw_detections(model, ims, device, amp)])
    if return_views:
        return per_view
    if n_views == 1:
        return per_view[0]
    return [fuse_views([pv[i] for pv in per_view], fuse_dist) for i in range(len(images))]


# ---------------------------------------------------------------------------------------------------------
# Keypoint decoding (round 2).  torchvision decodes each keypoint by an independent argmax of a bicubic-
# upsampled heatmap in a per-ROI Python loop: slow, and in crowded stars a keypoint can jump to a crossing
# neighbour arm (zig-zags seen on val).  Replacement, vectorised over ROIs:
#   * candidates: top-M local maxima (3x3) of each keypoint's 56x56 logit map, quadratic sub-bin refinement;
#   * decode: Viterbi over the K keypoints (state = previous and current candidate) minimising
#       sum_k -log softmax(heatmap_k)[cand]  +  beta * sum_k ||p_{k+1} - 2 p_k + p_{k-1}||^2 / h^2,
#     h = arc-length spacing of the argmax path.  beta = 0 is the plain argmax (with sub-bin refinement).
# This is post-processing of the standard model's heatmaps (curve fitting); training is unchanged.
import torchvision.models.detection.roi_heads as _rh   # noqa: E402

KP_DECODE = {"M": 6, "beta": 0.0, "gamma": 0.0, "stash": None, "on": False, "expand": (0.0, 0.0)}


def expand_boxes(b):
    """Test-time enlargement of the keypoint-head RoIs (round 3): each side padded by a + r * max(w, h).
    Round-3 finding: ~11 % of decoded base/tip keypoints of e02 sit < 3 px from the RoI edge, i.e. the box head's
    box truncates the arm and the heatmap cannot reach the true end.  Applied identically to the RoIAlign input
    and to the heatmap -> image mapping.  Training is unchanged (the head saw proposals with IoU >= 0.5)."""
    a, r = KP_DECODE["expand"]
    if not (a or r) or len(b) == 0:
        return b
    wh = (b[:, 2:] - b[:, :2]); p = (a + r * wh.max(1).values)[:, None]
    return torch.cat([b[:, :2] - p, b[:, 2:] + p], 1)


class _ExpandPool(torch.nn.Module):
    def __init__(self, pool, ar=(0.0, 0.0)):
        super().__init__(); self.pool = pool; self.ar = tuple(ar)

    def forward(self, features, boxes, image_shapes):
        KP_DECODE["expand"] = self.ar   # per model (round 5): the keypoint inference / loss of this forward use it
        if not self.training or KP_DECODE.get("expand_train"):
            boxes = [expand_boxes(b) for b in boxes]
        return self.pool(features, boxes, image_shapes)


_kp_loss_orig = None


def _kp_loss_expanded(keypoint_logits, proposals, gt_keypoints, keypoint_matched_idxs):
    return _kp_loss_orig(keypoint_logits, [expand_boxes(b) for b in proposals], gt_keypoints, keypoint_matched_idxs)


def set_kp_box_expand(model, a=0.0, r=0.0, train=False):
    """train=True: also enlarge the positive proposals of the keypoint head in training (RoIAlign input and the
    heatmap targets), so arm ends outside a tight proposal stay valid targets instead of being dropped."""
    global _kp_loss_orig
    KP_DECODE["expand"] = (float(a), float(r)); KP_DECODE["expand_train"] = bool(train)
    if train and _kp_loss_orig is None:
        _kp_loss_orig = _rh.keypointrcnn_loss; _rh.keypointrcnn_loss = _kp_loss_expanded
    if not isinstance(model.roi_heads.keypoint_roi_pool, _ExpandPool):
        model.roi_heads.keypoint_roi_pool = _ExpandPool(model.roi_heads.keypoint_roi_pool)
    model.roi_heads.keypoint_roi_pool.ar = (float(a), float(r))
    # BUG fixed in round 5: a wrapper created after model.eval() stayed in training mode, so at test time the pool
    # was NOT enlarged while the heatmap -> image mapping was (keypoints pushed outwards).  Invalidated r3_expand and
    # e06's first post_eval.  The wrapper now follows the model's mode.
    model.roi_heads.keypoint_roi_pool.train(model.training)
LP_REF = -4.5   # reference mean log-prob of a decoded keypoint path (rescoring centre)


def heatmap_candidates(x, M=6):
    """x: (N, K, H, W) logits -> uv (N, K, M, 2) continuous heatmap coords, logp (N, K, M), logit (N, K, M)."""
    N, K, H, W = x.shape
    x = x.float()
    logp = x.reshape(N, K, -1).log_softmax(-1).reshape(N, K, H, W)
    mx = torch.nn.functional.max_pool2d(x.reshape(N * K, 1, H, W), 3, 1, 1).reshape(N, K, H, W)
    peak = torch.where(x >= mx, x, torch.full_like(x, -1e9))
    val, idx = peak.reshape(N, K, -1).topk(M, dim=-1)
    u = (idx % W); v = idx // W
    def at(du, dv):
        uu = (u + du).clamp(0, W - 1); vv = (v + dv).clamp(0, H - 1)
        return x.reshape(N, K, -1).gather(-1, vv * W + uu)
    c = at(0, 0); l, r, t, b = at(-1, 0), at(1, 0), at(0, -1), at(0, 1)
    dx = 0.5 * (l - r) / (l - 2 * c + r - 1e-6).clamp(max=-1e-6); dy = 0.5 * (t - b) / (t - 2 * c + b - 1e-6).clamp(max=-1e-6)
    dx = dx.clamp(-0.5, 0.5); dy = dy.clamp(-0.5, 0.5)
    uv = torch.stack([u.float() + 0.5 + dx, v.float() + 0.5 + dy], -1)
    lp = logp.reshape(N, K, -1).gather(-1, idx)
    lp = torch.where(val > -1e8, lp, torch.full_like(lp, -1e4))      # fewer than M maxima: dead candidates
    return uv, lp, val


def viterbi_decode(xy, logp, beta):
    """xy (N, K, M, 2) image coords, logp (N, K, M).  Returns chosen indices (N, K) (torch, any device)."""
    N, K, M, _ = xy.shape
    if beta <= 0 or K < 3 or N == 0:
        return torch.zeros(N, K, dtype=torch.long, device=xy.device)
    p0 = xy[:, :, 0]
    h = (p0[:, 1:] - p0[:, :-1]).norm(dim=-1).sum(1) / (K - 1)
    h2 = h.clamp(min=3.0).pow(2)[:, None, None, None]
    U = -logp
    cost = U[:, 0, :, None] + U[:, 1, None, :]                        # (N, a=prev, b=cur)
    back = []
    for k in range(2, K):
        a, b_, c = xy[:, k - 2], xy[:, k - 1], xy[:, k]
        sd = a[:, :, None, None] - 2 * b_[:, None, :, None] + c[:, None, None, :]   # N, a, b, c, 2
        tot = cost[..., None] + beta * sd.pow(2).sum(-1) / h2         # N, a, b, c
        best, arg = tot.min(1)                                         # over a -> N, b, c
        cost = best + U[:, k, None, :]
        back.append(arg)
    flat = cost.reshape(N, -1).argmin(1)
    b_i, c_i = flat // M, flat % M
    path = [c_i, b_i]
    for arg in reversed(back):
        a_i = arg[torch.arange(N, device=xy.device), path[-1], path[-2]]
        path.append(a_i)
    return torch.stack(path[::-1], 1)


def _kp_inference(x, boxes):
    M, beta = KP_DECODE["M"], KP_DECODE["beta"]
    probs, scores = [], []
    for xx, bb in zip(x.split([len(b) for b in boxes], 0), boxes):
        N, K, H, W = xx.shape
        if N == 0:
            probs.append(xx.new_zeros(0, K, 3)); scores.append(xx.new_zeros(0, K))
            if KP_DECODE["stash"] is not None:
                KP_DECODE["stash"].append({"xy": torch.zeros(0, K, KP_DECODE["M"], 2, dtype=torch.half),
                                           "logp": torch.zeros(0, K, KP_DECODE["M"], dtype=torch.half)})
            continue
        uv, lp, val = heatmap_candidates(xx, M)
        bb = expand_boxes(bb)
        wh = (bb[:, 2:] - bb[:, :2]).clamp(min=1)
        xy = bb[:, None, None, :2] + uv * (wh[:, None, None] / torch.tensor([W, H], device=xx.device, dtype=torch.float32))
        sel = viterbi_decode(xy, lp, beta)
        g = sel[..., None, None].expand(N, K, 1, 2)
        pk = xy.gather(2, g)[:, :, 0]
        sc = lp.gather(2, sel[..., None])[:, :, 0]          # keypoint score = log-softmax prob of the chosen peak
        probs.append(torch.cat([pk, torch.ones_like(pk[..., :1])], -1)); scores.append(sc)
        if KP_DECODE["stash"] is not None:
            KP_DECODE["stash"].append({"xy": xy.half().cpu(), "logp": lp.half().cpu()})
    return probs, scores


def rescore(det, gamma):
    """Detection score x exp(gamma * (mean keypoint log-prob of the decoded path - LP_REF)): the path likelihood
    predicts whether an arm is well localised (val AUC 0.77 vs 0.66 for the box score, e02)."""
    if gamma and len(det["scores"]):
        det["scores"] = (det["scores"] * np.exp(gamma * (det["keypoints_scores"].mean(1) - LP_REF))).astype(np.float32)
    return det


def install_kp_decoder(M=6, beta=0.0, stash=False, gamma=0.0):
    KP_DECODE.update(M=M, beta=beta, gamma=gamma, stash=[] if stash else None, on=True)
    _rh.keypointrcnn_inference = _kp_inference


def load_resume(model, path, K, log=print):
    """Round 8: load a checkpoint for fine-tuning; if its K differs, the keypoint deconv channels are interpolated
    linearly in arc length (keypoint k sits at k/(K-1) of the arm), everything else is loaded unchanged."""
    sd = torch.load(path, map_location="cpu", weights_only=False)["model"]
    kw = "roi_heads.keypoint_predictor.kps_score_lowres.weight"; kb = kw[:-6] + "bias"
    K0 = sd[kw].shape[1]
    if K0 != K:
        t = torch.linspace(0, K0 - 1, K); lo = t.floor().long().clamp(max=K0 - 2); f = t - lo
        sd[kw] = sd[kw][:, lo] * (1 - f)[None, :, None, None] + sd[kw][:, lo + 1] * f[None, :, None, None]
        sd[kb] = sd[kb][lo] * (1 - f) + sd[kb][lo + 1] * f
        log(f"resume: keypoint predictor interpolated K {K0} -> {K}")
    model.load_state_dict(sd)
