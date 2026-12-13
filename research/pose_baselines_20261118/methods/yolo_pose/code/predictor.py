"""Common-interface predictor for the YOLO26-pose arm baseline.

Each detected object is one arm; its K keypoints (base -> tip) are the polyline.
Config keys:
  weights     path to best.pt
  imgsz       inference size (default 640)
  conf        object score threshold (default 0.25)
  iou         NMS IoU when the NMS head is used (default 0.7)
  max_det     max arms per crop (default 60)
  end2end     True: NMS-free one-to-one head; False: one-to-many head + NMS (ultralytics' predict default)
  half        fp16 inference (default True)
  dedup_px    drop an arm whose symmetric mean Chamfer to a higher-scoring kept arm is below this (0 = off)
  kpt_conf    trim trailing keypoints whose confidence is below this (0 = off)
  smooth      0 = straight segments between keypoints; >0 = Chaikin corner-cutting iterations
  tta         1 (off), 2 (+ left-right flip), 4 (all flips), 8 (all dihedral views incl. transpose),
              16 (+ 45-deg rotations and their mirror images), 'f4r4' (4 flips + 4 rotations by 45+k*90 deg); see postproc.VIEWS
  merge_px    TTA: Chamfer radius for clustering the same arm across views (default 6)
  pad         grey (114) border in px added around the crop before inference; imgsz grows with it so the
              pixel scale stays imgsz/512 (default 0); pad_mode 'constant' (grey) or a numpy pad mode ('reflect')
  kp          TTA: fused keypoints = 'mean' (score-weighted), 'median' or 'top' (best member)
  min_raw     TTA: per-view score floor before fusion (default 0.01); `conf` then applies to the fused score
  rel_k, rel_b per-crop relative score s / mean(top rel_k scores)^rel_b before `conf` (rel_b 0 = off; postproc.rel_scores)
"""
import sys
from pathlib import Path
import numpy as np
import torch
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from postproc import postprocess, VIEWS, view_image, unview_points, fuse_views  # noqa: E402


class Predictor:
    def __init__(self, device="cuda", weights=None, imgsz=640, conf=0.25, iou=0.7, max_det=60, end2end=True,
                 half=True, raw_conf=None, tta=1, merge_px=6.0, min_raw=0.01, kp='mean', pad=0, pad_mode='constant', **post):
        self.model = YOLO(weights)
        self.pad, self.pad_mode = int(pad), pad_mode
        self.tta, self.merge_px, self.min_raw, self.kp = (int(tta) if str(tta).isdigit() else tta), float(merge_px), float(min_raw), kp
        if self.tta != 1:
            raw_conf = min(min_raw, conf) if raw_conf is None else raw_conf
        self.device = device
        self.kw = dict(imgsz=imgsz, conf=raw_conf if raw_conf is not None else conf, iou=iou, max_det=max(max_det, 60),
                       half=half, device=device, verbose=False,
                       nms=False if end2end else None)  # ultralytics: nms=False -> one-to-one head, None -> one-to-many + NMS
        self.post = dict(conf=conf, max_det=max_det, **post)
        self.predict([np.zeros((512, 512, 3), np.uint8)])  # warm-up / fuse

    @torch.inference_mode()
    def raw(self, images):
        kw, p = self.kw, self.pad
        if images and images[0].shape[0] != 512:
            p = 0  # rotated views already sit in a grey canvas
        if p:  # grey border around the crop (same pixel scale; keypoints shifted back below)
            images = [np.pad(im, ((p, p), (p, p), (0, 0)), constant_values=114) if self.pad_mode == 'constant'
                      else np.pad(im, ((p, p), (p, p), (0, 0)), mode=self.pad_mode) for im in images]
        if images and images[0].shape[0] != 512:  # padded / rotated canvas: keep the 512-crop pixel scale
            kw = dict(kw, imgsz=int(np.ceil(images[0].shape[0] * kw["imgsz"] / 512 / 32 - 1e-6)) * 32)
        res = self.model.predict([im[..., ::-1] for im in images], **kw)  # ultralytics expects BGR arrays
        out = []
        for r in res:
            sc = r.boxes.conf.float().cpu().numpy() if r.boxes is not None else np.zeros(0)
            if r.keypoints is not None and len(sc):
                xy = r.keypoints.xy.float().cpu().numpy()
                kc = r.keypoints.conf.float().cpu().numpy() if r.keypoints.conf is not None else None
                if p:
                    xy = xy - p
            else:
                xy, kc = np.zeros((0, 1, 2)), None
            out.append((sc, xy, kc))
        return out

    def raw_views(self, images, views):
        """Per image: list over views of (scores, keypoints in original-crop coordinates)."""
        out = [[] for _ in images]
        for v in views:
            for i, (sc, xy, _) in enumerate(self.raw([view_image(im, v) for im in images])):
                out[i].append((sc, unview_points(xy, v, images[i].shape[0]) if len(sc) else xy))
        return out

    def predict(self, images):
        if self.tta != 1:
            return [postprocess(*fuse_views(pv, self.merge_px, self.min_raw, self.kp), **self.post)
                    for pv in self.raw_views(images, VIEWS[self.tta])]
        return [postprocess(sc, xy, kc, **self.post) for sc, xy, kc in self.raw(images)]
