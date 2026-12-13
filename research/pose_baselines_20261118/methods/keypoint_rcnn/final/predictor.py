"""Frozen common-interface predictor for the Keypoint R-CNN arm baseline (torchvision 0.22.1).

Each arm is one Keypoint R-CNN instance: a box plus K = 12 keypoints along the arm, base to tip.
Model: ResNeXt-101 32x8d body + COCO keypoint FPN / RPN / heads (new 5-ratio RPN head, new K-keypoint predictor);
the frozen weights are a uniform weight average ("soup") of e10 and its two fine-tunes e12 and e13.

predict(images) does everything after image decoding:
  1. 4 flip views (identity, h-flip, v-flip, both) per crop; the network runs in chunks of <= max_chunk crops.
  2. keypoint heatmaps decoded jointly per arm by a Viterbi path over the top kp_M peaks per keypoint (kp_beta).
  3. detections of the 4 views mapped back and fused (same arm if mean keypoint distance <= fuse_dist px; fused
     score = mean over views).
  4. score threshold, polyline NMS (poly_nms px), polyline voting (each kept arm = score-weighted mean of its
     near-duplicates within vote px whose score >= vote_floor * its own).
Returns per crop a list of 12 x 2 float32 polylines (512-px coordinates, base -> tip).

config.json keys: ckpt, score_thr, box_nms, poly_nms, smooth, tta_views, fuse_dist, kp_beta, kp_M, roi_score_thresh,
outward, base_rel, vote, vote_floor, vote_pw, max_chunk, amp (default true), mem_frac (null = no cap; only a
shared-GPU development cap). A relative ckpt is resolved against this file's folder.
"""
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import set_kp_box_expand, build_model, raw_detections_tta, postprocess, install_kp_decoder  # noqa: E402


class Predictor:
    def __init__(self, device, ckpt, score_thr=0.825, box_nms=1.0, poly_nms=8.0, smooth=0, amp=True, tta_views=4,
                 fuse_dist=6.0, kp_beta=3.0, kp_M=6, kp_gamma=0.0, roi_score_thresh=0.3, mem_frac=None, kp_expand=None,
                 outward=False, base_rel=0.0, vote=9.0, vote_floor=0.6, vote_pw=1.0, max_chunk=8, **_):
        device = str(device)
        if mem_frac and device.startswith("cuda"):   # shared-GPU cap (development only); null for timing
            torch.cuda.set_per_process_memory_fraction(float(mem_frac))
        ckpts = ckpt if isinstance(ckpt, (list, tuple)) else [ckpt]
        self.models = []
        for c in ckpts:
            p = Path(c)
            if not p.is_absolute():
                p = HERE / p
            ck = torch.load(p, map_location="cpu", weights_only=False)
            cfg = dict(ck["cfg"], pretrained=False)   # no downloads: every weight comes from the checkpoint
            m = build_model(**cfg)
            m.load_state_dict(ck["model"])
            m.to(device).eval()
            ke = kp_expand
            if ke is None:   # the keypoint-RoI expansion the model was trained with ("0,0.1")
                ke = [float(v) for v in cfg.get("kp_expand", "").split(",")] if cfg.get("kp_expand") else (0.0, 0.0)
            set_kp_box_expand(m, *ke)
            m.roi_heads.score_thresh = min(roi_score_thresh, score_thr)
            self.models.append(m)
        install_kp_decoder(M=kp_M, beta=kp_beta, gamma=kp_gamma)
        self.device, self.amp, self.tta = device, amp, (tta_views, fuse_dist)
        self.max_chunk = int(max_chunk) if max_chunk else 0
        self.pp = dict(score_thr=score_thr, box_nms=box_nms, poly_nms=poly_nms, smooth=smooth, outward=outward,
                       base_rel=base_rel, vote=vote, vote_floor=vote_floor, vote_pw=vote_pw)

    def predict(self, images):
        m = self.models if len(self.models) > 1 else self.models[0]
        n = self.max_chunk or len(images)
        raw = []
        for i in range(0, len(images), n):
            raw += raw_detections_tta(m, images[i:i + n], self.device, self.tta[0], self.tta[1], self.amp)
        return [[p.astype(np.float32) for p in postprocess(d, **self.pp)] for d in raw]
