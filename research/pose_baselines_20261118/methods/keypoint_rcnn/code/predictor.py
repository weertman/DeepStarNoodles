"""Common-interface predictor for the Keypoint R-CNN arm baseline.

config: {"ckpt": ".../last.pt" or a list of checkpoints (ensemble), "score_thr": 0.8, "box_nms": 0.7, "poly_nms": 11.0, "smooth": 0, "amp": true,
         "tta_views": 1, "fuse_dist": 10, "kp_beta": 3.0, "kp_M": 6, "kp_gamma": 0.0, "roi_score_thresh": 0.3,
         "vote": 9, "vote_floor": 0.6, "vote_pw": 1, "max_chunk": 8}   (vote > 0: polyline voting, round 8;
         max_chunk: crops per network forward, round 9, so batch 32 fits in memory)
kp_beta > 0: Viterbi keypoint decoding of the heatmaps (common.install_kp_decoder); 0 = per-keypoint argmax.
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import set_kp_box_expand, build_model, raw_detections_tta, postprocess, install_kp_decoder  # noqa: E402


class Predictor:
    def __init__(self, device, ckpt, score_thr=0.5, box_nms=0.7, poly_nms=6.0, smooth=0, amp=True, tta_views=1,
                 fuse_dist=10.0, kp_beta=0.0, kp_M=6, kp_gamma=0.0, roi_score_thresh=0.3, mem_frac=None, kp_expand=None, outward=False, base_rel=0.0,
                 vote=0.0, vote_floor=0.6, vote_pw=1.0, max_chunk=8, **_):
        if mem_frac and str(device).startswith("cuda"):   # shared-GPU cap during development only
            torch.cuda.set_per_process_memory_fraction(float(mem_frac))
        ckpts = ckpt if isinstance(ckpt, (list, tuple)) else [ckpt]   # a list = ensemble (all views of all models fused)
        self.models = []
        for c in ckpts:
            ck = torch.load(c, map_location="cpu", weights_only=False)
            cfg = dict(ck["cfg"], pretrained=False)
            m = build_model(**cfg); m.load_state_dict(ck["model"]); m.to(device).eval()
            ke = kp_expand
            if ke is None:   # default: the expansion the run was trained with (none for e02-e05)
                ke = [float(v) for v in cfg.get("kp_expand", "").split(",")] if cfg.get("kp_expand") else (0.0, 0.0)
            set_kp_box_expand(m, *ke)   # (a, r): keypoint RoI side pad a + r * max(w, h); (0, 0) = off
            m.roi_heads.score_thresh = min(roi_score_thresh, score_thr)
            self.models.append(m)
        install_kp_decoder(M=kp_M, beta=kp_beta, gamma=kp_gamma)
        # same ROI score floor as the val dumps (dump_cands.py); with TTA, fused score = mean over views
        self.device, self.amp, self.tta = device, amp, (tta_views, fuse_dist)
        self.max_chunk = int(max_chunk) if max_chunk else 0   # round 9: network forward in chunks of <= max_chunk crops (memory)
        self.pp = dict(score_thr=score_thr, box_nms=box_nms, poly_nms=poly_nms, smooth=smooth, outward=outward, base_rel=base_rel,
                       vote=vote, vote_floor=vote_floor, vote_pw=vote_pw)

    def predict(self, images):
        m = self.models if len(self.models) > 1 else self.models[0]
        n = self.max_chunk or len(images)
        raw = []
        for i in range(0, len(images), n):
            raw += raw_detections_tta(m, images[i:i + n], self.device, self.tta[0], self.tta[1], self.amp)
        return [[p.astype(np.float32) for p in postprocess(d, **self.pp)] for d in raw]
