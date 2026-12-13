"""Our pipeline with 8-view test-time augmentation, in the common Predictor interface.

config: models, core, views (default 8), merge_px (3.0), vote (5), amp (False)
"""
import sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ours_tta import VIEWS, fwd_img, inv_pts, fuse

class Predictor:
    def __init__(self, device, models="MODELS", core="core_snapshot", views=8, merge_px=3.0, vote=5, amp=False):
        sys.path.insert(0, str(Path(core).resolve()))
        from deepstarnoodles.hydra import HydraPredictor, HydraInferConfig
        from deepstarnoodles.noodle_tracer import load_noodle_tracer_checkpoint, resolve_invalid_seed_threshold, trace_arms_noodle_batch
        self.trace = trace_arms_noodle_batch
        self.hydra = HydraPredictor(Path(models) / "hydra.pt", HydraInferConfig(device=device, amp=amp))
        self.tracer, params, _, _ = load_noodle_tracer_checkpoint(str(Path(models) / "tracer.pt"), device=device)
        self.params = resolve_invalid_seed_threshold(params)
        self.views = VIEWS[:views]; self.merge, self.vote = merge_px, vote

    @torch.no_grad()
    def predict(self, images):
        batch = [fwd_img(im, v) for im in images for v in self.views]
        x = self.hydra.preprocess_batch(batch).to(self.hydra.device)
        raw, _ = self.hydra.predict_tensor_batch(x)
        res = self.trace(raw, x, self.tracer, self.params); n = len(self.views)
        out = []
        for k in range(len(images)):
            per_view = [[inv_pts(a["polyline"], v) for a in res[k * n + vi]] for vi, v in enumerate(self.views)]
            out.append(fuse(per_view, list(range(n)), self.merge, self.vote))
        return out
