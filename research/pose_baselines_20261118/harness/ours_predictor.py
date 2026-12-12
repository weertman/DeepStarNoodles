"""Our published pipeline (reference implementation of the code repository) in the common Predictor interface.

config: models (folder with hydra.pt, tracer.pt), core (path to CORE), amp (bool, default False)
"""
import sys
from pathlib import Path
import numpy as np, torch

class Predictor:
    def __init__(self, device, models="MODELS", core="core_snapshot", amp=False):
        sys.path.insert(0, str(Path(core).resolve()))
        from deepstarnoodles.hydra import HydraPredictor, HydraInferConfig
        from deepstarnoodles.noodle_tracer import load_noodle_tracer_checkpoint, resolve_invalid_seed_threshold, trace_arms_noodle_batch
        self.trace = trace_arms_noodle_batch
        self.hydra = HydraPredictor(Path(models) / "hydra.pt", HydraInferConfig(device=device, amp=amp))
        self.tracer, params, _, _ = load_noodle_tracer_checkpoint(str(Path(models) / "tracer.pt"), device=device)
        self.params = resolve_invalid_seed_threshold(params)

    @torch.no_grad()
    def predict(self, images):
        x = self.hydra.preprocess_batch(list(images)).to(self.hydra.device)
        raw, _ = self.hydra.predict_tensor_batch(x)
        return [[np.asarray(a["polyline"], float) for a in arms] for arms in self.trace(raw, x, self.tracer, self.params)]
