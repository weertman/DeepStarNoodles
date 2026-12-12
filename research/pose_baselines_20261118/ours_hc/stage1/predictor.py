"""Stage-1 decoder of our published pipeline in the common Predictor interface.

Published Hydra (hydra.pt) + published GRU tracer (tracer.pt), unchanged weights; new decoding:
wide candidate tracing -> learned rescoring + learned pair NMS -> learned end-point correction
(see stage1/s1dec/decode.py and stage1/REPORT.md).

config: models (folder with hydra.pt, tracer.pt), core (path to core_snapshot), amp (False),
        thr (0.65), dup (0.4), use_rescore (True), use_endfix (True), wide (True)
"""
import sys
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
BASE = Path("$CAMPAIGN")

class Predictor:
    def __init__(self, device, models="$DSN_REPO/MODELS", core=str(BASE / "core_snapshot"),
                 amp=False, thr=0.65, dup=0.4, use_rescore=True, use_endfix=True, wide=True):
        sys.path.insert(0, str(Path(core).resolve())); sys.path.insert(0, str(HERE))
        from deepstarnoodles.hydra import HydraPredictor, HydraInferConfig
        from deepstarnoodles.noodle_tracer import load_noodle_tracer_checkpoint, resolve_invalid_seed_threshold, trace_arms_noodle_batch
        from s1dec.decode import Stage1Decoder
        self.trace = trace_arms_noodle_batch
        self.hydra = HydraPredictor(Path(models) / "hydra.pt", HydraInferConfig(device=device, amp=amp))
        self.tracer, params, _, _ = load_noodle_tracer_checkpoint(str(Path(models) / "tracer.pt"), device=device)
        self.dec = Stage1Decoder(thr=thr, dup=dup, use_rescore=use_rescore, use_endfix=use_endfix, wide=wide)
        self.params = self.dec.tracer_params(resolve_invalid_seed_threshold(params))

    @torch.no_grad()
    def predict(self, images):
        x = self.hydra.preprocess_batch(list(images)).to(self.hydra.device)
        raw, _ = self.hydra.predict_tensor_batch(x)
        arms = self.dec.post(self.trace(raw, x, self.tracer, self.params), raw)
        return [[np.asarray(a["polyline"], float) for a in A] for A in arms]
