"""Stage-1 decoding chain for the published Hydra + GRU tracer (no retraining).

  1. Tracer overrides (WIDE): suppress_duplicates=False, tip_threshold=0.1, invalid_seed_threshold=1.01
     -> every tip peak >= 0.1 is walked and kept as a candidate (stock tracer code).
  2. Rescore (lens "rescore"): per-arm score = mean of two HistGB classifiers (8 px / 4 px labels) on 38
     features (tracer scalars, Hydra maps sampled along the polyline, crop context); greedy NMS in score
     order with a learned pair-duplicate HistGB; keep score >= thr (0.65) and p_dup <= dup (0.4).
  3. EndFix (lens "bases"): four HistGB regressors move base and tip along the arm and laterally.
All fitted parts were fitted on train1000 only; thr/dup were chosen on val.

    dec = Stage1Decoder()
    params = dec.tracer_params(published_params)
    arms_batch = trace_arms_noodle_batch(raw, x, tracer, params)
    arms_batch = dec.post(arms_batch, raw)        # raw: (B,18,H,W) Hydra logits (GPU or CPU)
"""
from dataclasses import replace
import numpy as np, torch
from threadpoolctl import threadpool_limits
from . import rescore, endfix, gather

WIDE = dict(suppress_duplicates=False, tip_threshold=0.1, invalid_seed_threshold=1.01)

class Stage1Decoder:
    def __init__(self, thr=0.65, dup=0.4, use_rescore=True, use_endfix=True, endfix_blend=20.0, wide=True):
        self.R = rescore.Rescorer(thr=thr, dup=dup) if use_rescore else None
        self.F = endfix.EndFix.load(blend=endfix_blend, limit_threads=False) if use_endfix else None
        self.wide = wide

    def tracer_params(self, params):
        return replace(params, **WIDE) if self.wide else params

    def post(self, arms_batch, raw):
        """arms_batch: list (per crop) of tracer arm dicts; raw: (B,18,H,W) logits tensor."""
        with threadpool_limits(1):           # tiny sklearn batches: OpenMP start-up costs more than the trees
            if self.R is not None:
                # one batched gather of exactly the pixels the features read (no full-map device->host copy)
                maps = gather.sparse_maps_batch(raw if torch.is_tensor(raw) else torch.as_tensor(raw), arms_batch)
                arms_batch = self.R(arms_batch, maps)
            if self.F is not None:
                arms_batch = self.F.batch(raw if torch.is_tensor(raw) else torch.as_tensor(raw), arms_batch)
        return arms_batch
