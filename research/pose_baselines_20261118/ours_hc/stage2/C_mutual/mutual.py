"""Mutually aware noodle tracer (C_mutual, stage 2).

The walker's dense input patch gets one extra channel: a rasterised mask of arms already traced by OTHER walkers in
the same crop. The extra input channel of the first dense-stem conv starts at zero, so a converted published tracer
reproduces the published behaviour exactly.

Mask semantics (training == inference):
  training : mask of walker i = union of the GT arms of the crop except walker i's own matched arm (false seeds see
             all GT arms); arms dropped per crop with p_drop, and the whole mask emptied with p_empty.
  inference: two passes. Pass 1 = trace with an empty mask, then the stage-1 selection (rescore + pair NMS).
             Pass 2 = retrace every seed with mask = union of the pass-1 SELECTED arms whose seed lies > R px from
             this walker's seed (so the walker's own arm, and its near-duplicates, are not in its mask).
"""
from __future__ import annotations

import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CORE = Path("$CAMPAIGN/core_snapshot")
if str(CORE) not in sys.path:
    sys.path.insert(0, str(CORE))
import deepstarnoodles.noodle_tracer as nt  # noqa: E402
from deepstarnoodles.noodle_tracer import NoodleTraceParams, NoodleTracer, TraceState, extract_centered_patches  # noqa: E402


class _MaskConv(nn.Module):
    """First dense-stem conv plus a separate zero-initialised conv on the mask channel (same kernel/stride/padding);
    output = conv(x) + mask_conv(mask). The mask patches are set by the owner before each forward_step."""

    def __init__(self, conv: nn.Conv2d):
        super().__init__()
        self.conv = conv
        self.mask_conv = nn.Conv2d(1, conv.out_channels, conv.kernel_size, stride=conv.stride, padding=conv.padding,
                                   bias=False)
        nn.init.zeros_(self.mask_conv.weight)
        self.mask = None   # (N,1,P,P) or None (= zeros)

    def forward(self, x):
        y = self.conv(x)
        m = self.mask
        if m is None:
            return y
        if m.shape[0] != x.shape[0]:
            raise ValueError("mask patches do not match the walker batch")
        return y + self.mask_conv(m.to(x.dtype))


def make_mutual(model: NoodleTracer) -> NoodleTracer:
    """Convert a NoodleTracer in place (adds the mask channel, zero-initialised)."""
    if getattr(model, "mutual", False):
        return model
    if model.context_mode != "single":
        raise ValueError("mutual tracer supports context_mode single only")
    first = model.dense_stem[0]
    model.dense_stem[0] = _MaskConv(first).to(first.weight.device)
    model.mutual = True
    return model


def set_mask(model, mask_patches):
    if getattr(model, "mutual", False):
        model.dense_stem[0].mask = mask_patches


def save_checkpoint(path, model, *, trace_params, metadata, training_state=None):
    cfg = model.checkpoint_config(); cfg["mutual"] = bool(getattr(model, "mutual", False))
    payload = {"schema": 2, "model": model.state_dict(), "model_config": cfg, "trace_params": asdict(trace_params),
               "metadata": metadata}
    if training_state is not None:
        payload["training_state"] = training_state
    torch.save(payload, path)


def load_checkpoint(path, *, device="cpu", mutual=True):
    """Load a published or mutual tracer checkpoint; returns (model, params, metadata, training_state).
    A published checkpoint is converted (zero mask weights) when mutual=True."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = dict(ck["model_config"]); is_mutual = bool(cfg.pop("mutual", False))
    cfg.setdefault("context_mode", "single"); cfg.setdefault("context_dilation", 2)
    model = NoodleTracer(**cfg)
    if is_mutual:
        make_mutual(model)
    model.load_state_dict(ck["model"])
    if mutual and not is_mutual:
        make_mutual(model)
    model.to(device).eval()
    tc = dict(ck["trace_params"]); tc.setdefault("context_mode", "single"); tc.setdefault("context_dilation", 2)
    return model, NoodleTraceParams(**tc), dict(ck.get("metadata", {})), ck.get("training_state")


# --------------------------------------------------------------------------------------------- rasterisation
def _dense_points(poly: np.ndarray, spacing: float = 0.5) -> np.ndarray:
    p = np.asarray(poly, np.float32).reshape(-1, 2)
    if len(p) < 2:
        return p
    seg = np.diff(p, axis=0); L = np.linalg.norm(seg, axis=1)
    out = [p[:1]]
    for a, s, l in zip(p[:-1], seg, L):
        n = max(int(np.ceil(l / spacing)), 1)
        t = (np.arange(1, n + 1, dtype=np.float32) / n)[:, None]
        out.append(a + t * s)
    return np.concatenate(out)


def rasterize_arms(polys, height: int, width: int, device, width_px: int = 5) -> torch.Tensor:
    """(A, H, W) float16 masks: a ~width_px-wide band along each polyline, soft edges."""
    A = len(polys)
    M = torch.zeros((A, height * width), device=device)
    if A == 0:
        return M.view(0, height, width).half()
    for a, p in enumerate(polys):
        q = _dense_points(p)
        if not len(q):
            continue
        q = torch.as_tensor(np.rint(q), device=device).long()
        q[:, 0].clamp_(0, width - 1); q[:, 1].clamp_(0, height - 1)
        M[a, q[:, 1] * width + q[:, 0]] = 1.0
    M = M.view(A, 1, height, width)
    M = F.max_pool2d(M, width_px, stride=1, padding=width_px // 2)
    M = F.avg_pool2d(M, 3, stride=1, padding=1)
    return M[:, 0].half()


def walker_masks(arm_masks: torch.Tensor, include: torch.Tensor) -> torch.Tensor:
    """arm_masks (A,H,W), include (N,A) bool -> (N,H,W) float16 union masks."""
    N = include.shape[0]; H, W = arm_masks.shape[-2:]
    if arm_masks.shape[0] == 0 or N == 0:
        return arm_masks.new_zeros((N, H, W))
    out = include.to(arm_masks.dtype) @ arm_masks.reshape(arm_masks.shape[0], -1)
    return out.clamp_(max=1.0).view(N, H, W)


def _patches(masks, positions, walker_idx, patch):
    sel = masks.index_select(0, walker_idx.long())[:, None].float()
    return extract_centered_patches(sel, positions, torch.arange(len(walker_idx), device=positions.device), patch)


from mutual_trace import trace_batch  # noqa: E402,F401
