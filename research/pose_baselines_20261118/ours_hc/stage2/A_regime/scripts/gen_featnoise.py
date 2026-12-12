#!/usr/bin/env python3
"""A_regime: refreshed generation (published pixel augmentation) where Hydra (hydra.pt) runs with FEATURE noise:
channel dropout (Dropout2d, env FEAT_DROP) and multiplicative gaussian noise (env FEAT_NOISE) on the FPN features before
the heads. Purpose: train-crop maps with model-side (feature) errors closer to val's generalization errors.
Per-image strength U(0,1) x the env values when FEAT_MIX=1. Same CLI as stage2/scripts/generate_refreshed_tracer_cache.py."""
import os, sys
from pathlib import Path
import torch
S2S = Path("$CAMPAIGN/ours_hc/stage2/scripts")
sys.path.insert(0, str(S2S))
import generate_refreshed_tracer_cache as G  # noqa: E402

P = float(os.environ.get("FEAT_DROP", "0.1")); S = float(os.environ.get("FEAT_NOISE", "0.0")); MIX = os.environ.get("FEAT_MIX") == "1"
_load0 = G.load_frozen_model
gen = torch.Generator(device="cuda"); gen.manual_seed(int(os.environ.get("FEAT_SEED", "20261120")))


def hook(module, inputs, out):
    f = out
    B = f.shape[0]
    u = torch.rand((B, 1, 1, 1), device=f.device, generator=gen) if MIX else torch.ones((B, 1, 1, 1), device=f.device)
    if P > 0:
        p = (P * u).clamp(max=0.9)
        keep = (torch.rand((B, f.shape[1], 1, 1), device=f.device, generator=gen) >= p).to(f.dtype)
        f = f * keep / (1 - p)
    if S > 0:
        f = f * (1 + S * u * torch.randn(f.shape, device=f.device, generator=gen, dtype=f.dtype))
    return f


def load(checkpoint_path, device):
    m = _load0(checkpoint_path, device)
    m.fpn.register_forward_hook(hook)
    return m


G.load_frozen_model = load
if __name__ == "__main__":
    G.main()
