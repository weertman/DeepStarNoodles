"""Learned tracer heads on the frozen published GRU tracer: end-point refinement and arm quality.

EndHead(end): input = the end's local-frame patch (18 Hydra logits standardized with the tracer's dense
normalization + RGB, 24x24 at 2 px, rows along t into the arm, cols lateral), the GRU hidden state at that end
(h_last for the base = where the walker stopped, h_first for the tip = first step at the seed) and the 12 EndFix
scalars -> (s, n) offset of the annotated end in the local frame (EndFix convention; applied with endfix.move_end).
QualHead: input = stage-1 fast features (38, standardized) + h_first/h_last/h_mean + 11 state-prob stats +
CNN codes of both end patches -> two logits (min scorer cost <= 8 px, <= 4 px; non-unique labels as stage 1).
"""
import json, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

from pathlib import Path as _P
NORM = json.load(open(str(_P(__file__).resolve().parent) + "/"
                      "noodle_tracer_published_normalization.json"))
_m = NORM.get("mean") or NORM.get("dense_mean"); _s = NORM.get("std") or NORM.get("dense_std")
MEAN = torch.tensor(list(_m) + [0.485, 0.456, 0.406]).view(1, 21, 1, 1)
STD = torch.tensor(list(_s) + [0.229, 0.224, 0.225]).view(1, 21, 1, 1).clamp_min(1e-3)


def norm_patch(p):
    """p: (N,21,24,24) half/float tensor on device -> standardized float (logits clipped to +-30 first)."""
    p = p.float(); p = torch.cat([p[:, :18].clamp(-30, 30), p[:, 18:]], 1)
    return ((p - MEAN.to(p.device)) / STD.to(p.device)).clamp(-8, 8)


class PatchCNN(nn.Module):
    def __init__(self, cin=21, out=128):
        super().__init__()
        c = lambda i, o, s: nn.Sequential(nn.Conv2d(i, o, 3, s, 1), nn.GroupNorm(8, o), nn.SiLU())
        self.net = nn.Sequential(c(cin, 32, 1), c(32, 64, 2), c(64, 64, 1), c(64, 96, 2), c(96, 128, 2))   # 24->12->6->3
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(128 * 9, out), nn.SiLU())
    def forward(self, p): return self.fc(self.net(norm_patch(p)))


class EndHead(nn.Module):
    def __init__(self, n_scalar=12, use_hidden=True, use_patch=True, hid=128):
        super().__init__()
        self.use_hidden, self.use_patch = use_hidden, use_patch
        self.cnn = PatchCNN() if use_patch else None
        d = (128 if use_patch else 0) + (hid if use_hidden else 0) + n_scalar
        self.mlp = nn.Sequential(nn.Linear(d, 256), nn.SiLU(), nn.Dropout(0.1), nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, 2))
        self.register_buffer("sc_mu", torch.zeros(n_scalar)); self.register_buffer("sc_sd", torch.ones(n_scalar))
    def forward(self, patch, h, sc):
        z = [((sc - self.sc_mu) / self.sc_sd).clamp(-6, 6)]
        if self.use_hidden: z.append(h.float())
        if self.use_patch: z.append(self.cnn(patch))
        return self.mlp(torch.cat(z, 1))


class QualHead(nn.Module):
    def __init__(self, n_feat, n_pst=11, hid=128, use_hidden=True, use_patch=True, n_out=2):
        super().__init__()
        self.use_hidden, self.use_patch = use_hidden, use_patch
        self.cnn_b = PatchCNN(out=64) if use_patch else None
        self.cnn_t = PatchCNN(out=64) if use_patch else None
        d = n_feat + n_pst + (3 * hid if use_hidden else 0) + (128 if use_patch else 0)
        self.mlp = nn.Sequential(nn.Linear(d, 384), nn.SiLU(), nn.Dropout(0.2), nn.Linear(384, 192), nn.SiLU(), nn.Dropout(0.1),
                                 nn.Linear(192, n_out))
        self.register_buffer("x_mu", torch.zeros(n_feat)); self.register_buffer("x_sd", torch.ones(n_feat))
    def forward(self, x, pst, h, pb, pt):
        z = [((x - self.x_mu) / self.x_sd).clamp(-6, 6), pst]
        if self.use_hidden: z.append(h.float().flatten(1))
        if self.use_patch: z += [self.cnn_b(pb), self.cnn_t(pt)]
        return self.mlp(torch.cat(z, 1))


def robust_stats(X):
    X = np.nan_to_num(X, nan=0, posinf=99, neginf=-99)
    mu = np.median(X, 0); sd = np.percentile(X, 84, 0) - np.percentile(X, 16, 0)
    return mu.astype(np.float32), np.maximum(sd / 2, 1e-3).astype(np.float32)
