# Copyright (c) 2026 Weertman
# SPDX-License-Identifier: MIT
"""Fused arm network: one trunk, Hydra's 18 dense maps, and arm curves from a mid-arm anchor heatmap.

trunk -> lite FPN (stride 4 and 8) -> Hydra's 18 dense maps + an arm-anchor heatmap
-> proposals (48 anchor-heatmap peaks + 16 tip-heatmap peaks)
-> an initial cubic B-spline per proposal (10 control points)
-> two refinement steps (1-D convolutions along the curve + attention across the proposals of a crop)
-> one more refiner-style block whose token gives a keep score.

Two released configurations (``README.md``, "Arm models"):

* ``h9``: DINOv3 ConvNeXt-Base stages (initialised from the published ``hydra.pt`` backbone), 1x1 adapters, and the
  YOLO26s SPPF + C2PSA + PAN neck; input resized to 640 inside the network.
* ``d4``: the YOLO26s backbone + PAN neck (layers 0-22), distilled from ``h9``; input resized to 640.

The YOLO26s layers are built from the ``yolo26s-pose.yaml`` architecture shipped with Ultralytics, so inference needs
no YOLO weight file: every weight comes from the fused checkpoint.

Coordinates are crop pixels of the 512 x 512 model input; pixel i has its centre at coordinate i. ``sample`` maps them
to ``grid_sample(align_corners=False)`` coordinates, so maps of any resolution are read consistently.
Dense outputs follow Hydra's contract: ``raw[:, 0:10]`` = support, centreline, dx, dy, progress, mouth, madreporite,
anus, arm base, arm tip (logits; tanh for dx/dy, sigmoid otherwise); ``raw[:, 10:18]`` = 8-D arm embedding (linear).
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from deepstarnoodles.paths import DEFAULT_DINOV3_REPO

S = 512
NCTRL = 10
YOLO_ARCH = "yolo26s-pose.yaml"
YOLO_NECK_FIRST, YOLO_NECK_END = 9, 23
CONVNEXT_SIZES = {"hyb_b": "base"}


# ---------------------------------------------------------------- spline and geometry helpers
def bspline_basis(T: int, M: int = NCTRL, deg: int = 3) -> np.ndarray:
    """Clamped uniform B-spline basis (T x M) at T equally spaced parameters in [0, 1]."""
    n_int = M - deg - 1
    knots = np.r_[np.zeros(deg + 1), np.arange(1, n_int + 1) / (n_int + 1), np.ones(deg + 1)]
    t = np.linspace(0, 1, T)
    t[-1] = 1 - 1e-9
    Bm = np.zeros((T, len(knots) - 1))
    for i in range(len(knots) - 1):
        Bm[:, i] = (knots[i] <= t) & (t < knots[i + 1])
    for d in range(1, deg + 1):
        Bn = np.zeros((T, len(knots) - 1 - d))
        for i in range(len(knots) - 1 - d):
            a = knots[i + d] - knots[i]
            b = knots[i + d + 1] - knots[i + 1]
            left = (t - knots[i]) / a * Bm[:, i] if a > 0 else 0
            right = (knots[i + d + 1] - t) / b * Bm[:, i + 1] if b > 0 else 0
            Bn[:, i] = left + right
        Bm = Bn
    return Bm.astype(np.float32)


def sample(fmap: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
    """Bilinear read of ``fmap`` (N,C,H,W) at crop-pixel points ``pts`` (N,K,P,2) -> (N,K,P,C)."""
    N, K, P, _ = pts.shape
    g = (2 * pts + 1) / S - 1
    out = F.grid_sample(
        fmap,
        g.reshape(N, K * P, 1, 2).to(fmap.dtype),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )
    return out.reshape(N, -1, K, P).permute(0, 2, 3, 1)


def topk_peaks(heat_logit: torch.Tensor, K: int) -> tuple[torch.Tensor, torch.Tensor]:
    """3x3 max-pool NMS on a (N,H,W) heat map; returns peak pixels (N,K,2) and logits (N,K)."""
    h = heat_logit
    Gw = h.shape[-1]
    cell = S / Gw
    keep = F.max_pool2d(h[:, None], 3, 1, 1)[:, 0] == h
    hh = torch.where(keep, h, torch.full_like(h, -1e4)).flatten(1)
    v, idx = hh.topk(K, 1)
    y = (idx // Gw).float()
    x = (idx % Gw).float()
    return torch.stack([(x + 0.5) * cell - 0.5, (y + 0.5) * cell - 0.5], -1), v


def gn(c: int) -> nn.GroupNorm:
    for g in (32, 16, 8, 4, 2, 1):
        if c % g == 0:
            return nn.GroupNorm(g, c)
    raise ValueError(c)


def cbr(i: int, o: int, k: int = 3) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(i, o, k, 1, k // 2, bias=False), gn(o), nn.SiLU(inplace=True))


def _yolo26s_layers() -> nn.Sequential:
    """YOLO26s(-pose) layers 0-22 (backbone + PAN neck), randomly initialised from the Ultralytics architecture file."""
    from ultralytics.nn.tasks import PoseModel

    return PoseModel(YOLO_ARCH, nc=1, verbose=False).float().model[:YOLO_NECK_END]


def _run_yolo_layers(layers, y: dict | list, start: int, xx: torch.Tensor) -> dict | list:
    """Ultralytics' layer routing: a layer reads the previous output (f == -1) or the outputs it names in ``f``."""
    for j, layer in zip(range(start, start + len(layers)), layers):
        if layer.f != -1:
            xx = y[layer.f] if isinstance(layer.f, int) else [xx if k == -1 else y[k] for k in layer.f]
        xx = layer(xx)
        if isinstance(y, list):
            y.append(xx)
        else:
            y[j] = xx
    return y


# ---------------------------------------------------------------- trunks
class YoloTrunk(nn.Module):
    """YOLO26s backbone + PAN neck (layers 0-22), head removed. Input resized to ``insize`` (no normalisation)."""

    def __init__(self, insize: int = 640):
        super().__init__()
        self.layers = _yolo26s_layers()
        self.insize = int(insize)
        with torch.no_grad():
            o = self.forward(torch.zeros(1, 3, S, S))
        self.dims = tuple(t.shape[1] for t in o)

    def forward(self, x: torch.Tensor):
        if x.shape[-1] != self.insize:
            x = F.interpolate(x, size=(self.insize, self.insize), mode="bilinear", align_corners=False)
        y = _run_yolo_layers(self.layers, [], 0, x)
        return y[2], y[16], y[19], y[22]


class HybridTrunk(nn.Module):
    """DINOv3 ConvNeXt stages 0-3 (strides 4/8/16/32) -> 1x1 Conv-BN-SiLU adapters to the YOLO26s widths
    (128 @ s4, 256 @ s8, 256 @ s16, 512 @ s32) -> YOLO26s SPPF + C2PSA + PAN (layers 9-22). Returns the s4 adapter
    output and PAN P3/P4/P5, i.e. exactly what ``YoloTrunk`` returns. Input normalised with ImageNet statistics."""

    def __init__(self, size: str = "base", insize: int = 640, drop_path: float = 0.0, dinov3_repo: Path | str = DEFAULT_DINOV3_REPO):
        super().__init__()
        repo = str(dinov3_repo)
        if repo not in sys.path:
            sys.path.insert(0, repo)
        from dinov3.models.convnext import ConvNeXt, convnext_sizes
        from ultralytics.nn.modules import Conv

        sz = convnext_sizes[size]
        self.m = ConvNeXt(in_chans=3, depths=sz["depths"], dims=sz["dims"], drop_path_rate=drop_path, layer_scale_init_value=1e-6)
        layers = _yolo26s_layers()
        self.ad = nn.ModuleList([Conv(d, o, 1) for d, o in zip(sz["dims"], (128, 256, 256, 512))])
        self.neck = nn.ModuleList([layers[i] for i in range(YOLO_NECK_FIRST, YOLO_NECK_END)])
        self.insize = int(insize)
        self.dims = (128, 128, 256, 512)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def forward(self, x: torch.Tensor):
        if x.shape[-1] != self.insize:
            x = F.interpolate(x, size=(self.insize, self.insize), mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std
        f = []
        for i in range(4):
            x = self.m.downsample_layers[i](x)
            x = self.m.stages[i](x)
            f.append(x)
        y = {2: self.ad[0](f[0]), 4: self.ad[1](f[1]), 6: self.ad[2](f[2]), 8: self.ad[3](f[3])}
        y = _run_yolo_layers(self.neck, y, YOLO_NECK_FIRST, y[8])
        return y[2], y[16], y[19], y[22]


class LiteFPN(nn.Module):
    """c channels at strides 8/16/32 and a c4-channel stride-4 output."""

    def __init__(self, dims, c: int = 128, c4: int = 96):
        super().__init__()
        self.lat = nn.ModuleList([nn.Conv2d(d, o, 1) for d, o in zip(dims, (c4, c, c, c))])
        self.up4 = nn.Conv2d(c, c4, 1)
        self.ref8 = cbr(c, c)
        self.ref4 = nn.Sequential(cbr(c4, c4), cbr(c4, c4))

    def forward(self, feats):
        c1, c2, c3, c4 = feats
        p32 = self.lat[3](c4)
        p16 = self.lat[2](c3) + F.interpolate(p32, size=c3.shape[-2:], mode="bilinear", align_corners=False)
        p8 = self.ref8(self.lat[1](c2) + F.interpolate(p16, size=c2.shape[-2:], mode="bilinear", align_corners=False))
        p4 = self.ref4(self.lat[0](c1) + F.interpolate(self.up4(p8), size=c1.shape[-2:], mode="bilinear", align_corners=False))
        return p4, p8


class ResHead(nn.Module):
    """Hydra's group-norm residual convolution head."""

    def __init__(self, cin: int, cout: int, hidden: int = 64):
        super().__init__()
        self.proj = nn.Conv2d(cin, hidden, 1)
        self.block = nn.Sequential(
            nn.Conv2d(hidden, hidden, 3, padding=1, bias=False), gn(hidden), nn.SiLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=1, bias=False), gn(hidden),
        )
        self.act = nn.SiLU(inplace=True)
        self.out = nn.Conv2d(hidden, cout, 1)

    def forward(self, x):
        y = self.proj(x)
        return self.out(self.act(y + self.block(y)))


def activate(raw18: torch.Tensor, anchor_logit: torch.Tensor) -> torch.Tensor:
    """Hydra activations (sigmoid / tanh, embedding raw) plus the anchor sigmoid -> 19 channels."""
    return torch.cat(
        [
            torch.sigmoid(raw18[:, 0:2]),
            torch.tanh(raw18[:, 2:4]),
            torch.sigmoid(raw18[:, 4:10]),
            raw18[:, 10:18],
            torch.sigmoid(anchor_logit),
        ],
        1,
    )


# ---------------------------------------------------------------- arm head
class Block1d(nn.Module):
    def __init__(self, w: int, dil: int):
        super().__init__()
        self.conv = nn.Conv1d(w, w, 5, padding=2 * dil, dilation=dil)
        self.norm = gn(w)

    def forward(self, x):
        return x + F.silu(self.norm(self.conv(x)))


class Refine(nn.Module):
    """One refinement step: features sampled along each curve -> 1-D convolutions -> a curve token, attention across
    the proposals of the crop -> bounded offsets (at most ``cap`` px per point) mapped back to the control points."""

    def __init__(self, cin: int, w: int = 128, cap: float = 8.0):
        super().__init__()
        self.inp = nn.Linear(cin + 5, w)
        self.blocks = nn.Sequential(*[Block1d(w, d) for d in (1, 2, 4, 1)])
        self.geo = nn.Linear(2 * NCTRL + 2, w)
        self.attn = nn.MultiheadAttention(w, 4, batch_first=True)
        self.ln1 = nn.LayerNorm(w)
        self.ln2 = nn.LayerNorm(w)
        self.ffn = nn.Sequential(nn.Linear(w, 2 * w), nn.SiLU(), nn.Linear(2 * w, w))
        self.out = nn.Sequential(nn.Conv1d(w, w, 1), nn.SiLU(), nn.Conv1d(w, 2, 1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)
        self.cap = cap

    def forward(self, maps, ctrl, anchor, heat, ptype, mask, Bp, pBp):
        N, K = ctrl.shape[:2]
        P = Bp.shape[0]
        ctrl = ctrl.detach()
        pts = torch.einsum("pm,nkmc->nkpc", Bp, ctrl)
        t = torch.linspace(0, 1, P, device=pts.device)
        f = torch.cat([sample(m, pts) for m in maps], -1)
        t = t.expand(N, K, P)[..., None]
        rel = (pts - anchor[:, :, None]) / 64
        x = torch.cat([f, rel, pts / S - 0.5, t], -1)
        x = self.inp(x).reshape(N * K, P, -1).transpose(1, 2)
        x = self.blocks(x)
        tok = x.mean(-1).reshape(N, K, -1) + self.geo(
            torch.cat([((ctrl - anchor[:, :, None]) / 64).flatten(2), heat[..., None], ptype[..., None]], -1)
        )
        kpm = ~mask
        kpm = kpm & ~(kpm.all(1, keepdim=True))
        q = self.ln1(tok)
        a, _ = self.attn(q, q, q, key_padding_mask=kpm, need_weights=False)
        tok = tok + a
        tok = tok + self.ffn(self.ln2(tok))
        x = x + tok.reshape(N * K, -1, 1)
        off = torch.tanh(self.out(x)) * self.cap
        off = off.transpose(1, 2).reshape(N, K, P, 2)
        return ctrl + torch.einsum("mp,nkpc->nkmc", pBp, off), tok


class ArmHead(nn.Module):
    """Initial curve from a 9 x 9 context window around each proposal, ``iters`` refinement steps, and a keep score
    read from one more refiner-style block on the final curve (its offsets are discarded)."""

    def __init__(self, cin: int, cctx: int, w: int = 128, iters: int = 2, P: int = 32, win: int = 9, spacing: float = 16.0):
        super().__init__()
        self.sref = Refine(cin, w)
        self.ctx = nn.Sequential(nn.Conv2d(cctx, 64, 1), gn(64), nn.SiLU())
        o = (torch.arange(win) - (win - 1) / 2) * spacing
        self.register_buffer("woff", torch.stack(torch.meshgrid(o, o, indexing="xy"), -1).reshape(-1, 2))
        self.init = nn.Sequential(
            nn.Linear(win * win * 64 + 2, 512), nn.SiLU(), nn.Linear(512, 512), nn.SiLU(), nn.Linear(512, 2 * NCTRL)
        )
        nn.init.normal_(self.init[-1].weight, std=1e-3)
        nn.init.zeros_(self.init[-1].bias)
        self.refine = nn.ModuleList([Refine(cin, w) for _ in range(iters)])
        self.score = nn.Sequential(nn.Linear(w + 2, 128), nn.SiLU(), nn.Linear(128, 1))
        nn.init.constant_(self.score[-1].bias, -2.0)
        self.register_buffer("Bp", torch.from_numpy(bspline_basis(P)))
        self.register_buffer("pBp", torch.linalg.pinv(torch.from_numpy(bspline_basis(P)).double()).float())
        self.register_buffer("B64", torch.from_numpy(bspline_basis(64)))

    def forward(self, maps, ctxmap, anchor, heatv, ptype, mask):
        """anchor (N,K,2) px, heatv (N,K) proposal heat logit, ptype (N,K) 0 anchor / 1 tip, mask (N,K) valid.
        Returns the control points of every stage (initial + refinements) and the score logits (N,K)."""
        N, K, _ = anchor.shape
        hv = heatv / 4
        w = sample(ctxmap, anchor[:, :, None] + self.woff[None, None]).flatten(2)
        d = self.init(torch.cat([w, hv[..., None], ptype[..., None]], -1)).reshape(N, K, NCTRL, 2) * 16
        ctrl = anchor[:, :, None] + d
        stages = [ctrl]
        for r in self.refine:
            ctrl, _ = r(maps, ctrl, anchor, hv, ptype, mask, self.Bp, self.pBp)
            stages.append(ctrl)
        _, tok = self.sref(maps, ctrl, anchor, hv, ptype, mask, self.Bp, self.pBp)
        score = self.score(torch.cat([tok, hv[..., None], ptype[..., None]], -1))[..., 0]
        return stages, score


# ---------------------------------------------------------------- full network
@dataclass(frozen=True)
class FusedArmArch:
    """Architecture of a fused arm network, as stored in a released checkpoint."""

    trunk: str                 # "hyb_b" (h9) or "yolo" (d4)
    c: int = 128
    c4: int = 96
    hidden: int = 64
    iters: int = 2
    K: int = 48
    Ktip: int = 16
    insize: int = 640          # input size inside the trunk (the crop is resized from 512)
    drop_path: float = 0.0

    @classmethod
    def from_training_args(cls, args) -> "FusedArmArch":
        """Architecture of a training-run checkpoint (``{'model', 'args'}``; ``args`` a dict or an argparse namespace).
        Only the options of the released networks are supported: refined score block on, no tangent extension, no
        one-to-many or evidence score."""
        if not isinstance(args, dict):
            args = vars(args)
        unsupported = {
            "score_final": (1, True), "ext": (0,), "aux_o2m": (0, 0.0), "evid": (0, False),
            "score_act": (0, False), "s2heads": (0, False), "trunk_w": ("",),
        }
        for key, allowed in unsupported.items():
            if key in args and args[key] not in allowed:
                raise ValueError(f"unsupported fused-network option {key}={args[key]!r}")
        if not args.get("score_final"):
            raise ValueError("the released fused networks read the score from a refined block (score_final=1)")
        trunk = args["trunk"]
        if trunk == "hyb_b" and args.get("trunk_init", "hydra") not in ("hydra", "lvd", "none"):
            raise ValueError(f"unknown trunk_init {args.get('trunk_init')!r}")
        insize = int(args.get("dinsize", 640)) if trunk.startswith("hyb") else int(args.get("insize", 640))
        return cls(
            trunk=trunk, c4=int(args["c4"]), hidden=int(args["hidden"]), iters=int(args["iters"]), K=int(args["K"]),
            Ktip=int(args["Ktip"]), insize=insize, drop_path=float(args.get("drop_path", 0.0)),
        )


class FusedArmNet(nn.Module):
    def __init__(self, arch: FusedArmArch, dinov3_repo: Path | str = DEFAULT_DINOV3_REPO):
        super().__init__()
        if arch.trunk in CONVNEXT_SIZES:
            self.trunk = HybridTrunk(CONVNEXT_SIZES[arch.trunk], arch.insize, arch.drop_path, dinov3_repo)
        elif arch.trunk == "yolo":
            self.trunk = YoloTrunk(arch.insize)
        else:
            raise ValueError(f"unsupported trunk {arch.trunk!r}; expected 'hyb_b' or 'yolo'")
        c, c4, hidden = arch.c, arch.c4, arch.hidden
        self.fpn = LiteFPN(self.trunk.dims, c, c4)
        self.h_geo = ResHead(c4, 7, hidden)      # support, centreline, dx, dy, progress, base, tip
        self.h_land = ResHead(c4, 3, hidden)     # mouth, madreporite, anus
        self.h_emb = ResHead(c4, 8, hidden)      # arm-identity embedding
        self.h_anchor = ResHead(c4, 1, hidden)   # mid-arm anchor
        self.arm = ArmHead(cin=c4 + 19 + c, cctx=c4 + 19, iters=arch.iters)
        self.K, self.Ktip = arch.K, arch.Ktip
        self.arch = arch

    def dense(self, x: torch.Tensor):
        p4, p8 = self.fpn(self.trunk(x))
        g = self.h_geo(p4)
        lm = self.h_land(p4)
        e = self.h_emb(p4)
        a = self.h_anchor(p4)
        raw18 = torch.cat([g[:, 0:5], lm, g[:, 5:7], e], 1)
        return p4, p8, raw18, a[:, 0]

    def arm_inputs(self, p4, p8, raw18, anchor_logit):
        act = activate(raw18.detach().float(), anchor_logit.detach().float()[:, None])
        maps = [p4, act, p8]
        ctx = self.arm.ctx(torch.cat([p4, act.to(p4.dtype)], 1))
        return maps, ctx, act

    def proposals(self, anchor_logit, raw18):
        anc, hv = topk_peaks(anchor_logit.detach().float(), self.K)
        pt = torch.zeros_like(hv)
        if self.Ktip > 0:
            tip = raw18[:, 9].detach().float()
            ta, tv = topk_peaks(tip, self.Ktip)
            anc = torch.cat([anc, ta], 1)
            hv = torch.cat([hv, tv], 1)
            pt = torch.cat([pt, torch.ones_like(tv)], 1)
        return anc, hv, pt

    @torch.no_grad()
    def infer(self, x: torch.Tensor):
        """x (N,3,512,512) float in [0, 1] -> raw18 (stride 4), anchor logit, final control points (N,K,10,2) and
        keep probability (N,K)."""
        p4, p8, raw18, al = self.dense(x)
        maps, ctx, _ = self.arm_inputs(p4, p8, raw18, al)
        anc, hv, pt = self.proposals(al, raw18)
        m = torch.ones(anc.shape[:2], dtype=torch.bool, device=x.device)
        st, sc = self.arm(maps, ctx, anc, hv, pt, m)
        return raw18, al, st[-1].float(), torch.sigmoid(sc.float())
