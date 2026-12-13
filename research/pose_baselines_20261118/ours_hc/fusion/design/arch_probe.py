"""Size / FLOPs / inference-throughput probe for the candidate fused arm networks (random weights, no training).

Every candidate is built at the size proposed in DESIGN.md, then measured with
- params (all modules),
- FLOPs per 512x512 crop (torch.utils.flop_counter.FlopCounterMode, the harness's counter; 2 x MACs),
- network-only GPU throughput (fp16 autocast, channels_last, batch 1 and 32, CUDA_VISIBLE_DEVICES=1, eager and
  torch.compile off) next to the YOLO26s-pose base network (e012 weights, 800x800 canvas, half), measured in the
  same process right before and after, so a shared GPU affects both alike.

Usage: CUDA_VISIBLE_DEVICES=1 taskset -c 40-51 python arch_probe.py [--no-gpu]
"""
from __future__ import annotations

import argparse, json, math, sys, time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

DINO = "$DSN_REPO/external/dinov3"
YOLO_W = "$CAMPAIGN/methods/yolo_pose/final/weights_base/e012_best.pt"
OUT = Path(__file__).with_name("arch_probe.json")
DIMS = {"tiny": (96, 192, 384, 768), "small": (96, 192, 384, 768), "base": (128, 256, 512, 1024)}


def gn(c):
    for g in (32, 16, 8, 4, 2, 1):
        if c % g == 0:
            return nn.GroupNorm(g, c)


def cbr(i, o, k=3, s=1):
    return nn.Sequential(nn.Conv2d(i, o, k, s, k // 2, bias=False), gn(o), nn.SiLU(inplace=True))


class Backbone(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.m = torch.hub.load(DINO, f"dinov3_convnext_{size}", source="local", pretrained=False, verbose=False)
        self.dims = DIMS[size]
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = (x - self.mean.to(x.dtype)) / self.std.to(x.dtype)
        return self.m.get_intermediate_layers(x, n=[0, 1, 2, 3], reshape=True, norm=False)


class LiteFPN(nn.Module):
    """FPN with C channels at strides 8/16/32 and a thin C4-channel stride-4 output."""

    def __init__(self, dims, c=128, c4=64):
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
        return p4, p8, p16, p32


class DenseHeads(nn.Module):
    """Hydra's 18 channels (10 geometry + 8 embedding) + 1 arm-anchor heatmap, at stride 4, two residual heads."""

    def __init__(self, c4=64, hidden=64, out_a=11, out_b=8):
        super().__init__()

        def head(o):
            return nn.Sequential(nn.Conv2d(c4, hidden, 1), cbr(hidden, hidden), cbr(hidden, hidden), nn.Conv2d(hidden, o, 1))

        self.a, self.b = head(out_a), head(out_b)  # a: support, centreline, dx, dy, progress, base, tip, anchor, 3 landmarks

    def forward(self, p4):
        return torch.cat([self.a(p4), self.b(p4)], 1)  # (B,19,128,128); bilinear x4 to 512 only where read


def bspline_basis(m, p, deg=3):
    """(p, m) clamped uniform cubic B-spline basis evaluated at p equal parameter values."""
    k = deg
    inner = torch.linspace(0, 1, m - k + 1)[1:-1]
    t = torch.cat([torch.zeros(k + 1), inner, torch.ones(k + 1)])
    u = torch.linspace(0, 1, p).clamp(max=1 - 1e-6)
    N = torch.zeros(p, len(t) - 1)
    for i in range(len(t) - 1):
        N[:, i] = ((u >= t[i]) & (u < t[i + 1])).float()
    for d in range(1, k + 1):
        Nn = torch.zeros(p, len(t) - d - 1)
        for i in range(len(t) - d - 1):
            a = (u - t[i]) / (t[i + d] - t[i]) if t[i + d] > t[i] else torch.zeros_like(u)
            b = (t[i + d + 1] - u) / (t[i + d + 1] - t[i + 1]) if t[i + d + 1] > t[i + 1] else torch.zeros_like(u)
            Nn[:, i] = a * N[:, i] + b * N[:, i + 1]
        N = Nn
    return N  # rows sum to 1


def sample(feat, xy, size=512.0):
    """feat (B,C,H,W), xy (B,N,P,2) pixel coords in the 512 crop -> (B,N,C,P)."""
    g = xy / (size - 1) * 2 - 1
    s = F.grid_sample(feat, g, mode="bilinear", align_corners=True)  # (B,C,N,P)
    return s.permute(0, 2, 1, 3)


class CurveRefiner(nn.Module):
    """Candidate C: parallel 'snake' refinement of all arm proposals of a batch at once.

    Each iteration samples features at P points of the current spline, runs a 1-D conv stack along the arm and
    one self-attention layer across the arms of the crop, and moves the M control points (via the least-squares
    projection of per-point offsets) and the two ends along the arm (extend / shorten base and tip)."""

    def __init__(self, cin, m=10, p=32, width=128, iters=3):
        super().__init__()
        self.m, self.p, self.iters = m, p, iters
        B = bspline_basis(m, p)
        self.register_buffer("B", B)
        self.register_buffer("Bpinv", torch.linalg.pinv(B))
        self.init_mlp = nn.Sequential(nn.Linear(cin * 49, 256), nn.SiLU(), nn.Linear(256, 2 * m + 1))
        self.blocks = nn.ModuleList()
        for _ in range(iters):
            self.blocks.append(nn.ModuleDict(dict(
                inp=nn.Conv1d(cin + 3, width, 1),
                conv=nn.Sequential(*[nn.Sequential(nn.Conv1d(width, width, 5, padding=2 * d, dilation=d), nn.GroupNorm(8, width), nn.SiLU()) for d in (1, 2, 4, 1)]),
                attn=nn.MultiheadAttention(width, 4, batch_first=True),
                off=nn.Conv1d(width, 2, 1),
                ends=nn.Linear(width, 3),  # base shift, tip shift (px along tangent), arm score
            )))

    def forward(self, maps, peaks):
        """maps: list of (B,C_i,H_i,W_i) feature maps to sample (concatenated channels = cin);
        peaks: (B,N,2) anchor positions (pixels)."""
        Bsz, N, _ = peaks.shape
        # initial curve from a 7x7 window (spacing 16 px) of every map around the anchor
        off = torch.stack(torch.meshgrid(torch.arange(-3, 4), torch.arange(-3, 4), indexing="ij"), -1).reshape(-1, 2).to(peaks) * 16.0
        win = torch.cat([sample(f, (peaks[:, :, None, :] + off.flip(-1)).clamp(0, 511)) for f in maps], 2)  # (B,N,cin,49)
        init = self.init_mlp(win.flatten(2))
        ctrl = peaks[:, :, None, :] + 64.0 * init[..., : 2 * self.m].reshape(Bsz, N, self.m, 2)
        scores = []
        for blk in self.blocks:
            pts = torch.einsum("pm,bnmc->bnpc", self.B, ctrl)  # (B,N,P,2)
            f = torch.cat([sample(fm, pts.clamp(0, 511)) for fm in maps], 2)  # (B,N,cin,P)
            u = torch.linspace(0, 1, self.p, device=f.device, dtype=f.dtype).expand(Bsz, N, 1, self.p)
            h = blk["inp"](torch.cat([f, pts.permute(0, 1, 3, 2) / 512.0, u], 2).flatten(0, 1))  # (BN,W,P)
            h = blk["conv"](h)
            tok = h.mean(-1).reshape(Bsz, N, -1)
            tok = tok + blk["attn"](tok, tok, tok, need_weights=False)[0]
            h = h + tok.reshape(Bsz * N, -1, 1)
            d = blk["off"](h).reshape(Bsz, N, 2, self.p).permute(0, 1, 3, 2)  # per-point offsets
            ctrl = ctrl + torch.einsum("mp,bnpc->bnmc", self.Bpinv, 8.0 * torch.tanh(d))
            e = blk["ends"](tok)
            scores.append(e[..., 2])
        return ctrl, scores


def topk_peaks(heat, k=48):
    """3x3 max-pool NMS on the stride-4 anchor heatmap -> top-k peak positions in 512-px coordinates."""
    h = torch.sigmoid(heat)
    keep = (F.max_pool2d(h, 3, 1, 1) == h).to(h.dtype) * h
    s, idx = keep.flatten(1).topk(k)
    W = heat.shape[-1]
    xy = torch.stack([(idx % W).to(h.dtype), (idx // W).to(h.dtype)], -1) * (512.0 / W) + 1.5
    return xy, s


class CandC(nn.Module):
    """C 'ArmSnake': backbone -> lite FPN -> dense heads (Hydra channels + anchor heatmap) -> peaks -> refiner."""

    def __init__(self, size="tiny", c=128, c4=64, k=48, iters=3):
        super().__init__()
        self.bb = Backbone(size)
        self.fpn = LiteFPN(self.bb.dims, c, c4)
        self.dense = DenseHeads(c4)
        self.k = k
        self.ref = CurveRefiner(cin=c4 + 19 + c, iters=iters)

    def forward(self, x):
        p4, p8, p16, p32 = self.fpn(self.bb(x))
        dense = self.dense(p4)
        xy, s = topk_peaks(dense[:, 7:8], self.k)
        ctrl, scores = self.ref([p4, dense, p8], xy)
        return dense, ctrl, scores[-1]


class CandA(nn.Module):
    """A 'Arm-DETR': backbone -> lite FPN -> dense heads; Q learned queries, 6 decoder layers
    (self-attn, cross-attn to the stride-16 map, point-sampled stride-4/8 features at the query's P curve points,
    FFN), each layer regresses M control points + existence logit (deep supervision, Hungarian Chamfer loss)."""

    def __init__(self, size="tiny", c=128, c4=64, q=40, d=256, layers=6, m=10, p=16):
        super().__init__()
        self.bb = Backbone(size)
        self.fpn = LiteFPN(self.bb.dims, c, c4)
        self.dense = DenseHeads(c4)
        self.q, self.m, self.p = q, m, p
        self.query = nn.Embedding(q, d)
        self.ref0 = nn.Embedding(q, 2 * m)
        self.mem = nn.Conv2d(c, d, 1)
        self.pos = nn.Parameter(torch.zeros(1, 32 * 32, d))
        self.pt_in = nn.Linear((c4 + 19 + c) * p, d)
        self.layers = nn.ModuleList([nn.ModuleDict(dict(
            sa=nn.MultiheadAttention(d, 8, batch_first=True), ca=nn.MultiheadAttention(d, 8, batch_first=True),
            n1=nn.LayerNorm(d), n2=nn.LayerNorm(d), n3=nn.LayerNorm(d), n4=nn.LayerNorm(d),
            ffn=nn.Sequential(nn.Linear(d, 4 * d), nn.SiLU(), nn.Linear(4 * d, d)),
            out=nn.Linear(d, 2 * m + 1))) for _ in range(layers)])
        self.register_buffer("B", bspline_basis(m, p))

    def forward(self, x):
        p4, p8, p16, p32 = self.fpn(self.bb(x))
        dense = self.dense(p4)
        Bsz = x.shape[0]
        mem = self.mem(p16).flatten(2).transpose(1, 2) + self.pos
        h = self.query.weight.expand(Bsz, -1, -1)
        ctrl = (torch.sigmoid(self.ref0.weight) * 511).reshape(1, self.q, self.m, 2).expand(Bsz, -1, -1, -1)
        for L in self.layers:
            h = L["n1"](h + L["sa"](h, h, h, need_weights=False)[0])
            h = L["n2"](h + L["ca"](h, mem, mem, need_weights=False)[0])
            pts = torch.einsum("pm,bnmc->bnpc", self.B, ctrl).clamp(0, 511)
            f = torch.cat([sample(fm, pts) for fm in (p4, dense, p8)], 2).flatten(2)
            h = L["n3"](h + self.pt_in(f))
            h = L["n4"](h + L["ffn"](h))
            o = L["out"](h)
            ctrl = ctrl + 16.0 * torch.tanh(o[..., : 2 * self.m]).reshape(Bsz, self.q, self.m, 2)
        return dense, ctrl, o[..., -1]


class CandB(nn.Module):
    """B 'ArmYOLO': backbone -> lite FPN -> dense heads; anchor-free per-cell arm head at strides 8 and 16
    (YOLO26-style decoupled cls / curve branches, one-to-many + one-to-one heads in training, one-to-one at
    inference): score, K=16 point offsets, 16 point visibilities per cell."""

    def __init__(self, size="tiny", c=128, c4=64, K=16):
        super().__init__()
        self.bb = Backbone(size)
        self.fpn = LiteFPN(self.bb.dims, c, c4)
        self.dense = DenseHeads(c4)

        def head(o):
            return nn.Sequential(cbr(c, c), cbr(c, c), nn.Conv2d(c, o, 1))

        self.cls = nn.ModuleList([head(1) for _ in range(2)])
        self.reg = nn.ModuleList([head(3 * K) for _ in range(2)])

    def forward(self, x):
        p4, p8, p16, p32 = self.fpn(self.bb(x))
        dense = self.dense(p4)
        outs = [(self.cls[i](p), self.reg[i](p)) for i, p in enumerate((p8, p16))]
        return dense, outs


class YoloTrunk(nn.Module):
    """YOLO26s-pose backbone + PAN neck (layers 0-22 of e012, COCO-pose lineage), head removed.
    Returns stride-4 (layer 2, 128 ch), stride-8 (16, 128), stride-16 (19, 256), stride-32 (22, 512) maps."""

    def __init__(self):
        super().__init__()
        from ultralytics import YOLO
        self.layers = YOLO(YOLO_W).model.float().model[:23]
        self.dims = (128, 128, 256, 512)

    def forward(self, x):
        y, xx = [], x
        for l in self.layers:
            if l.f != -1:
                xx = y[l.f] if isinstance(l.f, int) else [xx if j == -1 else y[j] for j in l.f]
            xx = l(xx); y.append(xx)
        return y[2], y[16], y[19], y[22]


class YoloFPN(nn.Module):
    """Adds a thin stride-4 map (layer 2 + upsampled P3) to the YOLO PAN outputs."""

    def __init__(self, c4=64):
        super().__init__()
        self.l4, self.u8 = nn.Conv2d(128, c4, 1), nn.Conv2d(128, c4, 1)
        self.ref4 = nn.Sequential(cbr(c4, c4), cbr(c4, c4))

    def forward(self, f):
        s4, p8, p16, p32 = f
        p4 = self.ref4(self.l4(s4) + F.interpolate(self.u8(p8), size=s4.shape[-2:], mode="bilinear", align_corners=False))
        return p4, p8, p16, p32


class CandCY(nn.Module):
    """C 'ArmSnake' on the YOLO26s trunk, input resized 512 -> 640 (YOLO's 1.25x pixel scale)."""

    def __init__(self, k=48, iters=3, insize=640):
        super().__init__()
        self.bb, self.fpn, self.dense = YoloTrunk(), YoloFPN(64), DenseHeads(64)
        self.k, self.insize = k, insize
        self.ref = CurveRefiner(cin=64 + 19 + 128, iters=iters)

    def forward(self, x):
        if x.shape[-1] != self.insize:
            x = F.interpolate(x, size=(self.insize, self.insize), mode="bilinear", align_corners=False)
        p4, p8, p16, p32 = self.fpn(self.bb(x))
        dense = self.dense(p4)
        xy, s = topk_peaks(dense[:, 7:8], self.k)
        ctrl, scores = self.ref([p4, dense, p8], xy)
        return dense, ctrl, scores[-1]


def count(model):
    return sum(p.numel() for p in model.parameters())


def flops(model, x):
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        model(x)
    return fc.get_total_flops() / x.shape[0] / 1e9


@torch.no_grad()
def throughput(fn, x, reps=20, warm=5):
    for _ in range(warm):
        fn(x)
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(reps):
        fn(x)
    torch.cuda.synchronize()
    return reps * x.shape[0] / (time.perf_counter() - t)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--no-gpu", action="store_true"); a = ap.parse_args()
    torch.set_num_threads(12)
    cands = {
        "C_armsnake_T": lambda: CandC("tiny"),
        "C_armsnake_S": lambda: CandC("small"),
        "C_armsnake_Y640": lambda: CandCY(),
        "C_armsnake_Y512": lambda: CandCY(insize=512),
        "A_armdetr_T": lambda: CandA("tiny"),
        "B_armyolo_T": lambda: CandB("tiny"),
        "backbone_T_only": lambda: Backbone("tiny"),
        "backbone_S_only": lambda: Backbone("small"),
        "hydra_B_ref": None,  # filled below
    }
    res = {}
    x = torch.rand(1, 3, 512, 512)
    for name, mk in cands.items():
        if mk is None:
            continue
        m = mk().eval().requires_grad_(False)
        res[name] = dict(params_M=round(count(m) / 1e6, 2), gflops=round(flops(m, x), 1))
        if name.startswith("C_"):
            r = m.ref; res[name]["refiner_params_M"] = round(count(r) / 1e6, 2)
            res[name]["dense_heads_params_M"] = round(count(m.dense) / 1e6, 3)
        print(name, res[name], flush=True)
    # published Hydra (DINOv3 ConvNeXt-B + 256-ch FPN at stride 4 + 5 heads at stride 4), random weights
    sys.path.insert(0, "$CAMPAIGN/core_snapshot")
    from deepstarnoodles.model import HydraModel
    hyd = HydraModel(embedding_dim=8, pretrained_backbone=False).eval().requires_grad_(False)
    res["hydra_B_ref"] = dict(params_M=round(count(hyd) / 1e6, 2), gflops=round(flops(hyd, x), 1))
    print("hydra_B_ref", res["hydra_B_ref"], flush=True)
    if not a.no_gpu and torch.cuda.is_available():
        dev = torch.device("cuda")
        from ultralytics import YOLO
        yolo = YOLO(YOLO_W).model.to(dev).half().eval()
        res["yolo26s_pose_net"] = dict(params_M=round(count(yolo) / 1e6, 2))

        def yfn(xx):
            return yolo(xx)

        def tput_yolo(bs):
            xx = torch.rand(bs, 3, 800, 800, device=dev).half()
            return throughput(yfn, xx)

        nets = {"yolo26s_pose_net": None}
        for name in ["C_armsnake_T", "C_armsnake_S", "C_armsnake_Y640", "C_armsnake_Y512", "A_armdetr_T", "B_armyolo_T", "hydra_B_ref"]:
            nets[name] = name
        for rnd in range(2):
            for name in nets:
                for bs in (1, 16):
                    if name == "yolo26s_pose_net":
                        v = tput_yolo(bs)
                    else:
                        m = (hyd if name == "hydra_B_ref" else cands[name]()).to(dev).eval().to(memory_format=torch.channels_last)
                        xx = torch.rand(bs, 3, 512, 512, device=dev).to(memory_format=torch.channels_last)

                        def fn(z, m=m):
                            with torch.autocast("cuda", dtype=torch.float16):
                                return m(z)

                        v = throughput(fn, xx)
                        if name != "hydra_B_ref":
                            del m
                    res[name].setdefault(f"crops_s_b{bs}", []).append(round(v, 1))
                    print(rnd, name, bs, round(v, 1), "maxmem MiB", torch.cuda.max_memory_allocated() // 2**20, flush=True)
                    torch.cuda.empty_cache()
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
