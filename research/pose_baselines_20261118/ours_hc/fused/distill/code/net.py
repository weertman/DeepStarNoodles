"""Stage 1 fused arm network (design C): one trunk -> lite FPN -> Hydra's 18 dense channels + an arm-anchor heatmap
-> proposals (anchor peaks [+ tip peaks]) -> initial cubic B-spline (10 control points) -> parallel refiner -> score.

Trunks: DINOv3 ConvNeXt-T (Meta LVD-1689M weights) or the YOLO26s backbone + PAN (layers 0-22 of the e012 YOLO26s-pose
model, which was fit on train only), input resized to 640 for YOLO.

Coordinates: crop pixels (512 crop), pixel i centre at coordinate i; grid_sample(align_corners=False) uses (2x+1)/S-1,
so sampling works on any map resolution.
Dense outputs are Hydra's contract: raw[:, 0:10] = support, centreline, dx, dy, progress, mouth, madreporite, anus,
arm base, arm tip (logits; tanh for dx/dy, sigmoid otherwise); raw[:, 10:18] = 8-D arm embedding (linear).
"""
from __future__ import annotations
from pathlib import Path
import sys
import numpy as np, torch
from torch import nn
import torch.nn.functional as F

S = 512
NCTRL = 10
DINO_REPO = "$DSN_REPO/external/dinov3"
DINO_W = {"tiny": "$HOME/.cache/torch/hub/checkpoints/dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth",
          "small": "$HOME/.cache/torch/hub/checkpoints/dinov3_convnext_small_pretrain_lvd1689m-296db49d.pth",
          "base": "$DSN_REPO/MODELS/dinov3/dinov3_convnext_base_pretrain_lvd1689m-801f2ba9.pth"}
HYDRA_W = "$DSN_REPO/MODELS/hydra.pt"   # published Hydra (DINOv3 ConvNeXt-B backbone, fit on train)
YOLO_W = "$CAMPAIGN/methods/yolo_pose/final/weights_base/e012_best.pt"
# YOLO26m-pose fit on train only by the yolo_pose baseline campaign (e013 epoch 2 + 12 epochs of the e012 recipe = e014)
YOLO_M_W = "$CAMPAIGN/pod_backup/pose-a/methods/yolo_pose/runs/e014/weights/best.pt"


# ---------------------------------------------------------------- spline / geometry helpers
def bspline_basis(T: int, M: int = NCTRL, deg: int = 3) -> np.ndarray:
    """Clamped uniform B-spline basis (T x M) at T equally spaced parameters in [0, 1]."""
    n_int = M - deg - 1
    knots = np.r_[np.zeros(deg + 1), np.arange(1, n_int + 1) / (n_int + 1), np.ones(deg + 1)]
    t = np.linspace(0, 1, T); t[-1] = 1 - 1e-9
    Bm = np.zeros((T, len(knots) - 1))
    for i in range(len(knots) - 1):
        Bm[:, i] = (knots[i] <= t) & (t < knots[i + 1])
    for d in range(1, deg + 1):
        Bn = np.zeros((T, len(knots) - 1 - d))
        for i in range(len(knots) - 1 - d):
            a = knots[i + d] - knots[i]; b = knots[i + d + 1] - knots[i + 1]
            left = (t - knots[i]) / a * Bm[:, i] if a > 0 else 0
            right = (knots[i + d + 1] - t) / b * Bm[:, i + 1] if b > 0 else 0
            Bn[:, i] = left + right
        Bm = Bn
    return Bm.astype(np.float32)


def sample(fmap: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
    """fmap (N,C,H,W), pts (N,K,P,2) crop px -> (N,K,P,C)."""
    N, K, P, _ = pts.shape
    g = (2 * pts + 1) / S - 1
    out = F.grid_sample(fmap, g.reshape(N, K * P, 1, 2).to(fmap.dtype), mode="bilinear", padding_mode="zeros", align_corners=False)
    return out.reshape(N, -1, K, P).permute(0, 2, 3, 1)


def topk_peaks(heat_logit: torch.Tensor, K: int):
    """3x3 max-pool NMS on a (N,H,W) heat map; returns peak px (N,K,2) and logits (N,K)."""
    h = heat_logit
    Gw = h.shape[-1]; cell = S / Gw
    keep = (F.max_pool2d(h[:, None], 3, 1, 1)[:, 0] == h)
    hh = torch.where(keep, h, torch.full_like(h, -1e4)).flatten(1)
    v, idx = hh.topk(K, 1)
    y = (idx // Gw).float(); x = (idx % Gw).float()
    return torch.stack([(x + 0.5) * cell - 0.5, (y + 0.5) * cell - 0.5], -1), v


def chamfer_matrix(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a (K,P,2), b (G,Q,2) -> (K,G) symmetric mean-NN Chamfer."""
    D = torch.cdist(a.reshape(-1, 2), b.reshape(-1, 2)).reshape(a.shape[0], a.shape[1], b.shape[0], b.shape[1])
    return 0.5 * (D.min(3).values.mean(1) + D.min(1).values.mean(2))


def gn(c):
    for g in (32, 16, 8, 4, 2, 1):
        if c % g == 0:
            return nn.GroupNorm(g, c)


def cbr(i, o, k=3):
    return nn.Sequential(nn.Conv2d(i, o, k, 1, k // 2, bias=False), gn(o), nn.SiLU(inplace=True))


# ---------------------------------------------------------------- trunks
class DinoTrunk(nn.Module):
    def __init__(self, size="tiny", pretrained=True):
        super().__init__()
        kw = {"weights": DINO_W[size]} if pretrained else {"pretrained": False}
        self.m = torch.hub.load(DINO_REPO, f"dinov3_convnext_{size}", source="local", verbose=False, **kw)
        self.dims = (96, 192, 384, 768)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def forward(self, x):
        x = (x - self.mean) / self.std
        return self.m.get_intermediate_layers(x, n=[0, 1, 2, 3], reshape=True, norm=False)

    def param_groups(self, lr, decay=0.8):
        """Layer-wise lr decay by stage: stage 3 (deepest) gets lr, stage 0 and the stem lr * decay^3."""
        groups = {}
        for n, p in self.m.named_parameters():
            st = 0
            for k in range(4):
                if f"stages.{k}." in n or f"downsample_layers.{k}." in n:
                    st = k
            if "norm" in n and "stages" not in n and "downsample" not in n:
                st = 3
            groups.setdefault(st, []).append(p)
        return [{"params": ps, "lr": lr * decay ** (3 - st)} for st, ps in groups.items()]


class YoloTrunk(nn.Module):
    """YOLO26s(-pose) backbone + PAN neck (layers 0-22), head removed. Input resized to `insize`."""

    def __init__(self, insize=640, weights=YOLO_W):
        super().__init__()
        from ultralytics import YOLO
        self.layers = YOLO(weights).model.float().model[:23]
        for p in self.layers.parameters():
            p.requires_grad_(True)
        self.insize = insize
        with torch.no_grad():
            o = self.forward(torch.zeros(1, 3, S, S))
        self.dims = tuple(t.shape[1] for t in o)

    def forward(self, x):
        if x.shape[-1] != self.insize:
            x = F.interpolate(x, size=(self.insize, self.insize), mode="bilinear", align_corners=False)
        y, xx = [], x
        for l in self.layers:
            if l.f != -1:
                xx = y[l.f] if isinstance(l.f, int) else [xx if j == -1 else y[j] for j in l.f]
            xx = l(xx); y.append(xx)
        self.s2feat = y[0]                     # stride-2 stem features (used only by the optional stride-2 heads)
        return y[2], y[16], y[19], y[22]

    def param_groups(self, lr, decay=1.0):
        return [{"params": list(self.layers.parameters()), "lr": lr}]


class HybridTrunk(nn.Module):
    """SSL trunk + YOLO structure: DINOv3 ConvNeXt stages 0-3 (strides 4/8/16/32) -> 1x1 Conv-BN-SiLU adapters to the
    YOLO26s backbone widths (128 @ s4, 256 @ s8, 256 @ s16, 512 @ s32) -> YOLO26s SPPF + C2PSA + PAN (layers 9-22 of the
    e012 YOLO26s-pose model, fit on train only; their pretrained weights kept). Returns (s4 adapter, PAN P3, P4, P5), i.e.
    exactly what YoloTrunk returns, so the LiteFPN / heads / arm head are unchanged. YOLO layers 0-8 are replaced by DINOv3.
    init: "lvd" (Meta's LVD-1689M SSL weights) | "hydra" (the published Hydra's fine-tuned ConvNeXt-B backbone) | "none"."""

    def __init__(self, size="tiny", init="lvd", insize=512, drop_path=0.1, neck_w=YOLO_W):
        super().__init__()
        if DINO_REPO not in sys.path:
            sys.path.insert(0, DINO_REPO)
        from dinov3.models.convnext import ConvNeXt, convnext_sizes
        sz = convnext_sizes[size]
        self.m = ConvNeXt(in_chans=3, depths=sz["depths"], dims=sz["dims"], drop_path_rate=drop_path, layer_scale_init_value=1e-6)
        if init == "lvd":
            self.m.load_state_dict(torch.load(DINO_W[size], map_location="cpu"), strict=True)
        elif init == "hydra":
            assert size == "base"
            hs = torch.load(HYDRA_W, map_location="cpu", weights_only=False)["model"]
            pre = "fpn.backbone.backbone."
            r = self.m.load_state_dict({k[len(pre):]: v for k, v in hs.items() if k.startswith(pre)}, strict=False)
            assert not r.missing_keys, r.missing_keys
        else:
            self.m.init_weights()
        from ultralytics import YOLO
        from ultralytics.nn.modules import Conv
        L = YOLO(neck_w).model.float().model
        self.ad = nn.ModuleList([Conv(d, o, 1) for d, o in zip(sz["dims"], (128, 256, 256, 512))])
        self.neck = nn.ModuleList([L[i] for i in range(9, 23)])
        for q in self.parameters():
            q.requires_grad_(True)
        self.insize = insize
        self.dims = (128, 128, 256, 512)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)
        self.lr_neck = None; self.lr_adapt = None
        self.grad_ckpt = 0   # set by train.py: activation checkpointing, 1 = DINO stages 1-2, 2 = every block of stages 0-3 (memory only; same math)

    def forward(self, x):
        if x.shape[-1] != self.insize:
            x = F.interpolate(x, size=(self.insize, self.insize), mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std
        f = []
        for i in range(4):
            x = self.m.downsample_layers[i](x)
            if self.grad_ckpt and self.training and torch.is_grad_enabled() and int(self.grad_ckpt) == 2:
                from torch.utils.checkpoint import checkpoint   # every block of every stage (checkpoint_sequential leaves its last segment un-checkpointed)
                for blk in self.m.stages[i]:
                    x = checkpoint(blk, x, use_reentrant=False)
            elif self.grad_ckpt and self.training and torch.is_grad_enabled() and i in (1, 2):
                from torch.utils.checkpoint import checkpoint_sequential
                x = checkpoint_sequential(self.m.stages[i], max(1, len(self.m.stages[i]) // 3), x, use_reentrant=False)
            else:
                x = self.m.stages[i](x)
            f.append(x)
        y = {2: self.ad[0](f[0]), 4: self.ad[1](f[1]), 6: self.ad[2](f[2]), 8: self.ad[3](f[3])}
        xx = y[8]
        for j, l in zip(range(9, 23), self.neck):
            if l.f != -1:
                xx = y[l.f] if isinstance(l.f, int) else [xx if k == -1 else y[k] for k in l.f]
            xx = l(xx); y[j] = xx
        return y[2], y[16], y[19], y[22]

    def param_groups(self, lr, decay=0.8):
        """DINOv3 stages: layer-wise decay by stage (stage 3 gets lr, stem / stage 0 lr * decay^3); adapters at lr_adapt
        (new layers, head lr); the pretrained YOLO neck at lr_neck."""
        groups = {}
        for n, p in self.m.named_parameters():
            st = 0
            for k in range(4):
                if f"stages.{k}." in n or f"downsample_layers.{k}." in n:
                    st = k
            if n.startswith("norm"):
                st = 3
            groups.setdefault(st, []).append(p)
        out = [{"params": ps, "lr": lr * decay ** (3 - st)} for st, ps in groups.items()]
        out.append({"params": list(self.ad.parameters()), "lr": self.lr_adapt or lr})
        out.append({"params": list(self.neck.parameters()), "lr": self.lr_neck or lr})
        return out


class LiteFPN(nn.Module):
    """c channels at strides 8/16/32, a c4-channel stride-4 output."""

    def __init__(self, dims, c=128, c4=96):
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


class S2Neck(nn.Module):
    """Stage 2 (hypothesis d): a stride-2 output for the geometry + landmark heads: p4 upsampled x2 + a lateral from the
    trunk's stride-2 stem features, two 3x3 conv blocks."""

    def __init__(self, c4, cstem, c2=64):
        super().__init__()
        self.lat = nn.Conv2d(cstem, c2, 1); self.up = nn.Conv2d(c4, c2, 1)
        self.ref = nn.Sequential(cbr(c2, c2), cbr(c2, c2))

    def forward(self, p4, stem):
        return self.ref(self.lat(stem) + F.interpolate(self.up(p4), size=stem.shape[-2:], mode="bilinear", align_corners=False))


class ResHead(nn.Module):
    """Hydra's GroupNormResidualConvHead."""

    def __init__(self, cin, cout, hidden=64):
        super().__init__()
        self.proj = nn.Conv2d(cin, hidden, 1)
        self.block = nn.Sequential(nn.Conv2d(hidden, hidden, 3, padding=1, bias=False), gn(hidden), nn.SiLU(inplace=True),
                                   nn.Conv2d(hidden, hidden, 3, padding=1, bias=False), gn(hidden))
        self.act = nn.SiLU(inplace=True)
        self.out = nn.Conv2d(hidden, cout, 1)

    def forward(self, x):
        y = self.proj(x)
        return self.out(self.act(y + self.block(y)))


def activate(raw18, anchor_logit):
    """Hydra activations (sigmoid/tanh, embedding raw) + anchor sigmoid -> 19 ch."""
    return torch.cat([torch.sigmoid(raw18[:, 0:2]), torch.tanh(raw18[:, 2:4]), torch.sigmoid(raw18[:, 4:10]), raw18[:, 10:18],
                      torch.sigmoid(anchor_logit)], 1)


# ---------------------------------------------------------------- arm head
class Block1d(nn.Module):
    def __init__(self, w, dil):
        super().__init__()
        self.conv = nn.Conv1d(w, w, 5, padding=2 * dil, dilation=dil); self.norm = gn(w)

    def forward(self, x):
        return x + F.silu(self.norm(self.conv(x)))


class Refine(nn.Module):
    def __init__(self, cin, w=128, cap=8.0, ext=0, ext_sp=3.0):
        super().__init__()
        # ext > 0: the 1-D stack also sees `ext` points extrapolated past each end along the end tangent (ext_sp px apart),
        # so the refiner can see where a truncated arm really ends (offsets are still predicted only for the P curve points)
        self.ext, self.ext_sp = int(ext), float(ext_sp)
        self.inp = nn.Linear(cin + 5, w)
        self.blocks = nn.Sequential(*[Block1d(w, d) for d in (1, 2, 4, 1)])
        self.geo = nn.Linear(2 * NCTRL + 2, w)
        self.attn = nn.MultiheadAttention(w, 4, batch_first=True)
        self.ln1 = nn.LayerNorm(w); self.ln2 = nn.LayerNorm(w)
        self.ffn = nn.Sequential(nn.Linear(w, 2 * w), nn.SiLU(), nn.Linear(2 * w, w))
        self.out = nn.Sequential(nn.Conv1d(w, w, 1), nn.SiLU(), nn.Conv1d(w, 2, 1))
        nn.init.zeros_(self.out[-1].weight); nn.init.zeros_(self.out[-1].bias)
        self.cap = cap

    def forward(self, maps, ctrl, anchor, heat, ptype, mask, Bp, pBp):
        N, K = ctrl.shape[:2]; P = Bp.shape[0]
        ctrl = ctrl.detach()
        pts = torch.einsum("pm,nkmc->nkpc", Bp, ctrl)
        E = self.ext
        t = torch.linspace(0, 1, P, device=pts.device)
        if E > 0:
            d0 = F.normalize(pts[:, :, 0] - pts[:, :, 1], dim=-1, eps=1e-3); d1 = F.normalize(pts[:, :, -1] - pts[:, :, -2], dim=-1, eps=1e-3)
            st = torch.arange(1, E + 1, device=pts.device, dtype=pts.dtype) * self.ext_sp
            pre = pts[:, :, :1] + d0[:, :, None] * st.flip(0)[None, None, :, None]
            post = pts[:, :, -1:] + d1[:, :, None] * st[None, None, :, None]
            pts = torch.cat([pre, pts, post], 2)
            dt = 1.0 / (P - 1)
            t = torch.cat([-dt * torch.arange(E, 0, -1, device=t.device), t, 1 + dt * torch.arange(1, E + 1, device=t.device)])
        PE = pts.shape[2]
        f = torch.cat([sample(m, pts) for m in maps], -1)
        t = t.expand(N, K, PE)[..., None]
        rel = (pts - anchor[:, :, None]) / 64
        x = torch.cat([f, rel, pts / S - 0.5, t], -1)
        x = self.inp(x).reshape(N * K, PE, -1).transpose(1, 2)
        x = self.blocks(x)
        tok = x.mean(-1).reshape(N, K, -1) + self.geo(torch.cat([((ctrl - anchor[:, :, None]) / 64).flatten(2), heat[..., None], ptype[..., None]], -1))
        kpm = ~mask
        kpm = kpm & ~(kpm.all(1, keepdim=True))
        q = self.ln1(tok)
        a, _ = self.attn(q, q, q, key_padding_mask=kpm, need_weights=False)
        tok = tok + a
        tok = tok + self.ffn(self.ln2(tok))
        x = x + tok.reshape(N * K, -1, 1)
        if E > 0:
            x = x[:, :, E:E + P]
        off = torch.tanh(self.out(x)) * self.cap
        off = off.transpose(1, 2).reshape(N, K, P, 2)
        return ctrl + torch.einsum("mp,nkpc->nkmc", pBp, off), tok


NEV = 30


@torch.no_grad()
def evidence(act, ctrl, mask, Bp):
    """Rescorer-style evidence for each final curve, read from the activated dense maps (detached inputs, no gradient):
    support / centreline / direction alignment / progress / end heats / embedding consistency along the curve,
    curve length and border distance, agreement with the other proposals of the crop, and a crop-level arm count.
    act (N,19,h,w) activated maps; ctrl (N,K,10,2); mask (N,K). Returns (N,K,NEV) float32, roughly O(1)."""
    act = act.float(); ctrl = ctrl.float()
    N, K = ctrl.shape[:2]
    pts = torch.einsum("pm,nkmc->nkpc", Bp.float(), ctrl)                       # (N,K,P,2)
    P = pts.shape[2]
    f = sample(act, pts)                                                        # (N,K,P,19)
    sup, cen, prog = f[..., 0], f[..., 1], f[..., 4]
    d = f[..., 2:4]; dn = F.normalize(d, dim=-1, eps=1e-3)
    tg = torch.zeros_like(pts); tg[:, :, 1:-1] = pts[:, :, 2:] - pts[:, :, :-2]
    tg[:, :, 0] = pts[:, :, 1] - pts[:, :, 0]; tg[:, :, -1] = pts[:, :, -1] - pts[:, :, -2]
    tg = F.normalize(tg, dim=-1, eps=1e-3)
    al = (dn * tg).sum(-1)                                                      # signed alignment of Hydra's direction
    t = torch.linspace(0, 1, P, device=pts.device)
    pc = prog - prog.mean(-1, keepdim=True)
    pcorr = (pc * (t - 0.5)).mean(-1) / (pc.pow(2).mean(-1).sqrt() * 0.2887 + 1e-3)
    emb = f[..., 10:18]; em = emb.mean(2, keepdim=True)
    ed = (emb - em).norm(dim=-1)                                                # embedding spread along the curve
    seg = (pts[:, :, 1:] - pts[:, :, :-1]).norm(dim=-1); L = seg.sum(-1)
    base_h = f[:, :, :3, 8].max(-1).values; tip_h = f[:, :, -3:, 9].max(-1).values
    tip_at_base = f[:, :, :3, 9].max(-1).values; base_at_tip = f[:, :, -3:, 8].max(-1).values
    tip = pts[:, :, -1]; bd = torch.minimum(tip, (S - 1) - tip).min(-1).values.clamp(min=0)
    q = torch.quantile(sup, 0.1, dim=-1)
    # agreement with the other proposals of the crop (symmetric mean-NN Chamfer on 16 points)
    p16 = pts[:, :, ::2]
    D = torch.cdist(p16.reshape(N, -1, 2), p16.reshape(N, -1, 2)).reshape(N, K, p16.shape[2], K, p16.shape[2])
    m = D.min(4).values.mean(2); C = 0.5 * (m + m.transpose(1, 2))
    eye = torch.eye(K, dtype=torch.bool, device=C.device)[None]
    C = C.masked_fill(eye | ~mask[:, None, :], 1e4)
    nn_c, nn_j = C.min(2)
    n4 = (C <= 4).float().sum(2); n8 = (C <= 8).float().sum(2); n16 = (C <= 16).float().sum(2)
    emn = em[:, :, 0]
    nn_e = (emn - torch.gather(emn, 1, nn_j[..., None].expand(-1, -1, emn.shape[-1]))).norm(dim=-1)
    nn_L = torch.gather(L, 1, nn_j) / L.clamp(min=1)
    # crop-level: number of anchor-heat peaks above 0.3 (a soft arm count)
    ah = act[:, 18]
    pk = ((F.max_pool2d(ah[:, None], 3, 1, 1)[:, 0] == ah) & (ah > 0.3)).float().flatten(1).sum(1)
    ev = torch.stack([sup.mean(-1), sup.min(-1).values, q, (sup > 0.5).float().mean(-1), cen.mean(-1), cen.min(-1).values,
                      al.mean(-1), al.min(-1).values, al.abs().mean(-1), prog[:, :, 0], prog[:, :, -1], pcorr.clamp(-3, 3),
                      ed.mean(-1), ed.max(-1).values, base_h, tip_h, tip_at_base, base_at_tip, f[..., 18].mean(-1), sup[:, :, -1],
                      L / 100, (bd / 32).clamp(max=2), (nn_c / 16).clamp(max=2), n4 / 4, n8 / 4, n16 / 8, nn_e.clamp(max=5), nn_L.clamp(max=4),
                      (pk / 10)[:, None].expand(-1, K), (L / 100) / (L / 100).masked_fill(~mask, 0).amax(1, keepdim=True).clamp(min=0.1)], -1)
    return torch.nan_to_num(ev, 0.0, 0.0, 0.0)


class ArmHead(nn.Module):
    def __init__(self, cin, cctx, w=128, iters=2, P=32, win=9, spacing=16.0, score_final=False, ext=0, ext_sp=3.0, o2m=False, evid=False, score_act=False):
        super().__init__()
        # score_act: the score block (sref) samples only the 19 activated dense maps, not the trunk features p4/p8
        self.score_act = bool(score_act)
        # evid: a residual score branch reads rescorer-style evidence (see evidence()) next to the curve token;
        # its last layer starts at zero, so a fine-tune starts from the parent network's score
        self.evs = None
        if evid:
            self.evn = nn.Identity()   # features are already O(1); a LayerNorm across them would erase their absolute levels
            self.evs = nn.Sequential(nn.Linear(w + 2 + NEV, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 1))
            nn.init.zeros_(self.evs[-1].weight); nn.init.zeros_(self.evs[-1].bias)
        # o2m: a second score MLP on the same token, trained one-to-many (every curve within 8 px of a GT arm gets
        # exp(-Chamfer/qtau)); stored in self.s2 after each forward; used at inference only if FusedNet.score_mode says so
        self.score2 = None
        if o2m:
            self.score2 = nn.Sequential(nn.Linear(w + 2, 128), nn.SiLU(), nn.Linear(128, 1))
            nn.init.constant_(self.score2[-1].bias, -2.0)
        self.s2 = None
        # score_final: the score is read from features sampled along the FINAL curve (one more refiner-style block,
        # incl. cross-arm attention, whose offsets are discarded) instead of the last iteration's input curve
        self.sref = (Refine(19 if score_act else cin, w, ext=ext, ext_sp=ext_sp) if score_final else None)
        self.ctx = nn.Sequential(nn.Conv2d(cctx, 64, 1), gn(64), nn.SiLU())
        o = (torch.arange(win) - (win - 1) / 2) * spacing
        self.register_buffer("woff", torch.stack(torch.meshgrid(o, o, indexing="xy"), -1).reshape(-1, 2))
        self.init = nn.Sequential(nn.Linear(win * win * 64 + 2, 512), nn.SiLU(), nn.Linear(512, 512), nn.SiLU(), nn.Linear(512, 2 * NCTRL))
        nn.init.normal_(self.init[-1].weight, std=1e-3); nn.init.zeros_(self.init[-1].bias)
        self.refine = nn.ModuleList([Refine(cin, w, ext=ext, ext_sp=ext_sp) for _ in range(iters)])
        self.score = nn.Sequential(nn.Linear(w + 2, 128), nn.SiLU(), nn.Linear(128, 1))
        nn.init.constant_(self.score[-1].bias, -2.0)
        self.register_buffer("Bp", torch.from_numpy(bspline_basis(P)))
        self.register_buffer("pBp", torch.linalg.pinv(torch.from_numpy(bspline_basis(P)).double()).float())
        self.register_buffer("B64", torch.from_numpy(bspline_basis(64)))

    def forward(self, maps, ctxmap, anchor, heatv, ptype, mask):
        """anchor (N,K,2) px, heatv (N,K) proposal heat logit, ptype (N,K) 0 anchor / 1 tip, mask (N,K) valid.
        Returns list of control points per stage (init + iterations) and score logits (N,K)."""
        N, K, _ = anchor.shape
        hv = heatv / 4
        w = sample(ctxmap, anchor[:, :, None] + self.woff[None, None]).flatten(2)
        d = self.init(torch.cat([w, hv[..., None], ptype[..., None]], -1)).reshape(N, K, NCTRL, 2) * 16
        ctrl = anchor[:, :, None] + d
        stages = [ctrl]; tok = None
        for r in self.refine:
            ctrl, tok = r(maps, ctrl, anchor, hv, ptype, mask, self.Bp, self.pBp)
            stages.append(ctrl)
        if self.sref is not None:
            _, tok = self.sref([maps[1]] if self.score_act else maps, ctrl, anchor, hv, ptype, mask, self.Bp, self.pBp)
        sin = torch.cat([tok, hv[..., None], ptype[..., None]], -1)
        score = self.score_of(sin, maps, ctrl, mask)
        self.s2 = self.score2(sin)[..., 0] if self.score2 is not None else None
        return stages, score

    def score_of(self, sin, maps, ctrl, mask):
        score = self.score(sin)[..., 0]
        if self.evs is not None:
            ev = self.evn(evidence(maps[1], ctrl, mask, self.Bp)).to(sin.dtype)
            score = score + self.evs(torch.cat([sin, ev], -1))[..., 0]
        return score


# ---------------------------------------------------------------- full network
def net_kwargs(ar):
    """FusedNet constructor kwargs from a training-args dict (older checkpoints lack the newer keys)."""
    return dict(c4=ar["c4"], hidden=ar["hidden"], iters=ar["iters"], K=ar["K"], Ktip=ar["Ktip"], score_final=bool(ar.get("score_final", 0)),
                ext=int(ar.get("ext", 0)), ext_sp=float(ar.get("ext_sp", 3.0)), o2m=float(ar.get("aux_o2m", 0)) > 0, evid=bool(ar.get("evid", 0)), yolo_insize=int(ar.get("insize", 640)), score_act=bool(ar.get("score_act", 0)),
                trunk_w=ar.get("trunk_w", "") or "", s2heads=bool(ar.get("s2heads", 0)),
                trunk_init=ar.get("trunk_init", "lvd"), dinsize=int(ar.get("dinsize", 512)), drop_path=float(ar.get("drop_path", 0.0)))


class FusedNet(nn.Module):
    def __init__(self, trunk="dino_t", c=128, c4=96, hidden=64, iters=2, K=48, Ktip=16, pretrained=True, yolo_insize=640, score_final=False, ext=0, ext_sp=3.0, o2m=False, evid=False, score_act=False, trunk_w="", s2heads=False, trunk_init="lvd", dinsize=512, drop_path=0.0):
        super().__init__()
        if trunk.startswith("hyb"):   # the H9 teacher (DINOv3 ConvNeXt + YOLO26s neck), from the ssl track
            self.trunk = HybridTrunk({"hyb_t": "tiny", "hyb_s": "small", "hyb_b": "base"}[trunk], trunk_init if pretrained else "none", dinsize, drop_path)
        elif trunk.startswith("dino"):
            self.trunk = DinoTrunk({"dino_t": "tiny", "dino_s": "small"}[trunk], pretrained)
        else:
            self.trunk = YoloTrunk(yolo_insize, trunk_w or (YOLO_M_W if trunk == "yolo_m" else YOLO_W))
        self.fpn = LiteFPN(self.trunk.dims, c, c4)
        self.s2 = None
        if s2heads:
            self.s2 = S2Neck(c4, self.trunk.layers[0].conv.out_channels, 64)
        cg = 64 if s2heads else c4
        self.h_geo = ResHead(cg, 7, hidden)      # support, centreline, dx, dy, progress, base, tip
        self.h_land = ResHead(cg, 3, hidden)     # mouth, madreporite, anus
        self.h_emb = ResHead(c4, 8, hidden)      # arm identity embedding
        self.h_anchor = ResHead(c4, 1, hidden)   # arm mid-point anchor
        with torch.no_grad():
            self.h_geo.out.bias[[0, 1, 5, 6]] = -4.0
            self.h_land.out.bias.fill_(-4.0)
            self.h_anchor.out.bias.fill_(-2.19)
        self.arm = ArmHead(cin=c4 + 19 + c, cctx=c4 + 19, iters=iters, score_final=score_final, ext=ext, ext_sp=ext_sp, o2m=o2m, evid=evid, score_act=score_act)
        self.K, self.Ktip = K, Ktip
        self.score_mode = "o2o"   # inference: "o2o" | "o2m" | "geo" (sqrt of the two probabilities)

    def dense(self, x):
        p4, p8 = self.fpn(self.trunk(x))
        e = self.h_emb(p4); a = self.h_anchor(p4)
        if self.s2 is not None:
            p2 = self.s2(p4, self.trunk.s2feat)
            g = self.h_geo(p2); l = self.h_land(p2)
            e = F.interpolate(e, size=p2.shape[-2:], mode="bilinear", align_corners=False)
        else:
            g = self.h_geo(p4); l = self.h_land(p4)
        raw18 = torch.cat([g[:, 0:5], l, g[:, 5:7], e], 1)
        return p4, p8, raw18, a[:, 0]

    def arm_inputs(self, p4, p8, raw18, anchor_logit):
        al = anchor_logit.detach().float()[:, None]
        if raw18.shape[-1] != al.shape[-1]:                 # stride-2 heads: anchor up to stride 2 for the sampled maps
            al = F.interpolate(al, size=raw18.shape[-2:], mode="bilinear", align_corners=False)
        act = activate(raw18.detach().float(), al)
        maps = [p4, act, p8]
        act4 = act if act.shape[-1] == p4.shape[-1] else F.adaptive_avg_pool2d(act, p4.shape[-2:])
        ctx = self.arm.ctx(torch.cat([p4, act4.to(p4.dtype)], 1))
        return maps, ctx, act

    def proposals(self, anchor_logit, raw18):
        anc, hv = topk_peaks(anchor_logit.detach().float(), self.K)
        pt = torch.zeros_like(hv)
        if self.Ktip > 0:
            tip = raw18[:, 9].detach().float()
            ta, tv = topk_peaks(tip, self.Ktip)
            anc = torch.cat([anc, ta], 1); hv = torch.cat([hv, tv], 1); pt = torch.cat([pt, torch.ones_like(tv)], 1)
        return anc, hv, pt

    @torch.no_grad()
    def infer(self, x):
        """x (N,3,512,512) float 0..1 -> raw18 (stride 4), anchor logit, final control points (N,K,10,2), score prob (N,K)."""
        p4, p8, raw18, al = self.dense(x)
        maps, ctx, _ = self.arm_inputs(p4, p8, raw18, al)
        anc, hv, pt = self.proposals(al, raw18)
        m = torch.ones(anc.shape[:2], dtype=torch.bool, device=x.device)
        st, sc = self.arm(maps, ctx, anc, hv, pt, m)
        p = torch.sigmoid(sc.float())
        if self.score_mode != "o2o" and self.arm.s2 is not None:
            p2 = torch.sigmoid(self.arm.s2.float())
            p = p2 if self.score_mode == "o2m" else torch.sqrt(p * p2)
        return raw18, al, st[-1].float(), p
