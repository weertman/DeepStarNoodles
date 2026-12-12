"""Tip keypoint head on the frozen published Hydra trunk (track: tip head).

Two head geometries, both a copy of Hydra's GroupNormResidualConvHead on the frozen FPN feature (stride 4, 128x128
for a 512 crop), initialised from the published endpoint head (tip output row):
  s4   CenterNet style: 3 outputs at stride 4 (tip heat logit + 2-channel sub-pixel offset). Target: Gaussian of
       sigma_px / 4 cells around the integer cell of each tip (peak exactly 1 at that cell), penalty-reduced focal
       loss (alpha 2, beta 4), L1 offset loss at the tip cells. Decoding: 3x3 max-pool peaks + offset.
  full Hydra style: 1 output, bilinearly upsampled to 512 (exactly as HydraModel), loss at 512 px: either the
       penalty-reduced focal loss (positive = pixel nearest the tip, Gaussian sigma_px around it) or the published
       peak-weighted MSE (Gaussian at the float tip, w = 1 + 20 * target) as the control.
Per-tip positive weights: 1 + w_short * [arm length < short_len] + w_crowd * [nearest other tip < crowd_px].
Cell/pixel convention: annotation coordinates are pixel-index coordinates; a stride-4 cell i covers pixel centre
4 i + 1.5 (bilinear upsampling with align_corners=False).
"""
import json, math, random, sys
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image

B = Path("$CAMPAIGN")
sys.path.insert(0, str(B / "core_snapshot"))
from deepstarnoodles.dataset import (HydraDatasetConfig, moderate_augment_kwargs, _augment_image_and_shapes,  # noqa
                                     _degrade_to_usb_quality, _rasterize_ignore)
from deepstarnoodles.model import HydraModel, GroupNormResidualConvHead  # noqa
from deepstarnoodles.hydra import _load_state_dict  # noqa
HYDRA = Path("$DSN_REPO/MODELS/hydra.pt")
KMAX = 32


def arclen(p):
    p = np.asarray(p, float)
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) if len(p) > 1 else 0.0


class TipDS(torch.utils.data.Dataset):
    """512-px harness crops (data/<split>.jsonl) with the published 'moderate' augmentation + USB degrade (p 0.4 on
    native >= 384 px crops). Returns image [3,512,512] in 0..1, tips [KMAX,2], arm lengths [KMAX], n, ignore [1,512,512]."""

    def __init__(self, jsonl, augment=True, degrade_p=0.4):
        self.rows = [json.loads(l) for l in open(jsonl)]
        self.root = Path(jsonl).parent
        self.cfg = HydraDatasetConfig(image_size=(512, 512), degrade_p=degrade_p, **moderate_augment_kwargs()) if augment else None
        self.degrade_p = degrade_p

    def __len__(self): return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = Image.open(self.root / r["image"]).convert("RGB")
        shapes = [{"label": "arm", "type": "polyline", "points": [float(v) for p in a for v in p]} for a in r["arms_raw"]]
        shapes += [{"label": "star_ignore", "type": "polygon", "points": [float(v) for p in g for v in p]}
                   for g in r.get("ignore", []) if len(g) >= 3]
        if self.cfg is not None:
            img, shapes = _augment_image_and_shapes(img, shapes, self.cfg)
            if self.degrade_p > 0 and min(r["orig_size"]) >= 384 and random.random() < self.degrade_p:
                img = _degrade_to_usb_quality(img)
        x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1).contiguous()
        arms = [np.asarray(s["points"], np.float32).reshape(-1, 2) for s in shapes if s["label"] == "arm"]
        ign = _rasterize_ignore((512, 512), [s for s in shapes if s["label"] == "star_ignore"])
        tips = np.array([a[-1] for a in arms], np.float32).reshape(-1, 2)
        lens = np.array([arclen(a) for a in arms], np.float32)
        ok = (tips[:, 0] >= 0) & (tips[:, 0] <= 511) & (tips[:, 1] >= 0) & (tips[:, 1] <= 511)
        T = np.zeros((KMAX, 2), np.float32); L = np.zeros(KMAX, np.float32)
        nn_ = np.full(KMAX, np.inf, np.float32)
        t, l = tips[ok][:KMAX], lens[ok][:KMAX]
        if len(tips) > 1:   # nearest other tip over all arms (incl. ones rotated out of frame)
            D = np.linalg.norm(tips[:, None] - tips[None], axis=2); np.fill_diagonal(D, np.inf)
            nn_[:len(t)] = D.min(1)[ok][:KMAX]
        T[:len(t)], L[:len(t)] = t, l
        return dict(image=x, tips=torch.from_numpy(T), lens=torch.from_numpy(L), nn=torch.from_numpy(nn_),
                    n=torch.tensor(len(t)), ignore=ign[None])


def tip_weights(lens, nn_, n, w_short, short_len, w_crowd, crowd_px):
    k = torch.arange(lens.shape[1], device=lens.device)[None] < n[:, None]
    w = 1.0 + w_short * (lens < short_len).float() + w_crowd * (nn_ < crowd_px).float()
    return w * k.float(), k


class TipHead(nn.Module):
    def __init__(self, mode="s4"):
        super().__init__()
        self.mode = mode
        self.head = GroupNormResidualConvHead(256, 3 if mode == "s4" else 1, 128)

    def init_from_endpoint(self, ep):
        sd = {k: v for k, v in ep.state_dict().items() if not k.startswith("out.")}
        self.head.load_state_dict(sd, strict=False)
        with torch.no_grad():
            self.head.out.weight.zero_(); self.head.out.bias.zero_()
            self.head.out.weight[0] = ep.out.weight[1]; self.head.out.bias[0] = ep.out.bias[1]

    def forward(self, feat):
        y = self.head(feat)
        if self.mode == "full":
            y = F.interpolate(y, size=(feat.shape[-2] * 4, feat.shape[-1] * 4), mode="bilinear", align_corners=False)
        return y


def load_trunk(device):
    ckpt = torch.load(HYDRA, map_location="cpu", weights_only=False)
    m = HydraModel(embedding_dim=8, pretrained_backbone=False)
    m.load_state_dict(_load_state_dict(ckpt, True))
    m.eval().to(device)
    for p in m.parameters(): p.requires_grad_(False)
    return m


@torch.no_grad()
def trunk_features(model, x, amp=True):
    with torch.autocast("cuda", enabled=amp):
        return model.fpn(x).float()


def _gauss_grid(H, W, cx, cy, sig, device):
    """max over points of exp(-d^2 / 2 sig^2) on an HxW grid; cx, cy [B,K] (nan = absent) -> [B,H,W]."""
    ys = torch.arange(H, device=device, dtype=torch.float32).view(1, 1, H, 1)
    xs = torch.arange(W, device=device, dtype=torch.float32).view(1, 1, 1, W)
    out = torch.zeros(cx.shape[0], H, W, device=device)
    for k0 in range(0, cx.shape[1], 8):   # chunk over points to bound memory at 512 px
        dx = xs - cx[:, k0:k0 + 8, None, None]; dy = ys - cy[:, k0:k0 + 8, None, None]
        g = torch.exp(-(dx * dx + dy * dy) / (2 * sig * sig))
        g = torch.nan_to_num(g, nan=0.0)
        out = torch.maximum(out, g.max(1).values)
    return out


def tip_loss(pred, batch, cfg):
    """pred: s4 [B,3,128,128] or full [B,1,512,512] logits. Returns (loss, parts)."""
    tips, n = batch["tips"], batch["n"]
    w, k = tip_weights(batch["lens"], batch["nn"], n, cfg["w_short"], cfg["short_len"], cfg["w_crowd"], cfg["crowd_px"])
    Bn = tips.shape[0]; dev = tips.device
    nanm = torch.where(k, 0.0, float("nan"))
    if cfg["mode"] == "s4":
        S, H = 4.0, pred.shape[-1]
        g = (tips - 1.5) / S
        c = g.round().clamp(0, H - 1)
        sig = cfg["sigma"] / S
    else:
        S, H = 1.0, pred.shape[-1]
        g = tips; c = g.round().clamp(0, H - 1); sig = cfg["sigma"]
    keep = batch["ignore"]
    if cfg["mode"] == "s4":
        keep = F.max_pool2d(keep, 4) if keep.shape[-1] != H else keep
    keep = 1.0 - keep[:, 0].clamp(0, 1)
    logit = pred[:, 0].float()
    bi = torch.arange(Bn, device=dev)[:, None].expand_as(k)
    ci = c.long()
    if cfg["loss"] == "mse":   # published peak-weighted MSE on the sigmoid map, Gaussian at the float tip
        Y = _gauss_grid(H, H, g[..., 0] + nanm, g[..., 1] + nanm, sig, dev)
        ww = (1.0 + cfg["peak_weight"] * Y) * keep
        if cfg["w_short"] or cfg["w_crowd"]:   # per-tip weights over each tip's Gaussian footprint
            Wm = torch.ones_like(Y)
            for j in range(k.shape[1]):
                if not k[:, j].any(): continue
                gj = _gauss_grid(H, H, g[:, j:j + 1, 0] + nanm[:, j:j + 1], g[:, j:j + 1, 1] + nanm[:, j:j + 1], 2 * sig, dev)
                Wm = torch.maximum(Wm, 1.0 + (w[:, j, None, None] - 1.0) * gj)
            ww = ww * Wm
        l = ((torch.sigmoid(logit) - Y) ** 2 * ww).sum() / ww.sum().clamp_min(1.0)
        return l, dict(heat=float(l))
    Y = _gauss_grid(H, H, c[..., 0] + nanm, c[..., 1] + nanm, sig, dev)   # peak exactly 1 at each tip cell
    P = torch.zeros_like(Y); Wp = torch.zeros_like(Y)
    P[bi[k], ci[..., 1][k], ci[..., 0][k]] = 1.0
    Wp.index_put_((bi[k], ci[..., 1][k], ci[..., 0][k]), w[k], accumulate=False)
    p = torch.sigmoid(logit).clamp(1e-6, 1 - 1e-6)
    a, b = cfg["alpha"], cfg["beta"]
    pos = -F.logsigmoid(logit) * (1 - p) ** a * Wp
    neg = -F.logsigmoid(-logit) * p ** a * (1 - Y) ** b * (1 - P) * keep
    npos = Wp.sum().clamp_min(1.0)
    lh = (pos.sum() + cfg["neg_weight"] * neg.sum()) / npos
    parts = dict(heat=float(lh))
    loss = lh
    if cfg["mode"] == "s4":
        off = pred[:, 1:3].float()
        po = off[bi[k], :, ci[..., 1][k], ci[..., 0][k]]          # [N,2] (x, y)
        to = (g - c)[k]
        lo = ((po - to).abs().sum(1) * w[k]).sum() / w[k].sum().clamp_min(1.0)
        loss = loss + cfg["off_weight"] * lo; parts["off"] = float(lo)
    return loss, parts


def decode(pred, mode, thr=0.02, nms_px=0.0):
    """pred: one crop's head output (numpy). s4 [3,128,128]: 3x3 max-pool peaks + offset; full [1,512,512]: kp.peaks
    (NMS 3, 5x5 centroid). Returns (n,3) x, y, score (score-descending). Optional greedy pixel NMS nms_px."""
    if mode == "s4":
        h = 1.0 / (1.0 + np.exp(-pred[0].astype(np.float64)))
        t = torch.from_numpy(h)[None, None]
        m = (F.max_pool2d(t, 3, 1, 1) == t)[0, 0].numpy() & (h >= thr)
        ys, xs = np.nonzero(m)
        s = h[ys, xs]
        px = 4.0 * (xs + np.clip(pred[1, ys, xs], -1, 1)) + 1.5
        py = 4.0 * (ys + np.clip(pred[2, ys, xs], -1, 1)) + 1.5
        o = np.argsort(-s); P = np.stack([px[o], py[o], s[o]], 1).astype(np.float32)
    else:
        import kp
        h = (1.0 / (1.0 + np.exp(-pred[0].astype(np.float64)))).astype(np.float32)
        P = kp.peaks(h, thr=thr, nms=3, subpix="cent")
    if nms_px > 0 and len(P) > 1:
        keep = []
        for i in range(len(P)):
            if keep and np.any(((P[keep, :2] - P[i, :2]) ** 2).sum(1) <= nms_px * nms_px): continue
            keep.append(i)
        P = P[keep]
    return P
