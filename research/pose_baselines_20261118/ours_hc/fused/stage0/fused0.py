"""Stage 0 of the fused arm network: frozen published Hydra + a new parallel arm head (design C).

Head = mid-arm anchor heatmap (stride 4) -> initial cubic B-spline (10 control points, regressed from a 9x9 window)
-> 3 parallel refinement iterations (sample Hydra FPN features + 18 dense maps at 32 points on the spline, 1-D conv
along the arm, self-attention across the crop's arms, per-point offsets <= 8 px projected onto the control points)
-> arm/not-arm score (quality focal, one-to-one).

Coordinates: crop pixels, pixel i centre at coordinate i; grid_sample(align_corners=False) uses (2x+1)/W - 1.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, torch
from torch import nn
import torch.nn.functional as F

B = Path("$CAMPAIGN")
CORE = B / "core_snapshot"
if str(CORE) not in sys.path:
    sys.path.insert(0, str(CORE))
S = 512          # crop size
G = 128          # stride-4 grid
NCTRL = 10


# ---------------------------------------------------------------- spline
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
    assert Bm.shape[1] == M
    return Bm.astype(np.float32)


# ---------------------------------------------------------------- Hydra features
class FrozenHydra:
    """Published Hydra, eval mode, fp16 autocast. feats(x) -> (FPN 256ch, dense 18ch activated) at stride 4."""

    def __init__(self, device="cuda", models="$DSN_REPO/MODELS"):
        from deepstarnoodles.hydra import HydraPredictor, HydraInferConfig
        self.pred = HydraPredictor(Path(models) / "hydra.pt", HydraInferConfig(device=device, amp=True))
        self.model = self.pred.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.device = torch.device(device)

    @torch.no_grad()
    def feats(self, x: torch.Tensor):
        m = self.model
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            f = m.fpn(x)
            heads = [m.support_centerline_head(f), m.geometry_head(f), m.landmark_head(f), m.endpoint_head(f), m.embedding_head(f)]
            raw = torch.cat(heads, 1).float()
        act = torch.cat([torch.sigmoid(raw[:, 0:2]), torch.tanh(raw[:, 2:4]), torch.sigmoid(raw[:, 4:10]), raw[:, 10:18]], 1)
        return f, act, raw


# ---------------------------------------------------------------- sampling
def sample(fmap: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
    """fmap (N,C,H,W), pts (N,K,P,2) crop px -> (N,K,P,C)."""
    N, K, P, _ = pts.shape
    g = (2 * pts + 1) / S - 1
    out = F.grid_sample(fmap, g.reshape(N, K * P, 1, 2).to(fmap.dtype), mode="bilinear", padding_mode="zeros", align_corners=False)
    return out.reshape(N, -1, K, P).permute(0, 2, 3, 1)


def gn(c):
    return nn.GroupNorm(min(32, c // 4), c)


class Block1d(nn.Module):
    def __init__(self, w, dil):
        super().__init__()
        self.conv = nn.Conv1d(w, w, 5, padding=2 * dil, dilation=dil); self.norm = gn(w)

    def forward(self, x):
        return x + F.silu(self.norm(self.conv(x)))


class Refine(nn.Module):
    def __init__(self, cin, w=128, cap=8.0):
        super().__init__()
        self.inp = nn.Linear(cin + 5, w)
        self.blocks = nn.Sequential(*[Block1d(w, d) for d in (1, 2, 4, 1)])
        self.geo = nn.Linear(2 * NCTRL + 1, w)
        self.attn = nn.MultiheadAttention(w, 4, batch_first=True)
        self.ln1 = nn.LayerNorm(w); self.ln2 = nn.LayerNorm(w)
        self.ffn = nn.Sequential(nn.Linear(w, 2 * w), nn.SiLU(), nn.Linear(2 * w, w))
        self.out = nn.Sequential(nn.Conv1d(w, w, 1), nn.SiLU(), nn.Conv1d(w, 2, 1))
        nn.init.zeros_(self.out[-1].weight); nn.init.zeros_(self.out[-1].bias)
        self.cap = cap

    def forward(self, fmap, ctrl, anchor, heat, mask, B32, pB32):
        N, K = ctrl.shape[:2]; P = B32.shape[0]
        ctrl = ctrl.detach()
        pts = torch.einsum("pm,nkmc->nkpc", B32, ctrl)
        f = sample(fmap, pts)
        t = torch.linspace(0, 1, P, device=pts.device).expand(N, K, P)[..., None]
        rel = (pts - anchor[:, :, None]) / 64
        x = torch.cat([f, rel, pts / S - 0.5, t], -1)
        x = self.inp(x).reshape(N * K, P, -1).transpose(1, 2)
        x = self.blocks(x)
        tok = x.mean(-1).reshape(N, K, -1) + self.geo(torch.cat([((ctrl - anchor[:, :, None]) / 64).flatten(2), heat[..., None]], -1))
        kpm = ~mask
        kpm = kpm & ~(kpm.all(1, keepdim=True))  # avoid all-masked rows
        a, _ = self.attn(self.ln1(tok), self.ln1(tok), self.ln1(tok), key_padding_mask=kpm, need_weights=False)
        tok = tok + a
        tok = tok + self.ffn(self.ln2(tok))
        x = x + tok.reshape(N * K, -1, 1)
        off = torch.tanh(self.out(x)) * self.cap                     # (NK,2,P)
        off = off.transpose(1, 2).reshape(N, K, P, 2)
        dctrl = torch.einsum("mp,nkpc->nkmc", pB32, off)
        return ctrl + dctrl, tok


class ArmHead(nn.Module):
    def __init__(self, cin=256 + 18, w=128, iters=3, P=32, win=9, spacing=16.0):
        super().__init__()
        self.anchor = nn.Sequential(nn.Conv2d(cin, 128, 3, padding=1), gn(128), nn.SiLU(),
                                    nn.Conv2d(128, 128, 3, padding=1), gn(128), nn.SiLU(),
                                    nn.Conv2d(128, 128, 3, padding=1), gn(128), nn.SiLU(), nn.Conv2d(128, 1, 1))
        nn.init.constant_(self.anchor[-1].bias, -2.19)
        self.ctx = nn.Sequential(nn.Conv2d(cin, 64, 1), gn(64), nn.SiLU())
        self.win = win
        o = (torch.arange(win) - (win - 1) / 2) * spacing
        self.register_buffer("woff", torch.stack(torch.meshgrid(o, o, indexing="xy"), -1).reshape(-1, 2))
        self.init = nn.Sequential(nn.Linear(win * win * 64 + 1, 512), nn.SiLU(), nn.Linear(512, 512), nn.SiLU(), nn.Linear(512, 2 * NCTRL))
        nn.init.normal_(self.init[-1].weight, std=1e-3); nn.init.zeros_(self.init[-1].bias)
        self.refine = nn.ModuleList([Refine(cin, w) for _ in range(iters)])
        self.score = nn.Sequential(nn.Linear(w + 1, 128), nn.SiLU(), nn.Linear(128, 1))
        nn.init.constant_(self.score[-1].bias, -2.0)
        self.register_buffer("B32", torch.from_numpy(bspline_basis(P)))
        self.register_buffer("pB32", torch.linalg.pinv(torch.from_numpy(bspline_basis(P)).double()).float())
        self.register_buffer("B64", torch.from_numpy(bspline_basis(64)))

    def heat(self, fmap):
        return self.anchor(fmap)[:, 0]                               # (N,128,128) logits

    def curves(self, fmap, ctxmap, anchor, heatv, mask):
        """anchor (N,K,2) px, heatv (N,K) heat logit at the anchor, mask (N,K) valid -> list of ctrl per stage, score logits."""
        N, K, _ = anchor.shape
        w = sample(ctxmap, anchor[:, :, None] + self.woff[None, None]).flatten(2)          # (N,K,81*64)
        d = self.init(torch.cat([w, heatv[..., None] / 4], -1)).reshape(N, K, NCTRL, 2) * 16
        ctrl = anchor[:, :, None] + d
        stages = [ctrl]
        for r in self.refine:
            ctrl, tok = r(fmap, ctrl, anchor, heatv / 4, mask, self.B32, self.pB32)
            stages.append(ctrl)
        score = self.score(torch.cat([tok, heatv[..., None] / 4], -1))[..., 0]
        return stages, score


def topk_peaks(heat_logit: torch.Tensor, K: int = 48):
    """3x3 max-pool NMS on the stride-4 heat; returns anchor px (N,K,2) and logits (N,K)."""
    h = heat_logit
    keep = (F.max_pool2d(h[:, None], 3, 1, 1)[:, 0] == h)
    hh = torch.where(keep, h, torch.full_like(h, -1e4)).flatten(1)
    v, idx = hh.topk(K, 1)
    y = (idx // G).float(); x = (idx % G).float()
    return torch.stack([4 * x + 1.5, 4 * y + 1.5], -1), v


def chamfer_matrix(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a (K,P,2), b (G,Q,2) -> (K,G) symmetric mean-NN Chamfer."""
    D = torch.cdist(a.reshape(-1, 2), b.reshape(-1, 2)).reshape(a.shape[0], a.shape[1], b.shape[0], b.shape[1])
    return 0.5 * (D.min(3).values.mean(1) + D.min(1).values.mean(2))


# ---------------------------------------------------------------- polylines
def resample(poly: np.ndarray, n: int) -> np.ndarray:
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(poly, axis=0), axis=1))]
    if s[-1] <= 1e-6:
        return np.repeat(poly[:1], n, 0)
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, poly[:, 0]), np.interp(t, s, poly[:, 1])], 1)


def arclen(p):
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) if len(p) > 1 else 0.0
