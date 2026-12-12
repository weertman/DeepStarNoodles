"""Train data for stage 1: crops, Hydra's precomputed dense targets and arm instances in RAM; per batch a GPU affine
(rotation +-180, scale 0.85-1.15, shift +-16 px, h-flip) applied to image, dense targets (tangent vectors rotated),
instances and ignore masks; Hydra-like photometric augmentation + USB degradation on the GPU; arm-level targets."""
from __future__ import annotations
import json, math
from multiprocessing import Pool
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

B = Path("$CAMPAIGN")
DATA = B / "data"
CACHE = Path(__file__).resolve().parents[1] / "cache"
S = 512


def resample(poly: np.ndarray, n: int) -> np.ndarray:
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(poly, axis=0), axis=1))]
    if s[-1] <= 1e-6:
        return np.repeat(poly[:1], n, 0)
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, poly[:, 0]), np.interp(t, s, poly[:, 1])], 1)


def arclen(p):
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) if len(p) > 1 else 0.0


def _load(path):
    return np.asarray(Image.open(path).convert("RGB"))


def load_split(split, procs=12, dense=False):
    rows = [json.loads(l) for l in open(DATA / f"{split}.jsonl")]
    with Pool(procs) as p:
        imgs = np.stack(p.map(_load, [DATA / r["image"] for r in rows], chunksize=16))
    arms = [[resample(np.asarray(g, np.float64), max(2, int(math.ceil(arclen(np.asarray(g, float)))) + 1)) for g in r["arms_gt"]] for r in rows]
    ign = {}
    for i, r in enumerate(rows):
        if r.get("ignore"):
            m = Image.new("L", (S, S), 0); d = ImageDraw.Draw(m)
            for poly in r["ignore"]:
                if len(poly) >= 3:
                    d.polygon([tuple(map(float, p)) for p in poly], fill=1)
            ign[i] = np.asarray(m, np.uint8)
    out = dict(rows=rows, imgs=imgs, arms=arms, ign=ign)
    if dense:
        if (CACHE / f"{split}_dense.z").exists():        # distill track: lossless in-RAM zlib store (zstore.py), no page-cache thrash
            from zstore import ZStore
            out["dense"] = ZStore(CACHE / f"{split}_dense.z"); out["inst"] = ZStore(CACHE / f"{split}_inst.z")
        else:
            out["dense"] = np.load(CACHE / f"{split}_dense_u8.npy", mmap_mode="r")   # (N,10,512,512) uint8, shared page cache
            out["inst"] = np.load(CACHE / f"{split}_inst_i8.npy", mmap_mode="r")
        out["native"] = np.array([min(r["orig_size"]) for r in rows])
    return out


def _longest_inside(p):
    ins = (p[:, 0] >= 0) & (p[:, 0] <= S - 1) & (p[:, 1] >= 0) & (p[:, 1] <= S - 1)
    if ins.all():
        return p
    best, cur, bs = (0, 0), None, 0
    for i, v in enumerate(np.r_[ins, False]):
        if v and cur is None:
            cur = i
        elif not v and cur is not None:
            if i - cur > bs:
                bs, best = i - cur, (cur, i)
            cur = None
    return p[best[0]:best[1]]


class Augmenter:
    """profile "hydra" = the stage-1 recipe (Hydra's moderate photometric profile + USB degradation p 0.4).
    profile "strong" (stage 2, hypothesis a): scale 0.7-1.35 (log-uniform) with aspect jitter (x/y ratio exp(+-0.15)),
    shift +-32; stronger photometric (brightness/contrast 0.65-1.35, saturation 0.6-1.4, per-channel colour cast 0.9-1.1,
    gray 12%, gamma 0.75-1.33), Gaussian blur p 0.3 (sigma 0.5-2), noise std U(0, 0.04), JPEG p 0.3 (quality 25-85),
    the same USB degradation p 0.4; plus `occlude` (called after the dense targets): 1-4 cutout boxes (24-96 px) that
    avoid the annotated star's support (p 0.5), and erasing of unannotated neighbouring stars (their ignore polygons,
    p 0.25 per crop; erased pixels become ordinary background, no longer ignored)."""

    def __init__(self, device, rot=180.0, scale=(0.85, 1.15), trans=16.0, hflip=0.5, degrade_p=0.4, profile="hydra"):
        self.profile = profile
        if profile == "strong":
            scale, trans = (0.7, 1.35), 32.0
        self.device = device; self.rot = rot; self.scale = scale; self.trans = trans; self.hflip = hflip; self.degrade_p = degrade_p
        ys, xs = torch.meshgrid(torch.arange(S, device=device, dtype=torch.float32), torch.arange(S, device=device, dtype=torch.float32), indexing="ij")
        self.grid = torch.stack([xs, ys], -1)

    def params(self, n, rng):
        th = np.deg2rad(rng.uniform(-self.rot, self.rot, n))
        if self.profile == "strong":
            s = np.exp(rng.uniform(np.log(self.scale[0]), np.log(self.scale[1]), n)); asp = np.exp(rng.uniform(-0.15, 0.15, n))
        else:
            s = rng.uniform(*self.scale, n); asp = None
        fl = rng.random(n) < self.hflip; t = rng.uniform(-self.trans, self.trans, (n, 2))
        A = np.zeros((n, 2, 2))
        for i in range(n):
            R = np.array([[math.cos(th[i]), -math.sin(th[i])], [math.sin(th[i]), math.cos(th[i])]])
            A[i] = s[i] * R @ np.diag([-1.0 if fl[i] else 1.0, 1.0])
            if asp is not None:
                A[i] = np.diag([asp[i], 1.0 / asp[i]]) @ A[i]
        return A, t

    def occlude(self, x, tgt, ins, ig, rng):
        """strong profile only: cutout boxes avoiding the annotated support, and neighbouring-star erasing (in place)."""
        n = x.shape[0]; dev = x.device
        sup = tgt[:, 0]
        # distill track: one host copy of the per-image ignore areas and of the support map (the box tests below read it)
        # instead of a host sync per test; same decisions, same rng draws
        igsum = ig.flatten(1).sum(1).cpu() if ig is not None else None
        sup_c = sup.detach().float().cpu()
        for i in range(n):
            if ig is not None and float(igsum[i]) > 0 and rng.random() < 0.25:
                m = ig[i, 0] > 0
                med = x[i].flatten(1).median(1).values
                fill = med[:, None, None] + torch.randn(3, S, S, device=dev) * 0.03
                x[i] = torch.where(m[None], fill.clamp(0, 1), x[i])
                ig[i] = 0; ins[i] = torch.where(m & (ins[i] == -1), torch.zeros_like(ins[i]), ins[i])
            if rng.random() < 0.5:
                for _ in range(int(rng.integers(1, 5))):
                    for _try in range(6):
                        w, h = (int(v) for v in rng.integers(24, 97, 2)); x0 = int(rng.integers(0, S - w)); y0 = int(rng.integers(0, S - h))
                        if float(sup_c[i, y0:y0 + h, x0:x0 + w].mean()) < 0.02:
                            col = torch.from_numpy(rng.uniform(0, 1, 3)).float().to(dev)
                            if rng.random() < 0.5:
                                col = x[i].mean((1, 2))
                            x[i, :, y0:y0 + h, x0:x0 + w] = (col[:, None, None] + torch.randn(3, h, w, device=dev) * 0.04).clamp(0, 1)
                            break
        return x, ins, ig

    def photometric_strong(self, x, rng, native=None):
        n = x.shape[0]; dev = x.device
        def u(a, b): return torch.from_numpy(rng.uniform(a, b, n)).float().to(dev)[:, None, None, None]
        def bern(p): return torch.from_numpy((rng.random(n) < p).astype(np.float32)).to(dev)[:, None, None, None]
        x = x * u(0.65, 1.35)
        x = x * torch.from_numpy(rng.uniform(0.9, 1.1, (n, 3))).float().to(dev)[:, :, None, None]
        m = x.mean((1, 2, 3), keepdim=True); x = (x - m) * u(0.65, 1.35) + m
        gray = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
        x = gray + (x - gray) * u(0.6, 1.4)
        gm = bern(0.12)
        x = gm * gray.expand_as(x) + (1 - gm) * x
        x = x.clamp(0, 1) ** torch.exp(u(math.log(0.75), math.log(1.33)))
        for i in np.nonzero(rng.random(n) < 0.3)[0]:
            r = rng.uniform(0.5, 2.0); ks = int(2 * math.ceil(2 * r) + 1)
            g = torch.exp(-(torch.arange(ks, device=dev) - ks // 2) ** 2 / (2 * r * r)); g = g / g.sum()
            x[i:i + 1] = F.conv2d(F.pad(x[i:i + 1], (ks // 2,) * 4, mode="replicate"), (g[:, None] * g[None]).expand(3, 1, ks, ks).contiguous(), groups=3)
        x = x + torch.randn_like(x) * u(0.0, 0.04)
        x = x.clamp(0, 1)
        sel = np.nonzero(rng.random(n) < 0.3)[0]
        if len(sel):
            from torchvision.io import encode_jpeg, decode_jpeg
            q = int(rng.integers(25, 86))
            enc = encode_jpeg(list((x[sel] * 255).round().to(torch.uint8)), quality=q)
            dec = decode_jpeg([e.cpu() for e in enc], device=dev)
            x[sel] = torch.stack(dec).float() / 255
        return self._degrade(x, rng, native)

    def warp(self, x, A, t, mode="bilinear"):
        """x (N,C,S,S) float; forward map p_out = A (p_in - c) + c + t."""
        c = (S - 1) / 2
        Ai = torch.from_numpy(np.linalg.inv(A)).float().to(self.device)
        tt = torch.from_numpy(t).float().to(self.device)
        pin = torch.einsum("nij,hwj->nhwi", Ai, self.grid - c) - torch.einsum("nij,nj->ni", Ai, tt)[:, None, None] + c
        g = (2 * pin + 1) / S - 1
        return F.grid_sample(x, g, mode=mode, padding_mode="zeros", align_corners=False)

    def dense(self, u8, inst, ign, A, t):
        """u8 (N,10,S,S) uint8 GPU, inst (N,S,S) int8, ign (N,1,S,S) float -> target (N,10,S,S), inst (N,S,S) long, ignore."""
        u = u8.float() / 255
        sup = u[:, 0:1]
        vec = (u8[:, 2:4].float() / 127.5 - 1) * sup
        prog = u[:, 4:5] * sup
        stack = torch.cat([sup, u[:, 1:2], vec, prog, u[:, 5:10]], 1)
        w = self.warp(stack, A, t)
        ws = w[:, 0:1]
        sup_o = (ws >= 0.5).float()
        At = torch.from_numpy(A).float().to(self.device)
        v = torch.einsum("nij,njhw->nihw", At, w[:, 2:4] / ws.clamp(min=1e-3))
        v = v / v.norm(dim=1, keepdim=True).clamp(min=1e-6) * sup_o
        pr = (w[:, 4:5] / ws.clamp(min=1e-3)).clamp(0, 1) * sup_o
        cl = w[:, 1:2] * sup_o
        tgt = torch.cat([sup_o, cl, v, pr, w[:, 5:10].clamp(0, 1)], 1)
        ins = self.warp(inst[:, None].float(), A, t, mode="nearest")[:, 0].round().long()
        ig = self.warp(ign, A, t, mode="nearest") if ign is not None else torch.zeros_like(sup_o)
        ig = ig * (sup_o <= 0).float()                       # never ignore the annotated star
        ins = torch.where((ig[:, 0] > 0) & (ins == 0), torch.full_like(ins, -1), ins)
        return tgt, ins, ig

    def photometric(self, x, rng, native=None):
        if self.profile == "strong":
            return self.photometric_strong(x, rng, native)
        n = x.shape[0]; dev = x.device
        def u(a, b): return torch.from_numpy(rng.uniform(a, b, n)).float().to(dev)[:, None, None, None]
        def bern(p): return torch.from_numpy((rng.random(n) < p).astype(np.float32)).to(dev)[:, None, None, None]
        x = x * u(0.82, 1.18)
        m = x.mean((1, 2, 3), keepdim=True); x = (x - m) * u(0.82, 1.18) + m
        gray = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
        x = gray + (x - gray) * u(0.8, 1.2)
        gm = bern(0.08)
        x = gm * gray.expand_as(x) + (1 - gm) * x
        x = x.clamp(0, 1) ** u(0.85, 1.15)
        # blur p 0.15 (radius <= 1) and noise std 0.015 (Hydra's moderate profile)
        bm = bern(0.15)
        if bm.any():
            k = torch.tensor([0.25, 0.5, 0.25], device=dev)
            xb = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), (k[:, None] * k[None]).expand(3, 1, 3, 3).contiguous(), groups=3)
            x = bm * xb + (1 - bm) * x
        x = x + torch.randn_like(x) * 0.015
        return self._degrade(x, rng, native)

    def _degrade(self, x, rng, native):
        n = x.shape[0]; dev = x.device
        # USB degradation (p 0.4 on natively >= 384 px crops): blur, crush to 96-256 px, noise, contrast/brightness, gray
        if native is not None and self.degrade_p > 0:
            sel = np.nonzero((native >= 384) & (rng.random(n) < self.degrade_p))[0]
            for i in sel:
                xi = x[i:i + 1]
                if rng.random() < 0.7:
                    r = rng.uniform(0.5, 2.5); ks = int(2 * math.ceil(2 * r) + 1)
                    g = torch.exp(-(torch.arange(ks, device=dev) - ks // 2) ** 2 / (2 * r * r)); g = g / g.sum()
                    xi = F.conv2d(F.pad(xi, (ks // 2,) * 4, mode="replicate"), (g[:, None] * g[None]).expand(3, 1, ks, ks).contiguous(), groups=3)
                sn = int(rng.uniform(96, 256))
                xi = F.interpolate(xi, size=(sn, sn), mode="bilinear", align_corners=False, antialias=True)
                xi = xi + torch.randn_like(xi) * rng.uniform(0.005, 0.03)
                xi = F.interpolate(xi.clamp(0, 1), size=(S, S), mode="bilinear", align_corners=False)
                if rng.random() < 0.6:
                    mi = xi.mean(); xi = (xi - mi) * rng.uniform(0.45, 0.85) + mi
                if rng.random() < 0.6:
                    xi = xi * rng.uniform(0.55, 0.95)
                if rng.random() < 0.5:
                    xi = (0.299 * xi[:, 0:1] + 0.587 * xi[:, 1:2] + 0.114 * xi[:, 2:3]).expand(-1, 3, -1, -1)
                x[i:i + 1] = xi
        return x.clamp(0, 1)


def build_targets(arm_lists, n64=64, min_len=8.0):
    """per crop list of (P,2) transformed dense arms -> per crop (gt64 (G,64,2), mid (G,2), tip (G,2))."""
    out = []
    for arms in arm_lists:
        g64 = []
        for p in arms:
            p = _longest_inside(p)
            if len(p) < 3 or arclen(p) < min_len:
                continue
            g64.append(resample(p, n64))
        g64 = np.asarray(g64, np.float32).reshape(-1, n64, 2)
        out.append(g64)
    return out


def heat_target(mids_list, Gw, device, sigma=1.0):
    cell = S / Gw
    ys, xs = torch.meshgrid(torch.arange(Gw, device=device, dtype=torch.float32), torch.arange(Gw, device=device, dtype=torch.float32), indexing="ij")
    out = torch.zeros(len(mids_list), Gw, Gw, device=device)
    for i, m in enumerate(mids_list):
        if len(m) == 0:
            continue
        c = torch.from_numpy(np.clip(np.round((m + 0.5) / cell - 0.5), 0, Gw - 1)).float().to(device)
        d = (xs[None] - c[:, 0, None, None]) ** 2 + (ys[None] - c[:, 1, None, None]) ** 2
        out[i] = torch.exp(-d / (2 * sigma ** 2)).max(0).values
    return out


def heat_target_batched(mids_list, Gw, device, sigma=1.0):
    """= heat_target with one host->device copy for all centres (instead of one per image)."""
    cell = S / Gw
    ys, xs = torch.meshgrid(torch.arange(Gw, device=device, dtype=torch.float32), torch.arange(Gw, device=device, dtype=torch.float32), indexing="ij")
    out = torch.zeros(len(mids_list), Gw, Gw, device=device)
    n = [len(m) for m in mids_list]
    if sum(n) == 0:
        return out
    call = torch.from_numpy(np.concatenate([np.clip(np.round((m + 0.5) / cell - 0.5), 0, Gw - 1) for m in mids_list if len(m)]).astype(np.float32)).to(device)
    o = 0
    for i, k in enumerate(n):
        if k == 0:
            continue
        c = call[o:o + k]; o += k
        d = (xs[None] - c[:, 0, None, None]) ** 2 + (ys[None] - c[:, 1, None, None]) ** 2
        out[i] = torch.exp(-d / (2 * sigma ** 2)).max(0).values
    return out
