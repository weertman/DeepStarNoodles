"""Train data for stage 0: decoded crops in RAM, GPU affine + photometric augmentation, arm targets."""
from __future__ import annotations
import json, math
from multiprocessing import Pool
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from fused0 import B, S, G, resample, arclen

DATA = B / "data"


def _load(path):
    return np.asarray(Image.open(path).convert("RGB"))


def load_split(split, procs=12):
    rows = [json.loads(l) for l in open(DATA / f"{split}.jsonl")]
    with Pool(procs) as p:
        imgs = p.map(_load, [DATA / r["image"] for r in rows], chunksize=16)
    imgs = np.stack(imgs)
    arms = [[resample(np.asarray(g, np.float64), max(2, int(math.ceil(arclen(np.asarray(g, float)))) + 1)) for g in r["arms_gt"]] for r in rows]
    ign = {}
    for i, r in enumerate(rows):
        if r.get("ignore"):
            m = Image.new("L", (S, S), 0); d = ImageDraw.Draw(m)
            for poly in r["ignore"]:
                if len(poly) >= 3:
                    d.polygon([tuple(map(float, p)) for p in poly], fill=1)
            ign[i] = np.asarray(m, np.uint8)
    return rows, imgs, arms, ign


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
    def __init__(self, device, rot=180.0, scale=(0.85, 1.15), trans=16.0, hflip=0.5, photometric=True):
        self.device = device; self.rot = rot; self.scale = scale; self.trans = trans; self.hflip = hflip; self.photo = photometric
        ys, xs = torch.meshgrid(torch.arange(S, device=device, dtype=torch.float32), torch.arange(S, device=device, dtype=torch.float32), indexing="ij")
        self.grid = torch.stack([xs, ys], -1)                     # (S,S,2) output pixel coords

    def params(self, n, rng):
        th = np.deg2rad(rng.uniform(-self.rot, self.rot, n)); s = rng.uniform(*self.scale, n)
        fl = rng.random(n) < self.hflip; t = rng.uniform(-self.trans, self.trans, (n, 2))
        A = np.zeros((n, 2, 2))
        for i in range(n):
            R = np.array([[math.cos(th[i]), -math.sin(th[i])], [math.sin(th[i]), math.cos(th[i])]])
            Fm = np.diag([-1.0 if fl[i] else 1.0, 1.0])
            A[i] = s[i] * R @ Fm
        return A, t

    def warp(self, x, A, t, mode="bilinear"):
        """x (N,C,S,S) float; forward map p_out = A (p_in - c) + c + t."""
        c = (S - 1) / 2
        Ai = torch.from_numpy(np.linalg.inv(A)).float().to(self.device)
        tt = torch.from_numpy(t).float().to(self.device)
        pin = torch.einsum("nij,hwj->nhwi", Ai, self.grid - c) - torch.einsum("nij,nj->ni", Ai, tt)[:, None, None] + c
        g = (2 * pin + 1) / S - 1
        return F.grid_sample(x, g, mode=mode, padding_mode="zeros", align_corners=False)

    def photometric(self, x, rng):
        n = x.shape[0]
        def u(a, b): return torch.from_numpy(rng.uniform(a, b, n)).float().to(x.device)[:, None, None, None]
        x = x * u(0.82, 1.18)
        m = x.mean((1, 2, 3), keepdim=True); x = (x - m) * u(0.82, 1.18) + m
        gray = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
        x = gray + (x - gray) * u(0.8, 1.2)
        gm = torch.from_numpy((rng.random(n) < 0.08).astype(np.float32)).to(x.device)[:, None, None, None]
        x = gm * gray.expand_as(x) + (1 - gm) * x
        x = x.clamp(0, 1) ** u(0.85, 1.15)
        return x.clamp(0, 1)


def build_targets(arm_lists, n64=64, min_len=8.0):
    """arm_lists: per crop list of (P,2) transformed dense arms -> per crop (gt64 (G,64,2), mid (G,2))."""
    out = []
    for arms in arm_lists:
        g64, mids = [], []
        for p in arms:
            p = _longest_inside(p)
            if len(p) < 3 or arclen(p) < min_len:
                continue
            g64.append(resample(p, n64)); mids.append(resample(p, 3)[1])
        out.append((np.asarray(g64, np.float32).reshape(-1, n64, 2), np.asarray(mids, np.float32).reshape(-1, 2)))
    return out


def heat_target(mids_list, device, sigma=1.0):
    ys, xs = torch.meshgrid(torch.arange(G, device=device, dtype=torch.float32), torch.arange(G, device=device, dtype=torch.float32), indexing="ij")
    out = torch.zeros(len(mids_list), G, G, device=device)
    for i, m in enumerate(mids_list):
        if len(m) == 0:
            continue
        c = torch.from_numpy(np.clip(np.round((m - 1.5) / 4), 0, G - 1)).float().to(device)
        d = (xs[None] - c[:, 0, None, None]) ** 2 + (ys[None] - c[:, 1, None, None]) ** 2
        out[i] = torch.exp(-d / (2 * sigma ** 2)).max(0).values
    return out
