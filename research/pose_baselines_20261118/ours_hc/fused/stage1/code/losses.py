"""Losses: Hydra's dense loss (imported from the core snapshot, unchanged), a vectorised copy of Hydra's
discriminative embedding loss (same pull/push/reg terms and per-image averaging), anchor focal, arm geometry."""
from __future__ import annotations
import sys
from pathlib import Path
import torch
import torch.nn.functional as F

sys.path.insert(0, "$CAMPAIGN/core_snapshot")
from deepstarnoodles.train import hydra_loss  # noqa: E402  (published Hydra's loss and default weights)


def embedding_loss(E, ins, dv=0.5, dd=1.5, w_reg=1e-3):
    """Same as deepstarnoodles.embedding_loss.discriminative_embedding_loss (delta_v 0.5, delta_d 1.5, w 1/1/1e-3),
    vectorised per image. E (N,D,H,W) float, ins (N,H,W) long (0 bg, -1 ignore)."""
    N, D = E.shape[:2]
    tot = E.new_zeros(())
    for i in range(N):
        lab = ins[i].reshape(-1); sel = lab > 0
        if not bool(sel.any()):
            continue
        e = E[i].reshape(D, -1)[:, sel].t()
        ids, inv = torch.unique(lab[sel], return_inverse=True)
        C = len(ids)
        cnt = torch.bincount(inv, minlength=C).float()
        mu = torch.zeros(C, D, device=E.device, dtype=e.dtype).index_add_(0, inv, e) / cnt[:, None]
        dist = ((e - mu[inv]).pow(2).sum(1) + 1e-12).sqrt()
        h = (dist - dv).clamp(min=0) ** 2
        pull = (torch.zeros(C, device=E.device, dtype=e.dtype).index_add_(0, inv, h) / cnt).mean()
        reg = (mu.pow(2).sum(1) + 1e-12).sqrt().mean()
        if C > 1:
            cd = ((mu[:, None] - mu[None]).pow(2).sum(-1) + 1e-12).sqrt()
            m = (2 * dd - cd).clamp(min=0) ** 2
            eye = torch.eye(C, dtype=torch.bool, device=E.device)
            push = m[~eye].sum() / (C * (C - 1))
        else:
            push = e.new_zeros(())
        tot = tot + pull + push + w_reg * reg
    return tot / max(N, 1)


def focal_heat(logit, tgt, valid):
    p = torch.sigmoid(logit).clamp(1e-4, 1 - 1e-4)
    pos = (tgt >= 0.999).float() * valid
    neg = (1 - pos) * valid
    lp = -((1 - p) ** 2) * torch.log(p) * pos
    ln = -((1 - tgt) ** 4) * (p ** 2) * torch.log(1 - p) * neg
    return (lp.sum() + ln.sum()) / pos.sum().clamp(min=1)


def geo_loss(stages, b64, gt, valid, weights, base_w=2.0):
    """gt (N,K,64,2), valid (N,K) -> weighted loss, per-stage mean Chamfer (px) for logging."""
    tot, chs = 0.0, []
    n = valid.float().sum().clamp(min=1)
    for w, c in zip(weights, stages):
        pts = torch.einsum("pm,nkmc->nkpc", b64, c.float())
        D = torch.cdist(pts.flatten(0, 1), gt.flatten(0, 1))
        ch = 0.5 * (D.min(2).values.mean(1) + D.min(1).values.mean(1)).reshape(valid.shape)
        base = (pts[:, :, 0] - gt[:, :, 0]).norm(dim=-1); tip = (pts[:, :, -1] - gt[:, :, -1]).norm(dim=-1)
        ordl = (pts - gt).norm(dim=-1).mean(-1)
        l = (ch + base_w * base + tip + 0.25 * ordl) / 8
        tot = tot + w * (l * valid).sum() / n
        chs.append(float((ch * valid).sum() / n))
    return tot, chs
