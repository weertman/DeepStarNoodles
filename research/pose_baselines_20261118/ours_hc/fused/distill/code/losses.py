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


# ---------------------------------------------------------------- distill track: same math, fewer host syncs
# (GPU1 is time-sliced against another user's job; every host sync drains our queue and hands the GPU over, so the
#  per-sample loops below were the main cost of a step. Each function equals its loop version up to summation order.)
NDUMP = 4096


def embedding_loss_batched(E, ins, kmax, dv=0.5, dd=1.5, w_reg=1e-3):
    """= embedding_loss (Hydra's discriminative loss, per-image averaged) without per-image torch.unique / host syncs.
    Cluster sums by scatter_add over all pixels; background / ignore pixels go to NDUMP spread-out dump bins (weight 0)
    so the atomics do not pile onto one address. E (N,D,H,W) float, ins (N,H,W) (0 bg, -1 ignore, k>0 arm k),
    kmax >= the largest arm id in the batch (known on the host from the int8 instance cache).
    Timed fwd+bwd at batch 16 on the shared GPU1: loop version 613 ms, this 36 ms (scratch/emb_variants.py)."""
    N, D = E.shape[:2]; HW = E.shape[2] * E.shape[3]
    lab = ins.reshape(N, -1).long(); sel = lab > 0; sf = sel.to(E.dtype)
    dump = kmax + 1 + (torch.arange(HW, device=E.device) % NDUMP)[None].expand(N, -1)
    idx = torch.where(sel, lab, dump); K2 = kmax + 1 + NDUMP
    e = E.reshape(N, D, -1).transpose(1, 2)                                            # (N,HW,D)
    cnt = torch.zeros(N, K2, device=E.device, dtype=E.dtype).scatter_add_(1, idx, sf)[:, :kmax + 1]
    sums = torch.zeros(N, K2, D, device=E.device, dtype=E.dtype).scatter_add_(1, idx[..., None].expand(-1, -1, D), e * sf[..., None])[:, :kmax + 1]
    present = cnt > 0
    mu = sums / cnt.clamp(min=1)[..., None]
    mu2 = torch.cat([mu, torch.zeros(N, NDUMP, D, device=E.device, dtype=E.dtype)], 1)
    dist = ((e - torch.gather(mu2, 1, idx[..., None].expand(-1, -1, D))).pow(2).sum(-1) + 1e-12).sqrt()
    h = (dist - dv).clamp(min=0) ** 2 * sf
    pull_c = torch.zeros(N, K2, device=E.device, dtype=E.dtype).scatter_add_(1, idx, h)[:, :kmax + 1] / cnt.clamp(min=1)
    C = present.sum(1).to(E.dtype); pf = present.to(E.dtype)
    pull = (pull_c * pf).sum(1) / C.clamp(min=1)
    reg = (((mu.pow(2).sum(-1) + 1e-12).sqrt()) * pf).sum(1) / C.clamp(min=1)
    cd = ((mu[:, :, None] - mu[:, None]).pow(2).sum(-1) + 1e-12).sqrt()
    m = (2 * dd - cd).clamp(min=0) ** 2
    eye = torch.eye(kmax + 1, dtype=torch.bool, device=E.device)[None]
    pm = (present[:, :, None] & present[:, None, :] & ~eye).to(E.dtype)
    push = (m * pm).sum((1, 2)) / (C * (C - 1)).clamp(min=1)
    return torch.where(C > 0, pull + push + w_reg * reg, torch.zeros_like(C)).sum() / max(N, 1)


def geo_loss_t(stages, b64, gt, valid, weights, base_w=2.0):
    """= geo_loss, but the per-stage Chamfer values for logging stay on the GPU (no float())."""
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
        chs.append((ch.detach() * valid).sum() / n)
    return tot, chs
