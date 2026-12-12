"""Shared pieces of the selftrain_tc candidate: frozen H9 forward that exposes the inputs of H9's score branch, the
trainable score branch run on those cached inputs, NMS / polylines, val scoring.

H9's score for proposal k is a function of (a) features sampled along its FINAL curve from the frozen maps
[p4, act, p8] (243 channels x 32 points), (b) the final control points, seed position, seed heat and seed type of
all 64 proposals (cross-arm attention in arm.sref).  With trunk / neck / dense heads / arm.init / arm.refine frozen,
(a) and (b) are fixed per image, so they are computed once (frozen_forward) and the trainable branch
(arm.sref minus its unused offset head, arm.score) is re-run on them (ScoreBranch).  bf16 storage of (a) is lossless
w.r.t. the original: under autocast the sref input Linear casts its fp32 input to bf16 anyway.
"""
import copy, json, sys
from pathlib import Path
import numpy as np, torch
import torch.nn as nn
import torch.nn.functional as F

CODE = Path("$CAMPAIGN/ours_hc/fused/ssl/code")
H9_CKPT = Path("$CAMPAIGN/ours_hc/fused/ssl/best/h9_b_hydra640_ft16_ep016.pt")
sys.path.insert(0, str(CODE))
from net import FusedNet, net_kwargs, sample, bspline_basis, S  # noqa: E402

HERE = Path(__file__).resolve().parent
TAU, NMS = 0.31, 5.0
K, P, CF = 64, 32, 243


def load_h9(device, ckpt=H9_CKPT):
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    net = FusedNet(sd["args"]["trunk"], pretrained=False, **net_kwargs(sd["args"]))
    net.load_state_dict(sd["model"]); net.to(device).eval()
    net = net.to(memory_format=torch.channels_last)
    for p in net.parameters():
        p.requires_grad_(False)
    return net, sd


@torch.no_grad()
def frozen_forward(net, x):
    """x (N,3,512,512) float 0..1 (cuda) -> dict of the score-branch inputs + H9's own prob (eval, bf16 autocast,
    channels_last: the same setup as best/predictor.py)."""
    x = x.contiguous(memory_format=torch.channels_last)
    arm = net.arm
    with torch.autocast("cuda", dtype=torch.bfloat16):
        p4, p8, raw18, al = net.dense(x)
        maps, ctx, _ = net.arm_inputs(p4, p8, raw18, al)
        anc, heatv, pt = net.proposals(al, raw18)
        m = torch.ones(anc.shape[:2], dtype=torch.bool, device=x.device)
        st, sc = arm(maps, ctx, anc, heatv, pt, m)          # reference score (full original path)
        ctrl = st[-1]
        pts = torch.einsum("pm,nkmc->nkpc", arm.Bp, ctrl.detach())
        f = torch.cat([sample(mm, pts) for mm in maps], -1)  # sref input features (same call as Refine.forward)
    return dict(f=f.to(torch.bfloat16), ctrl=ctrl.float(), anc=anc.float(), hv=heatv.float(), pt=pt.float(),
                p_ref=torch.sigmoid(sc.float()))


class ScoreBranch(nn.Module):
    """arm.sref (without its unused offset head) + arm.score, run on cached inputs."""
    def __init__(self, arm):
        super().__init__()
        self.sref = copy.deepcopy(arm.sref); self.score = copy.deepcopy(arm.score)
        self.sref.out = None                                   # offsets of the score block are discarded by H9
        self.register_buffer("Bp", arm.Bp.clone())

    def forward(self, f, ctrl, anc, hv_raw, pt):
        R = self.sref
        N, Kk = ctrl.shape[:2]
        hv = hv_raw / 4
        pts = torch.einsum("pm,nkmc->nkpc", self.Bp, ctrl)
        t = torch.linspace(0, 1, P, device=f.device).expand(N, Kk, P)[..., None]
        rel = (pts - anc[:, :, None]) / 64
        x = torch.cat([f.float(), rel, pts / S - 0.5, t], -1)
        x = R.inp(x).reshape(N * Kk, P, -1).transpose(1, 2)
        x = R.blocks(x)
        tok = x.mean(-1).reshape(N, Kk, -1) + R.geo(torch.cat([((ctrl - anc[:, :, None]) / 64).flatten(2), hv[..., None], pt[..., None]], -1))
        q = R.ln1(tok)
        a, _ = R.attn(q, q, q, need_weights=False)            # mask is all-true at inference -> no key padding
        tok = tok + a
        tok = tok + R.ffn(R.ln2(tok))
        sin = torch.cat([tok, hv[..., None], pt[..., None]], -1)
        return self.score(sin)[..., 0]

    def logits(self, f, ctrl, anc, hv, pt):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.forward(f, ctrl, anc, hv, pt).float()


def merged_state(sd_h9, branch):
    """Full H9 state dict with the fine-tuned score branch written in (for the deployable checkpoint)."""
    st = {k: v.clone() for k, v in sd_h9["model"].items()}
    for k, v in branch.sref.state_dict().items():
        st["arm.sref." + k] = v.detach().cpu().clone()
    for k, v in branch.score.state_dict().items():
        st["arm.score." + k] = v.detach().cpu().clone()
    return st


_B = {}
def basis_t(n, device):
    if (n, device) not in _B:
        _B[(n, device)] = torch.from_numpy(bspline_basis(n)).to(device)
    return _B[(n, device)]


@torch.no_grad()
def nms_keep(ctrl, p, tau=TAU, radius=NMS):
    """Predictor._core threshold + greedy Chamfer NMS (batched, torch). ctrl (N,K,10,2), p (N,K) -> keep (N,K)."""
    N, Kk = p.shape
    keep = p >= tau
    if radius <= 0:
        return keep
    p32 = torch.einsum("pm,nkmc->nkpc", basis_t(32, ctrl.device), ctrl)
    D = torch.cdist(p32.reshape(N, Kk * 32, 2), p32.reshape(N, Kk * 32, 2)).reshape(N, Kk, 32, Kk, 32)
    m = D.min(4).values.mean(2)
    close = (0.5 * (m + m.transpose(1, 2))) <= radius
    order = torch.argsort(p.masked_fill(~keep, -1), 1, descending=True)
    close = torch.gather(torch.gather(close, 1, order[:, :, None].expand(-1, -1, Kk)), 2, order[:, None, :].expand(-1, Kk, -1))
    ks = torch.gather(keep, 1, order)
    for i in range(Kk):
        sup = close[:, i] & ks[:, i:i + 1]
        sup[:, :i + 1] = False
        ks = ks & ~sup
    return torch.zeros_like(keep).scatter(1, order, ks)


@torch.no_grad()
def polylines(ctrl, keep, n=100):
    pts = torch.einsum("pm,nkmc->nkpc", basis_t(n, ctrl.device), ctrl).double().cpu().numpy()
    kk = keep.cpu().numpy()
    return [[pts[i, k] for k in np.nonzero(kk[i])[0]] for i in range(len(kk))]


def _match_rows(args):
    sys.path.insert(0, "$CAMPAIGN/ours_hc")
    import hc
    out = np.zeros((2, 3))
    for gt, dec in args:
        dec = [np.asarray(d, float).reshape(-1, 2) for d in dec]
        out += np.array(hc._match([d for d in dec if len(d) >= 2], [np.asarray(g, float) for g in gt], (8, 4)))
    return out


def val_f1(preds, rows, nproc=8):
    """Paper matcher (ours_hc/hc.score = match_arms, float64, greedy one-to-one, Chamfer <= tol) on all val crops at
    8 and 4 px, pooled P/R/F1 (hc.score arithmetic, rows split over a process pool)."""
    from multiprocessing import get_context
    jobs = [(r["arms_gt"], pl) for r, pl in zip(rows, preds)]
    chunks = [jobs[i::nproc] for i in range(nproc)]
    with get_context("fork").Pool(nproc) as pool:
        tot = sum(pool.map(_match_rows, chunks))
    res = {}
    for t, (tp, fp, fn) in zip((8, 4), tot):
        p, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        res[t] = dict(p=round(p, 4), r=round(rc, 4), f1=round(2 * p * rc / max(p + rc, 1e-9), 4))
    return res
