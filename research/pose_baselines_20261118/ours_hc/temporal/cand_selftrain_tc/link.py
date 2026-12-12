"""Proposal-level links between frames for the temporal loss, and between augmented views for the equivariance loss.

LINK (frames a -> b of an unlabelled run):
  1. rigid motion from the teacher's KEPT arms (tau 0.31 + built-in NMS 5 px): the harness / temporal_baseline
     alignment exactly (common.icp on the 2-px-resampled arms in source px, Hungarian Chamfer gate 16 crop px, two
     rigid refits from the links: common.transition's align='icp' branch);
  2. all 64 proposals of a (32-pt curves, source px) moved by that motion, symmetric mean-NN Chamfer to all 64 of b
     (expressed in crop px of the pair), Hungarian on Chamfer + 0.5 * |p_a - p_b| (teacher probs; a <= 0.5 px
     tie-break that pairs near-identical duplicate proposals by rank), link if Chamfer <= gate (4 px).
EQ (views i, j of one frame): curves mapped back to the original crop by the inverse view similarities, symmetric
Chamfer, Hungarian with the same tie-break (H9's probs), link if Chamfer <= 3 px.
"""
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

HARN = Path(__file__).resolve().parent.parent / "harness"
sys.path.insert(0, str(HARN))
from common import icp, hung, rigid_from_links, resample, GATE  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from core import TAU, NMS  # noqa: E402

_B = {}


def basis(n):
    if n not in _B:
        sys.path.insert(0, "$CAMPAIGN/ours_hc/fused/ssl/code")
        from net import bspline_basis
        _B[n] = bspline_basis(n).astype(np.float64)
    return _B[n]


def nms_np(ctrl, p, tau=TAU, radius=NMS):
    c32 = np.einsum("pm,kmc->kpc", basis(32), ctrl)
    K = len(c32); D = cdist(c32.reshape(-1, 2), c32.reshape(-1, 2)).reshape(K, 32, K, 32)
    m = D.min(3).mean(1)
    d = 0.5 * (m + m.T)
    keep = p >= tau
    order = np.argsort(-np.where(keep, p, -1.0), kind="stable")
    for a, i in enumerate(order):
        if not keep[i]:
            continue
        for j in order[a + 1:]:
            if keep[j] and d[i, j] <= radius:
                keep[j] = False
    return keep


def chamfer_all(A, B):
    """A (K,P,2), B (L,Q,2) -> (K,L) symmetric mean-NN Chamfer."""
    D = cdist(A.reshape(-1, 2), B.reshape(-1, 2)).reshape(A.shape[0], A.shape[1], B.shape[0], B.shape[1])
    return 0.5 * (D.min(3).mean(1) + D.min(1).mean(2))


def to_src(pts, crop):
    return pts * (crop["side"] / 512.0) + np.array([crop["left"], crop["top"]])


def rigid(A_arms, B_arms, sc):
    """common.transition's alignment (align='icp'); arms in source px; returns R, t."""
    R, t = np.eye(2), np.zeros(2)
    if not A_arms or not B_arms:
        return R, t
    R, t = icp(np.concatenate(A_arms), np.concatenate(B_arms))
    L, _ = hung([a @ R.T + t for a in A_arms], B_arms, GATE * sc)
    for _ in range(2):
        if not L:
            break
        rt = rigid_from_links(A_arms, B_arms, L)
        if rt is None:
            break
        R, t = rt
        L, _ = hung([a @ R.T + t for a in A_arms], B_arms, GATE * sc)
    return R, t


def link_pair(ca, cb, pa, pb, crop_a, crop_b, gate=4.0, tie=0.5):
    """ctrl (64,10,2) and teacher probs (64,) of frames a, b -> link (64,) index into b or -1, and the rigid fit."""
    sc = 0.5 * (crop_a["side"] + crop_b["side"]) / 512.0
    B100 = basis(100)
    ka, kb = nms_np(ca, pa), nms_np(cb, pb)
    Aa = [resample(to_src(B100 @ ca[k], crop_a), 2.0) for k in np.nonzero(ka)[0]]
    Ab = [resample(to_src(B100 @ cb[k], crop_b), 2.0) for k in np.nonzero(kb)[0]]
    R, t = rigid(Aa, Ab, sc)
    B32 = basis(32)
    qa = to_src(np.einsum("pm,kmc->kpc", B32, ca), crop_a) @ R.T + t
    qb = to_src(np.einsum("pm,kmc->kpc", B32, cb), crop_b)
    C = chamfer_all(qa, qb) / sc
    r, c = linear_sum_assignment(C + tie * np.abs(pa[:, None] - pb[None, :]))
    out = np.full(len(ca), -1, np.int16)
    ok = C[r, c] <= gate
    out[r[ok]] = c[ok]
    return out, C[r[ok], c[ok]].mean() if ok.any() else np.nan


def inv_sim(T):
    A = np.linalg.inv(T[:, :2].astype(np.float64))
    return np.concatenate([A, (-A @ T[:, 2])[:, None]], 1)


def link_views(ci, cj, Ti, Tj, pi, pj, gate=3.0, tie=0.5):
    B32 = basis(32)
    Ii, Ij = inv_sim(Ti), inv_sim(Tj)
    qi = np.einsum("pm,kmc->kpc", B32, ci) @ Ii[:, :2].T + Ii[:, 2]
    qj = np.einsum("pm,kmc->kpc", B32, cj) @ Ij[:, :2].T + Ij[:, 2]
    C = chamfer_all(qi, qj)
    r, c = linear_sum_assignment(C + tie * np.abs(pi[:, None] - pj[None, :]))
    out = np.full(len(ci), -1, np.int16)
    ok = C[r, c] <= gate
    out[r[ok]] = c[ok]
    return out
