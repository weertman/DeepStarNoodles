"""ens_vote: cross-model existence vote. H9 proposal scores fused with matched D4 proposal scores.

Single-frame and causal (each frame uses only its own H9 + D4 internals). Stackable: `fused_candidates(frame)` returns
every candidate with its fused z-score, so a temporal filter (hysteresis / HMM) can threshold z_f instead of the H9 score.

Per frame (spec of the workflow, candidate "ens_vote"):
  H9 candidates  : score >= 0.05, then symmetric greedy NMS at 5 px (H9's own nms_m, i.e. the built-in NMS at low tau)
  D4 candidates  : score >= 0.05, then symmetric greedy NMS at D4's radius (5 px, fused/distill/best/config.json)
  match          : Hungarian on symmetric mean-NN Chamfer of 32-sample curves, gate m px
  z              : logit(clip(s, 1e-4, 1-1e-4)) - logit(tau_model)       (tau_H9 0.31, tau_D4 0.24 from the configs)
  fused          : z_f = w z_H9 + (1-w) z_D4 ;  z_D4 = z_miss if the H9 candidate has no D4 match
  D4-only        : unmatched D4 candidates with z_D4 > 0 get z_f = (1-w) z_D4 + w z_miss (only when add_d4)
  keep           : z_f >= theta, then symmetric NMS at 5 px over the kept set in z_f order
  geometry       : the H9 curve (default) / D4 curve for D4-only;  geom='avg' averages matched control points
                   when their Chamfer < avg_gate px.
Identity check: w=1, theta=0 reproduces raw H9 exactly (tested in sweep.py).

Usage with the harness:
  run_postproc.py --module cand.py --name ens_vote --base h9 --internals --kwargs '{"w":0.65,...}'
  (D4 internals are read from harness/cache/d4/ by uid; a missing uid raises.)
"""
import json, sys
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

H = Path('$CAMPAIGN/ours_hc/temporal/harness')
sys.path.insert(0, str(H))
from api import basis  # noqa: E402

FUSED = Path('$CAMPAIGN/ours_hc/fused')
CFG_H9 = json.loads((FUSED / 'ssl' / 'best' / 'config.json').read_text())
CFG_D4 = json.loads((FUSED / 'distill' / 'best' / 'config.json').read_text())
TAU_H9, TAU_D4 = float(CFG_H9['tau']), float(CFG_D4['tau'])
NMS_H9, NMS_D4 = float(CFG_H9['nms']), float(CFG_D4['nms'])
D4_KEYS = ('ctrl', 'score', 'nms_m')
DEFAULTS = dict(w=0.65, theta=0.0, z_miss=-2.0, add_d4=False, m=6.0, geom='h9', avg_gate=4.0, cand_tau=0.05,
                final_nms=5.0, pseudo_dir='pseudo')


def logit(s):
    s = np.clip(np.asarray(s, np.float64), 1e-4, 1 - 1e-4)
    return np.log(s) - np.log1p(-s)


def z_of(s, tau):
    return logit(s) - float(logit(tau))


# ------------------------------------------------------------------ D4 internals by uid
@lru_cache(None)
def _d4_file(path):
    z = np.load(path)
    idx = {str(u): k for k, u in enumerate(z['uid'])}
    return idx, {k: z[k] for k in D4_KEYS}


def d4_path(ctx, pseudo_dir='pseudo'):
    c = H / 'cache' / 'd4'
    if ctx['kind'] == 'pseudo':
        return str(c / f'{pseudo_dir}_internals.npz')
    if ctx['kind'] == 'val':
        return str(c / 'val_internals.npz')
    return str(c / 'clips' / f"{ctx['name']}_internals.npz")


def attach_d4(frames, ctx, pseudo_dir='pseudo'):
    """Adds f['d4'] = {ctrl, score, nms_m} for every frame (fails loudly on a missing uid)."""
    idx, arr = _d4_file(d4_path(ctx, pseudo_dir))
    for f in frames:
        if f['uid'] not in idx:
            raise KeyError(f"uid {f['uid']} missing from D4 cache {d4_path(ctx, pseudo_dir)}")
        k = idx[f['uid']]
        f['d4'] = {key: v[k] for key, v in arr.items()}
    return frames


# ------------------------------------------------------------------ geometry helpers
def _curves(ctrl, n):
    return np.einsum('pm,kmc->kpc', basis(n), np.asarray(ctrl, np.float64))


def chamfer_mat(A, B):
    """Symmetric mean-NN Chamfer between every curve of A (Ka,n,2) and B (Kb,n,2)."""
    if len(A) == 0 or len(B) == 0:
        return np.zeros((len(A), len(B)))
    d = np.sqrt(((A[:, None, :, None, :] - B[None, :, None, :, :]) ** 2).sum(-1))   # Ka,Kb,n,n
    return 0.5 * (d.min(3).mean(2) + d.min(2).mean(2))


def greedy_nms(order, D, radius, keep0=None):
    """Greedy NMS: order = indices by decreasing priority, D = symmetric distance matrix. Returns kept indices."""
    keep = np.ones(len(D), bool) if keep0 is None else keep0.copy()
    out = []
    for a, i in enumerate(order):
        if not keep[i]:
            continue
        out.append(i)
        for j in order[a + 1:]:
            if keep[j] and D[i, j] <= radius:
                keep[j] = False
    return out


def model_cands(score, nms_m, tau, radius):
    """Indices surviving score >= tau and the built-in symmetric NMS (mirrors diag_predictor.nms_keep 'sym')."""
    score = np.asarray(score, np.float64)
    keep0 = score >= tau
    d = 0.5 * (nms_m.astype(np.float64) + nms_m.astype(np.float64).T)
    order = np.argsort(-np.where(keep0, score, -1.0), kind='stable')
    return np.array(greedy_nms(order, d, radius, keep0), int)


# ------------------------------------------------------------------ per-frame fused candidates
def frame_pre(f, m=6.0, cand_tau=0.05):
    """Everything that does not depend on w / theta / z_miss: candidates, z's, the match and distance matrices."""
    hi = model_cands(f['score'], f['nms_m'], cand_tau, NMS_H9)
    d4 = f['d4']
    di = model_cands(d4['score'], d4['nms_m'], cand_tau, NMS_D4)
    ch, cd = f['ctrl'][hi].astype(np.float64), d4['ctrl'][di].astype(np.float64)
    h32, d32 = _curves(ch, 32), _curves(cd, 32)
    C = chamfer_mat(h32, d32)
    mh = np.full(len(hi), -1); mc = np.full(len(hi), np.inf)
    if len(hi) and len(di):
        cost = np.where(C <= m, C, 1e6)
        r, c = linear_sum_assignment(cost)
        for a, b in zip(r, c):
            if C[a, b] <= m:
                mh[a] = b; mc[a] = C[a, b]
    zh = z_of(np.asarray(f['score'])[hi], TAU_H9); zd = z_of(np.asarray(d4['score'])[di], TAU_D4)
    # distances among the union [H9 cands | D4 cands] for the final NMS (built-in nms_m within a model)
    nh = len(hi)
    U = np.zeros((nh + len(di), nh + len(di)))
    mH = f['nms_m'].astype(np.float64); mD = d4['nms_m'].astype(np.float64)
    U[:nh, :nh] = 0.5 * (mH[np.ix_(hi, hi)] + mH[np.ix_(hi, hi)].T)
    U[nh:, nh:] = 0.5 * (mD[np.ix_(di, di)] + mD[np.ix_(di, di)].T)
    U[:nh, nh:] = C; U[nh:, :nh] = C.T
    return dict(hi=hi, di=di, mh=mh, mc=mc, zh=zh, zd=zd, U=U, ch=ch, cd=cd)


def fuse(pre, w=0.65, z_miss=-2.0, add_d4=False):
    """Fused z for the union [H9 cands | D4 cands]; D4 cands that are matched or not admissible get -inf."""
    nh, nd = len(pre['hi']), len(pre['di'])
    zdm = np.array([pre['zd'][b] if b >= 0 else z_miss for b in pre['mh']], np.float64)
    zf = np.full(nh + nd, -np.inf)
    zf[:nh] = w * pre['zh'] + (1 - w) * zdm
    if add_d4 and nd:
        matched = set(int(b) for b in pre['mh'] if b >= 0)
        for b in range(nd):
            if b not in matched and pre['zd'][b] > 0:
                zf[nh + b] = (1 - w) * pre['zd'][b] + w * z_miss
    return zf


def cand_ctrl(pre, u, geom='h9', avg_gate=4.0):
    """Control points (10,2) of union candidate u: the H9 curve, the D4 curve for D4-only candidates, or (geom='avg')
    the mean of matched H9 and D4 control points when their Chamfer < avg_gate (D4 flipped if it runs tip->base)."""
    nh = len(pre['hi'])
    if u >= nh:
        return pre['cd'][u - nh]
    c = pre['ch'][u]; b = pre['mh'][u]
    if geom == 'avg' and b >= 0 and pre['mc'][u] < avg_gate:
        cd = pre['cd'][b]
        if np.linalg.norm(cd[0] - c[0]) + np.linalg.norm(cd[-1] - c[-1]) > \
                np.linalg.norm(cd[-1] - c[0]) + np.linalg.norm(cd[0] - c[-1]):
            cd = cd[::-1]
        c = 0.5 * (c + cd)
    return c


def geometry(pre, sel, geom='h9', avg_gate=4.0, npts=100):
    return [basis(npts) @ cand_ctrl(pre, u, geom, avg_gate) for u in sel]


def select(pre, zf, theta=0.0, final_nms=5.0):
    """Indices into the union kept by z_f >= theta + symmetric NMS in z_f order."""
    keep0 = zf >= theta
    order = np.argsort(-np.where(keep0, zf, -np.inf), kind='stable')
    return greedy_nms(order, pre['U'], final_nms, keep0)


def fused_candidates(frame, **kw):
    """For stacking (byte_hyst / tube_hmm): all candidates with their fused z (theta scale), 100-pt curves, source.
    frame must carry H9 internals and frame['d4'] (attach_d4). Returns dict(z, curves, src, pre) with src 0 = H9 matched,
    1 = H9 unmatched, 2 = D4-only; candidates with z = -inf (inadmissible D4) are dropped."""
    k = {**DEFAULTS, **kw}
    pre = frame_pre(frame, k['m'], k['cand_tau'])
    zf = fuse(pre, k['w'], k['z_miss'], k['add_d4'])
    ok = np.where(np.isfinite(zf))[0]
    nh = len(pre['hi'])
    src = np.array([0 if (u < nh and pre['mh'][u] >= 0) else 1 if u < nh else 2 for u in ok], int)
    return dict(idx=ok, z=zf[ok], curves=geometry(pre, ok, k['geom'], k['avg_gate']), src=src, pre=pre, zf_all=zf)


def fused_score(frame, **kw):
    """Fused z-score per candidate (see fused_candidates); thin alias required by the spec."""
    return fused_candidates(frame, **kw)


def process_frame(f, **kw):
    k = {**DEFAULTS, **kw}
    pre = frame_pre(f, k['m'], k['cand_tau'])
    zf = fuse(pre, k['w'], k['z_miss'], k['add_d4'])
    sel = select(pre, zf, k['theta'], k['final_nms'])
    return geometry(pre, sel, k['geom'], k['avg_gate'])


def process(frames, ctx, **kw):
    k = {**DEFAULTS, **kw}
    attach_d4(frames, ctx, k['pseudo_dir'])
    return [process_frame(f, **k) for f in frames]
