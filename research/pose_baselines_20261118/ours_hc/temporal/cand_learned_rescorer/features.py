"""Per-candidate features for the learned temporal rescorer (no ground truth is read here).

Candidates of a frame = H9 proposals with score >= TAU_C (0.08) that survive symmetric NMS at 5 px (the built-in
rule, CPU replica nms_keep of the diagnosis wrapper). Because NMS runs in score order, every arm H9 keeps at its own
tau 0.31 is a candidate, so `score >= 0.31` on the candidates reproduces raw H9 exactly.

Feature groups (column names in COLS[group]):
  sf   single-frame H9 evidence: score, logit, seed logit hv, seed type, rank among candidates, nearest higher-scored
       candidate distances (nms_m both directions) and its score, arc length, total turning, support / centreline /
       anchor_logit / tip_logit sampled along the curve (+ centreline min, tip_logit at the tip), base / tip distance
       to the kept-arm centre (px and / median kept length), number of kept arms and of candidates.
  d4   cross-model: best D4 candidate by symmetric Chamfer (32-pt curves): Chamfer, its score, its logit margin over
       D4's tau (0.24) ("z"), whether D4 keeps it, and the max D4 score within 8 px.
  tc   temporal, causal (LINK below): matched score at t-1, t-2 (-1 = unlinked), link cost to t-1, track age (k=1
       chain, capped at 8), EMA score along the chain (alpha 0.5), fraction of the last 5 frames with a match and with
       a kept (>= 0.31) match, mean matched score over the last 5, history available (frames, capped at 5).
  to   temporal, offline: the same looking forward (t+1, t+2, cost to t+1, forward age, backward-forward EMA, next-5
       presence, future available).
LINK: frames are split into contiguous runs (time step == dt). Within a run candidates are mapped to source px through
the detector crop, consecutive frames are aligned by the harness ICP on their kept arms (identity when either frame
has < 2 kept arms), transforms are composed for t -> t+k, and candidates of t and t+k (k = 1..5) are matched by
Hungarian assignment on symmetric Chamfer with gate 16 crop px (scaled to source px).
"""
import sys
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
HARN = HERE.parent / 'harness'
sys.path.insert(0, str(HARN))
from api import basis  # noqa: E402
from common import icp, CACHE  # noqa: E402
from diag_predictor_snapshot import nms_keep  # noqa: E402

TAU_C, NMS_R, TAU_H9, TAU_D4, GATE, KMAX, AGE_CAP = 0.08, 5.0, 0.31, 0.24, 16.0, 5, 8

COLS = {
    'sf': ['score', 'logit', 'hv', 'ptype', 'crank', 'nhi_ij', 'nhi_ji', 'nhi_sym', 'nhi_score', 'arclen', 'turn',
           'sup_mean', 'cl_mean', 'cl_min', 'anc_mean', 'tipl_mean', 'tipl_end', 'd_base', 'd_tip', 'd_base_n', 'd_tip_n',
           'n_kept', 'n_cand'],
    'd4': ['d4_ch', 'd4_score', 'd4_z', 'd4_kept', 'd4_max8'],
    'tc': ['s_m1', 's_m2', 'c_m1', 'age_b', 'ema_b', 'pres5_b', 'pres5k_b', 'mean5_b', 'hist'],
    'to': ['s_p1', 's_p2', 'c_p1', 'age_f', 'ema_bf', 'pres5_f', 'pres5k_f', 'mean5_f', 'fut'],
}
SETS = {'sf': ['sf'], 'sf_d4': ['sf', 'd4'], 'causal': ['sf', 'd4', 'tc'], 'offline': ['sf', 'd4', 'tc', 'to'],
        'causal_nod4': ['sf', 'tc'], 'offline_nod4': ['sf', 'tc', 'to']}


def cols_of(fset):
    return [c for g in SETS[fset] for c in COLS[g]]


def logit(p):
    p = np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def curves_n(ctrl, n):
    return np.einsum('pm,kmc->kpc', basis(n), np.asarray(ctrl, np.float64))


def cand_idx(score, nms_m, tau=TAU_C):
    keep, _ = nms_keep(np.asarray(score, np.float64), np.asarray(nms_m, np.float64), tau, NMS_R, 'sym')
    idx = np.nonzero(keep)[0]
    return idx[np.argsort(-np.asarray(score)[idx], kind='stable')]          # score-descending


def chamfer_mat(A, B):
    """A (n,p,2), B (m,q,2) -> (n,m) symmetric mean-NN Chamfer."""
    if len(A) == 0 or len(B) == 0:
        return np.zeros((len(A), len(B)))
    d = np.sqrt(((A[:, None, :, None, :] - B[None, :, None, :, :]) ** 2).sum(-1))   # n m p q
    return 0.5 * (d.min(3).mean(2) + d.min(2).mean(2))


def sample_map(M, pts):
    M = np.asarray(M, np.float32)
    return map_coordinates(M, [pts[..., 1] / 8.0 - 0.5, pts[..., 0] / 8.0 - 0.5], order=1, mode='nearest')


def turning(c):
    v = np.diff(c, axis=1); a = np.arctan2(v[..., 1], v[..., 0])
    da = np.diff(a, axis=1); da = (da + np.pi) % (2 * np.pi) - np.pi
    return np.abs(da).sum(1)


# ------------------------------------------------------------------ D4 side data (read from the caches)
@lru_cache(4)
def _d4_npz(path):
    z = np.load(path)
    uid = [str(u) for u in z['uid']]
    return {u: k for k, u in enumerate(uid)}, z['ctrl'], z['score'], z['keep'], z['nms_m']


def d4_path(ctx, frames):
    if ctx['kind'] == 'clip':
        return str(CACHE / 'd4' / 'clips' / f"{ctx['name']}_internals.npz")
    pdir = Path(frames[0]['image']).parent.parent.parent       # <pseudo_dir>/images/sXXX/tt.jpg
    if pdir.parent == HARN:
        return str(CACHE / 'd4' / f'{pdir.name}_internals.npz')
    return str(HERE / 'cache' / 'd4' / f'{pdir.name}_internals.npz')


def d4_frame(path, uid):
    idx, ctrl, score, keep, nm = _d4_npz(path)
    k = idx[uid]
    ci = cand_idx(score[k], nm[k])
    return curves_n(ctrl[k][ci], 32), np.asarray(score[k][ci], np.float64), np.asarray(keep[k][ci], bool)


# ------------------------------------------------------------------ per-frame single-frame features
def frame_feats(f, d4=None):
    """-> dict(idx (candidate proposal indices), c32, c100, X (dict col -> array))."""
    sc = np.asarray(f['score'], np.float64); nm = np.asarray(f['nms_m'], np.float64)
    idx = cand_idx(sc, nm)
    n = len(idx)
    c32 = curves_n(f['ctrl'][idx], 32); c100 = curves_n(f['ctrl'][idx], 100)
    s = sc[idx]
    X = {'score': s, 'logit': logit(s), 'hv': np.asarray(f['hv'], np.float64)[idx], 'ptype': np.asarray(f['ptype'], np.float64)[idx],
         'crank': np.arange(n, dtype=np.float64)}
    sub = nm[np.ix_(idx, idx)]
    nij = np.full(n, 64.0); nji = np.full(n, 64.0); nsy = np.full(n, 64.0); nsc = np.zeros(n)
    for i in range(1, n):
        nij[i] = sub[i, :i].min(); nji[i] = sub[:i, i].min()
        sy = 0.5 * (sub[i, :i] + sub[:i, i]); j = int(np.argmin(sy)); nsy[i] = sy[j]; nsc[i] = s[j]
    X.update(nhi_ij=np.minimum(nij, 64), nhi_ji=np.minimum(nji, 64), nhi_sym=np.minimum(nsy, 64), nhi_score=nsc)
    seg = np.linalg.norm(np.diff(c32, axis=1), axis=2)
    X['arclen'] = seg.sum(1); X['turn'] = turning(c32) if n else np.zeros(0)
    if n:
        sup = sample_map(f['support'], c32); cl = sample_map(f['centreline'], c32)
        an = sample_map(f['anchor_logit'], c32); tl = sample_map(f['tip_logit'], c32)
        X.update(sup_mean=sup.mean(1), cl_mean=cl.mean(1), cl_min=cl.min(1), anc_mean=an.mean(1), tipl_mean=tl.mean(1),
                 tipl_end=tl[:, -1])
    else:
        for k in ('sup_mean', 'cl_mean', 'cl_min', 'anc_mean', 'tipl_mean', 'tipl_end'):
            X[k] = np.zeros(0)
    kept = s >= TAU_H9
    if kept.sum():
        cen = c32[kept, 0].mean(0); L = np.median(X['arclen'][kept])
    elif n:
        cen = np.asarray(f['anc'], np.float64)[idx].mean(0); L = max(np.median(X['arclen']), 1.0)
    else:
        cen, L = np.array([256.0, 256.0]), 1.0
    X['d_base'] = np.linalg.norm(c32[:, 0] - cen, axis=1) if n else np.zeros(0)
    X['d_tip'] = np.linalg.norm(c32[:, -1] - cen, axis=1) if n else np.zeros(0)
    X['d_base_n'] = X['d_base'] / max(L, 1.0); X['d_tip_n'] = X['d_tip'] / max(L, 1.0)
    X['n_kept'] = np.full(n, float(kept.sum())); X['n_cand'] = np.full(n, float(n))
    if d4 is not None:
        dc, ds, dk = d4
        if len(dc) and n:
            C = chamfer_mat(c32, dc); j = C.argmin(1); ch = C[np.arange(n), j]
            X.update(d4_ch=np.minimum(ch, 32.0), d4_score=np.where(ch <= 16, ds[j], 0.0),
                     d4_z=np.where(ch <= 16, logit(ds[j]) - logit(TAU_D4), -6.0), d4_kept=np.where(ch <= 16, dk[j], False).astype(float),
                     d4_max8=np.where(C <= 8, ds[None, :], 0.0).max(1))
        else:
            X.update(d4_ch=np.full(n, 32.0), d4_score=np.zeros(n), d4_z=np.full(n, -6.0), d4_kept=np.zeros(n), d4_max8=np.zeros(n))
    return dict(idx=idx, c32=c32, c100=c100, s=s, X=X)


# ------------------------------------------------------------------ LINK
def to_src(c, crop):
    return c * (crop['side'] / 512.0) + np.array([crop['left'], crop['top']], np.float64)


def runs(frames, dt):
    t = np.array([f['time_s'] for f in frames], np.float64)
    brk = np.r_[True, np.abs(np.diff(t) - dt) > 1e-3 * max(dt, 1e-3)]
    rid = np.cumsum(brk) - 1
    return rid


def link_unit(F, frames, dt):
    """F: list of frame_feats. Returns match[t][k] (k=1..KMAX): array over candidates of t -> index in t+k (-1) and
    cost[t][k] (normalised to crop px)."""
    T = len(F); rid = runs(frames, dt)
    S = [to_src(Fi['c32'], fr['crop']) for Fi, fr in zip(F, frames)]
    sc = [fr['crop']['side'] / 512.0 for fr in frames]
    R = [None] * T                                            # rigid t -> t+1
    for t in range(T - 1):
        if rid[t + 1] != rid[t]:
            continue
        ka = S[t][F[t]['s'] >= TAU_H9]; kb = S[t + 1][F[t + 1]['s'] >= TAU_H9]
        if len(ka) >= 2 and len(kb) >= 2:
            Rm, tv = icp(ka.reshape(-1, 2), kb.reshape(-1, 2))
        else:
            Rm, tv = np.eye(2), np.zeros(2)
        R[t] = (Rm, tv)
    match = [dict() for _ in range(T)]; cost = [dict() for _ in range(T)]
    for t in range(T):
        Rm, tv = np.eye(2), np.zeros(2)
        for k in range(1, KMAX + 1):
            u = t + k
            if u >= T or rid[u] != rid[t]:
                break
            R1, t1 = R[u - 1]
            Rm, tv = R1 @ Rm, R1 @ tv + t1
            n, m = len(S[t]), len(S[u])
            mt = np.full(n, -1); ct = np.full(n, GATE * 2)
            if n and m:
                A = S[t] @ Rm.T + tv
                g = GATE * 0.5 * (sc[t] + sc[u])
                C = chamfer_mat(A, S[u])
                r, c = linear_sum_assignment(C)
                ok = C[r, c] <= g
                mt[r[ok]] = c[ok]; ct[r[ok]] = C[r[ok], c[ok]] / (0.5 * (sc[t] + sc[u]))
            match[t][k] = mt; cost[t][k] = ct
    return match, cost, rid


def temporal_feats(F, match, cost, rid):
    T = len(F)
    back = [dict() for _ in range(T)]; bcost = [dict() for _ in range(T)]   # back[u][k]: cand of u -> index in u-k
    for t in range(T):
        for k, mt in match[t].items():
            u = t + k; b = np.full(len(F[u]['s']), -1); bc = np.full(len(F[u]['s']), GATE * 2)
            ok = mt >= 0; b[mt[ok]] = np.nonzero(ok)[0]; bc[mt[ok]] = cost[t][k][ok]
            back[u][k] = b; bcost[u][k] = bc
    # causal chains
    age_b = [None] * T; ema_b = [None] * T
    for t in range(T):
        n = len(F[t]['s']); a = np.ones(n); e = F[t]['s'].copy()
        if 1 in back[t]:
            b = back[t][1]; ok = b >= 0
            a[ok] = age_b[t - 1][b[ok]] + 1; e[ok] = 0.5 * F[t]['s'][ok] + 0.5 * ema_b[t - 1][b[ok]]
        age_b[t] = a; ema_b[t] = e
    age_f = [None] * T; ema_f = [None] * T
    for t in range(T - 1, -1, -1):
        n = len(F[t]['s']); a = np.ones(n); e = F[t]['s'].copy()
        if 1 in match[t]:
            m = match[t][1]; ok = m >= 0
            a[ok] = age_f[t + 1][m[ok]] + 1; e[ok] = 0.5 * F[t]['s'][ok] + 0.5 * ema_f[t + 1][m[ok]]
        age_f[t] = a; ema_f[t] = e
    run_start = {}; run_end = {}
    for t, r in enumerate(rid):
        run_start.setdefault(r, t); run_end[r] = t
    for t in range(T):
        n = len(F[t]['s']); X = F[t]['X']; s = F[t]['s']

        def side(M, pref, other, avail):
            def ms(k):
                if k not in M:
                    return np.full(n, -1.0)
                j = M[k]; return np.where(j >= 0, other(k)[np.maximum(j, 0)], -1.0)
            X[f's_{pref}1'] = ms(1); X[f's_{pref}2'] = ms(2)
            pres = np.zeros(n); presk = np.zeros(n); mean = np.zeros(n); na = 0
            for k in range(1, KMAX + 1):
                if k not in M:
                    continue
                na += 1; v = ms(k)
                pres += v >= 0; presk += v >= TAU_H9; mean += np.maximum(v, 0)
            X[f'pres5_{"b" if pref == "m" else "f"}'] = pres / na if na else np.full(n, -1.0)
            X[f'pres5k_{"b" if pref == "m" else "f"}'] = presk / na if na else np.full(n, -1.0)
            X[f'mean5_{"b" if pref == "m" else "f"}'] = mean / na if na else np.full(n, -1.0)
        side(back[t], 'm', lambda k: F[t - k]['s'], None)
        side(match[t], 'p', lambda k: F[t + k]['s'], None)
        X['c_m1'] = bcost[t].get(1, np.full(n, GATE * 2)); X['c_p1'] = cost[t].get(1, np.full(n, GATE * 2))
        X['age_b'] = np.minimum(age_b[t], AGE_CAP); X['age_f'] = np.minimum(age_f[t], AGE_CAP)
        X['ema_b'] = ema_b[t]; X['ema_bf'] = 0.5 * (ema_b[t] + ema_f[t])
        X['hist'] = np.full(n, float(min(t - run_start[rid[t]], KMAX)))
        X['fut'] = np.full(n, float(min(run_end[rid[t]] - t, KMAX)))
        F[t]['b1'] = back[t].get(1)               # candidate of t -> index in t-1 (-1), for hysteresis decoding
    return F


def unit_feats(frames, ctx, with_d4=True):
    """frames: harness frames with internals (H9). Returns list of frame_feats with all feature groups filled."""
    dp = d4_path(ctx, frames) if with_d4 else None
    F = [frame_feats(f, d4_frame(dp, f['uid']) if dp else None) for f in frames]
    match, cost, rid = link_unit(F, frames, ctx['dt'])
    temporal_feats(F, match, cost, rid)
    return F


def matrix(Fi, fset):
    cs = cols_of(fset)
    return np.stack([np.asarray(Fi['X'][c], np.float64) for c in cs], 1) if len(Fi['s']) else np.zeros((0, len(cs)))


class ColumnModel:
    """Non-learned ablation: p = one feature column (e.g. the causal EMA score), sklearn-like predict_proba."""
    def __init__(self, j):
        self.j = j

    def predict_proba(self, X):
        p = np.clip(np.asarray(X, np.float64)[:, self.j], 0, 1)
        return np.stack([1 - p, p], 1)
