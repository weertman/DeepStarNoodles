"""Shared helpers of the temporal evaluation harness (2026-11-26).

Paths, prediction I/O, the paper matcher, and the frame-to-frame linking / event classification copied from
ours_hc/temporal_baseline/temporal.py (original untouched; arithmetic unchanged, alignment made pluggable so the
pseudo-video can use its KNOWN transform instead of ICP).
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

ROOT = Path('$CAMPAIGN')
H = ROOT / 'ours_hc' / 'temporal' / 'harness'
PSEUDO = H / 'pseudo'
CACHE = H / 'cache'
sys.path.insert(0, '$DSN_REPO/CORE')
from deepstarnoodles.evaluate_decode import match_arms  # noqa: E402  (paper matcher)

# approved clips (read-only, viz/clips) + extra internal-only clips made by extract_clips.py
CLIP_DIRS = {'flip_i2': ROOT / 'viz' / 'clips' / 'flip_i2', 'sleepy_t04A': ROOT / 'viz' / 'clips' / 'sleepy_t04A',
             'flip_i3_R1W1': H / 'clips' / 'flip_i3_R1W1', 'flip_i9_R3W1': H / 'clips' / 'flip_i9_R3W1',
             'sleepy_t04B': H / 'clips' / 'sleepy_t04B', 'sleepy_t06C': H / 'clips' / 'sleepy_t06C'}
CLIP_CFG = {'flip': dict(dt=0.5, block=20), 'sleepy': dict(dt=1.0, block=30)}
APPROVED = ('flip_i2', 'sleepy_t04A')     # only these two may ever be shown


def clip_cfg(name):
    return CLIP_CFG['flip' if name.startswith('flip') else 'sleepy']


def available_clips():
    return [c for c, d in CLIP_DIRS.items() if (d / 'frames.jsonl').exists()]


def clip_frames(name):
    d = CLIP_DIRS[name]
    fr = [json.loads(l) for l in open(d / 'frames.jsonl')]
    return [dict(f, image_abs=str(d / f['image'])) for f in fr if f['detected']]


def load_arms(lst, min_pts=2):
    """Prediction entry -> list of (n,2) float arrays. Accepts a list of polylines or {'arms': [...], 'ids': [...]}."""
    if isinstance(lst, dict):
        lst = lst.get('arms', [])
    out = []
    for a in lst:
        a = np.asarray(a, np.float64).reshape(-1, 2)
        if len(a) >= min_pts:
            out.append(a)
    return out


def load_ids(entry):
    if isinstance(entry, dict) and entry.get('ids') is not None:
        return list(entry['ids'])
    return None


def dump_preds(preds, path, nd=2):
    """{uid: [polylines] | {'arms': [...], 'ids': [...]}} -> json (coordinates rounded to nd decimals)."""
    def conv(v):
        if isinstance(v, dict):
            return {'arms': conv(v['arms']), **({'ids': [int(i) for i in v['ids']]} if v.get('ids') is not None else {})}
        return [np.round(np.asarray(a, np.float64).reshape(-1, 2), nd).tolist() for a in v]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        json.dump({k: conv(v) for k, v in preds.items()}, f, separators=(',', ':'))


def resample(p, step):
    p = np.asarray(p, np.float64)
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    tot = cum[-1]
    if tot <= 1e-9:
        return p[:1]
    d = np.arange(0.0, tot, step)
    if d[-1] < tot:
        d = np.append(d, tot)
    keep = np.concatenate([[True], seg > 1e-12])
    cu, pu = cum[keep], p[keep]
    return np.stack([np.interp(d, cu, pu[:, 0]), np.interp(d, cu, pu[:, 1])], 1)


def arc_length(p):
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) if len(p) > 1 else 0.0


def chamfer(a, b):
    d2 = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
    return 0.5 * (float(np.sqrt(d2.min(1)).mean()) + float(np.sqrt(d2.min(0)).mean()))


def one_sided(a, b):
    return float(cKDTree(b).query(a)[0].mean())


def apply_affine(M, p):
    return p @ M[:, :2].T + M[:, 2]


def inv_affine(M):
    A = np.linalg.inv(M[:, :2])
    return np.concatenate([A, (-A @ M[:, 2])[:, None]], 1)


# ---------------------------------------------------------------- linking (copied from temporal_baseline/temporal.py)
def kabsch(P, Q):
    mp, mq = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - mp).T @ (Q - mq))
    D = np.diag([1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, mq - mp @ R.T


def icp(A, B, iters=30, trim=0.8):
    R, t = np.eye(2), np.zeros(2)
    tree = cKDTree(B)
    for _ in range(iters):
        d, j = tree.query(A @ R.T + t)
        keep = d <= np.quantile(d, trim)
        R2, t2 = kabsch(A[keep], B[j[keep]])
        done = np.allclose(R2, R, atol=1e-7) and np.allclose(t2, t, atol=1e-5)
        R, t = R2, t2
        if done:
            break
    return R, t


def at_arclen(p, s):
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    keep = np.concatenate([[True], seg > 1e-12])
    return np.stack([np.interp(s, cum[keep], p[keep, 0]), np.interp(s, cum[keep], p[keep, 1])], 1)


def rigid_from_links(A, B, L, step=4.0, trim=0.8):
    P, Q = [], []
    for i, j in L:
        lm = min(arc_length(A[i]), arc_length(B[j]))
        s = np.arange(0.0, lm + 1e-9, step)
        P.append(at_arclen(A[i], s)); Q.append(at_arclen(B[j], s))
    P, Q = np.concatenate(P), np.concatenate(Q)
    if len(P) < 3:
        return None
    R, t = kabsch(P, Q)
    for _ in range(2):
        r = np.linalg.norm(P @ R.T + t - Q, axis=1)
        k = r <= np.quantile(r, trim)
        if k.sum() < 3:
            break
        R, t = kabsch(P[k], Q[k])
    return R, t


def hung(As, Bs, gate):
    if not As or not Bs:
        return [], None
    C = np.array([[chamfer(a, b) for b in Bs] for a in As])
    r, c = linear_sum_assignment(C)
    return [(int(i), int(j)) for i, j in zip(r, c) if C[i, j] <= gate], C


GATE = 16.0       # crop px
JUMP_TIP = 16.0   # crop px


def transition(A, B, sc=1.0, align='icp'):
    """Links, residuals and events for one transition t -> t+1. A, B: arms (resampled 2 px) in a common metric
    frame (source px for clips, canonical crop px for pseudo-video); sc = that frame's px per 512-crop px
    (gates scale with it). align='icp': ICP + rigid refit from links (real clips, as temporal.py);
    align='none': the caller has already removed the known motion exactly."""
    g = GATE * sc
    out = {'nA': len(A), 'nB': len(B), 'links': [], 'tip': [], 'base': [], 'dlen': [], 'ch': [], 'events': [],
           'rot_deg': np.nan, 'trans': np.nan}
    if not A or not B:
        out['events'] = [dict(kind='vanish', a=i, b=None) for i in range(len(A))] + \
                        [dict(kind='appear', a=None, b=j) for j in range(len(B))]
        return out
    R, t = np.eye(2), np.zeros(2)
    if align == 'icp':
        R, t = icp(np.concatenate(A), np.concatenate(B))
    L, _ = hung([a @ R.T + t for a in A], B, g)
    if align == 'icp':
        for _ in range(2):
            if not L:
                break
            rt = rigid_from_links(A, B, L)
            if rt is None:
                break
            R, t = rt
            L, _ = hung([a @ R.T + t for a in A], B, g)
    Ar = [a @ R.T + t for a in A]
    out['rot_deg'] = float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))); out['trans'] = float(np.linalg.norm(t))
    out['links'] = L
    for i, j in L:
        out['tip'].append(float(np.linalg.norm(Ar[i][-1] - B[j][-1])))
        out['base'].append(float(np.linalg.norm(Ar[i][0] - B[j][0])))
        out['dlen'].append(abs(arc_length(A[i]) - arc_length(B[j])))
        out['ch'].append(chamfer(Ar[i], B[j]))
        if out['tip'][-1] > JUMP_TIP * sc:
            out['events'].append(dict(kind='jump', a=i, b=j, linked=True))
    la = {i for i, _ in L}; lb = {j for _, j in L}
    ua = [i for i in range(len(A)) if i not in la]; ub = [j for j in range(len(B)) if j not in lb]
    jumped_a, jumped_b = set(), set()
    if ua and ub:
        Lj, _ = hung([Ar[i] for i in ua], [B[j] for j in ub], 3 * g)
        for ii, jj in Lj:
            jumped_a.add(ua[ii]); jumped_b.add(ub[jj])
            out['events'].append(dict(kind='jump', a=ua[ii], b=ub[jj], linked=False))
    for j in ub:
        if j in jumped_b:
            continue
        d = [one_sided(B[j], Ar[i]) for i in range(len(A))]
        i = int(np.argmin(d))
        kind = 'split' if (d[i] <= g and i in la) else 'appear'
        out['events'].append(dict(kind=kind, a=i if kind == 'split' else None, b=j))
    for i in ua:
        if i in jumped_a:
            continue
        d = [one_sided(Ar[i], B[j]) for j in range(len(B))]
        j = int(np.argmin(d))
        kind = 'merge' if (d[j] <= g and j in lb) else 'vanish'
        out['events'].append(dict(kind=kind, a=i, b=j if kind == 'merge' else None))
    return out


KINDS = ['appear', 'vanish', 'split', 'merge', 'jump']


def track_lengths(ns, recs):
    """Chain links of consecutive transitions (recs[k] links frame k -> k+1 of a contiguous run) into tracks."""
    lengths, prev = [], None
    for t, n in enumerate(ns):
        ids = [-1] * n
        if t > 0 and recs[t - 1] is not None:
            for i, j in recs[t - 1]['links']:
                ids[j] = prev[i]; lengths[ids[j]] += 1
        for j in range(n):
            if ids[j] < 0:
                ids[j] = len(lengths); lengths.append(1)
        prev = ids
    return np.array(lengths)


def block_boot(num_m, den_m, num_r, den_r, blk, nboot=2000, seed=20261126):
    """Paired block bootstrap of sum(num_m)/sum(den_m) - sum(num_r)/sum(den_r); blk = block id per unit."""
    ub, bidx = np.unique(blk, return_inverse=True); nB = len(ub)
    S = [np.bincount(bidx, np.asarray(x, float), nB) for x in (num_m, den_m, num_r, den_r)]
    vm = S[0].sum() / S[1].sum() if S[1].sum() else np.nan
    vr = S[2].sum() / S[3].sum() if S[3].sum() else np.nan
    rng = np.random.default_rng(seed)
    W = np.stack([np.bincount(rng.integers(0, nB, nB), minlength=nB) for _ in range(nboot)]).astype(float)
    with np.errstate(invalid='ignore', divide='ignore'):
        d = (W @ S[0]) / (W @ S[1]) - (W @ S[2]) / (W @ S[3])
    d = d[np.isfinite(d)]
    ci = [float(x) for x in np.percentile(d, [2.5, 97.5])] if len(d) else [np.nan, np.nan]
    return {'method': float(vm), 'ref': float(vr), 'diff': float(vm - vr), 'ci95': ci,
            'sig': bool(len(d) and (ci[0] > 0 or ci[1] < 0))}
