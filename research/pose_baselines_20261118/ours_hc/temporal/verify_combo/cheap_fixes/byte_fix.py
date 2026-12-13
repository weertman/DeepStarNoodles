"""COPY of cand_byte_hyst/cand.py with one added option (verify_combo/cheap_fixes):
  emit_hi (float or None): a confirmed track matched at t is emitted if s~ >= tau_keep OR its own current score s_t >= emit_hi
  (fix (b): a confident returning proposal is never held back by a low EMA). tau_lo is already a parameter (fix (a)).

byte_hyst: track-level two-threshold hysteresis with EMA score accumulation on all H9 proposals.

ByteTrack-style lifecycle (Zhang et al. 2022, arXiv:2110.06864) + SORT tentative/confirmed states + MOTR-like
entrance/exit thresholds, applied post hoc to H9's cached proposals (run with --base h9 --internals).

process(frames, ctx, **kw) -> per frame {'arms': [(100,2) crop px], 'ids': [int], '_meta': [...]}
('_meta' is dropped by the harness writer; the local runner keeps it for the low-score-continuation report.)

Per frame t
  C_t    = proposals with score >= tau_lo surviving symmetric NMS at radius r (CPU replica of H9's NMS on the
           cached nms_m).
  motion = rigid ICP (common.icp, trim 0.8) between H9's kept curves (keep==True) of t-1 and t in source px,
           resampled every 4 px; identity when either frame has < 3 kept arms.
  every live track's last curve (stored in source px) is warped by that motion, then expressed in frame t crop px.
  stage 1: gated Hungarian (symmetric Chamfer, crop px, gate g) between all live tracks and candidates with
           score >= tau_hi; stage 2: still-unmatched tracks vs the remaining candidates (score >= tau_lo).
  matched track: s~ <- (1-alpha) s~ + alpha s_t; hits += 1; misses = 0.
  unmatched candidate with score >= tau_birth -> new tentative track (s~ = s_t, hits = 1).
  confirmed when hits >= min_hits or s_t >= tau_instant. Unmatched tracks: misses += 1, deleted when misses > max_age.
  output: confirmed tracks matched at t with s~ >= tau_keep, then a final symmetric NMS at 5 px (ranked by s~).
  No gap emission (a track is emitted only on frames where it matched a real proposal).
offline=True: forward + time-reversed pass, emit a proposal if either pass emits it (ids from the forward pass;
  backward-only tracks adopt the forward id they share most detections with, else a fresh id).
Clip detection gaps (time step > 1.5 dt): every live track gets the skipped frames added to its misses.
"""
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

H = Path('$CAMPAIGN/ours_hc/temporal/harness')
sys.path.insert(0, str(H))
from common import icp, resample  # noqa: E402
from api import curves  # noqa: E402
from diag_predictor_snapshot import nms_keep  # noqa: E402

DEFAULTS = dict(tau_lo=0.20, r=5.0, alpha=0.5, tau_hi=0.31, tau_birth=0.31, tau_keep=0.31, tau_instant=0.40,
                min_hits=1, max_age=1, gate=16.0, final_nms=5.0, offline=False, npts=100, base_tau=0.31, emit_hi=None)
BIG = 1e6


def to_src(p, c):
    return p * (c['side'] / 512.0) + np.array([c['left'], c['top']])


def to_crop(p, c):
    return (p - np.array([c['left'], c['top']])) * (512.0 / c['side'])


def frame_motion(fa, fb, Ca, Cb):
    """Rigid (R, t) source px of frame a -> source px of frame b from the kept curves; identity if < 3 kept arms."""
    ka, kb = np.flatnonzero(fa['keep']), np.flatnonzero(fb['keep'])
    if len(ka) < 3 or len(kb) < 3:
        return np.eye(2), np.zeros(2), False
    A = np.concatenate([resample(to_src(Ca[k], fa['crop']), 4.0) for k in ka])
    B = np.concatenate([resample(to_src(Cb[k], fb['crop']), 4.0) for k in kb])
    R, t = icp(A, B, trim=0.8)
    return R, t, True


def motions(frames, Cs):
    """Forward motions m[t] : t-1 -> t for t >= 1 (m[0] unused)."""
    return [None] + [frame_motion(frames[t - 1], frames[t], Cs[t - 1], Cs[t]) for t in range(1, len(frames))]


def chamfer_rows(A, Bs):
    """Symmetric Chamfer of one curve A (P,2) against many curves Bs (N,Q,2) -> (N,)."""
    d = np.sqrt(((A[None, :, None, :] - Bs[:, None, :, :]) ** 2).sum(-1))       # (N,P,Q)
    return 0.5 * (d.min(2).mean(1) + d.min(1).mean(1))


def cost_matrix(tk_crop, Bs, gate, exact=False):
    """Symmetric Chamfer (crop px) tracks x candidates. Pairs whose coarse Chamfer (every 3rd point; error < the
    coarse point spacing) exceeds gate + 12 px are set to BIG: they can never pass the gate, so the gated
    assignment is unchanged; all other pairs get the exact 100-point value."""
    A = np.stack(tk_crop); C = np.full((len(A), len(Bs)), BIG)
    if exact:
        for i in range(len(A)):
            C[i] = chamfer_rows(A[i], Bs)
        return C
    Ac, Bc = A[:, ::3], Bs[:, ::3]
    d = np.sqrt(((Ac[:, None, :, None, :] - Bc[None, :, None, :, :]) ** 2).sum(-1))      # (Na,Nb,p,q)
    coarse = 0.5 * (d.min(3).mean(2) + d.min(2).mean(2))
    for i, j in zip(*np.nonzero(coarse <= gate + 12.0)):
        C[i, j] = chamfer_rows(A[i], Bs[j:j + 1])[0]
    return C


def gated_hungarian(cost, gate):
    if cost.size == 0:
        return []
    c = np.where(cost <= gate, cost, BIG)
    r, k = linear_sum_assignment(c)
    return [(int(i), int(j)) for i, j in zip(r, k) if c[i, j] <= gate]


class Track:
    __slots__ = ('id', 'curve_src', 's', 'hits', 'misses', 'confirmed', 'low_run', 'cur_k')

    def __init__(self, tid, curve_src, s, k):
        self.id, self.curve_src, self.s = tid, curve_src, float(s)
        self.hits, self.misses, self.confirmed, self.low_run, self.cur_k = 1, 0, False, 0, k


def one_pass(frames, Cs, cands, mot, p, order):
    """Run the lifecycle over frames in `order` (forward or reversed). mot[t] maps t-1 -> t (source px).
    Returns {t: [(proposal index, track id, s_ema, s_t, low_run)]}."""
    tracks, nxt, emit, prev, dt = [], 0, {}, None, p['_dt']
    for t in order:
        f = frames[t]; c = f['crop']; score = f['score'].astype(np.float64)
        if prev is not None:
            if t > prev:
                R, tr, _ = mot[t]
            else:                                     # reversed pass: t = prev-1, use the inverse of mot[prev]
                R0, t0, _ = mot[prev]
                R, tr = R0.T, -(R0.T @ t0)
            for tk in tracks:
                tk.curve_src = tk.curve_src @ R.T + tr
            gap = abs(f['time_s'] - frames[prev]['time_s'])
            if gap > 1.5 * dt:                        # clip detection gap: skipped frames count as misses
                skipped = int(round(gap / dt)) - 1
                for tk in tracks:
                    tk.misses += skipped
                tracks = [tk for tk in tracks if tk.misses <= p['max_age']]
        for tk in tracks:
            tk.cur_k = None
        cand = cands[t]
        hi = [k for k in cand if score[k] >= p['tau_hi']]
        tk_crop = [to_crop(tk.curve_src, c) for tk in tracks]
        matched_t, matched_k = {}, set()
        if tracks and hi:                                                         # stage 1
            cost = cost_matrix(tk_crop, Cs[t][hi], p['gate'], p.get('exact', False))
            for i, j in gated_hungarian(cost, p['gate']):
                matched_t[i] = hi[j]; matched_k.add(hi[j])
        rest_t = [i for i in range(len(tracks)) if i not in matched_t]
        rest_k = [k for k in cand if k not in matched_k]
        if rest_t and rest_k:                                                     # stage 2
            cost = cost_matrix([tk_crop[i] for i in rest_t], Cs[t][rest_k], p['gate'], p.get('exact', False))
            for i, j in gated_hungarian(cost, p['gate']):
                matched_t[rest_t[i]] = rest_k[j]; matched_k.add(rest_k[j])
        live = []
        for i, tk in enumerate(tracks):
            if i in matched_t:
                k = matched_t[i]; st = score[k]
                tk.s = (1 - p['alpha']) * tk.s + p['alpha'] * st
                tk.hits += 1; tk.misses = 0; tk.cur_k = k
                tk.curve_src = to_src(Cs[t][k], c)
                if tk.hits >= p['min_hits'] or st >= p['tau_instant']:
                    tk.confirmed = True
                live.append(tk)
            else:
                tk.misses += 1; tk.low_run = 0
                if tk.misses <= p['max_age']:
                    live.append(tk)
        for k in cand:                                                            # births
            if k not in matched_k and score[k] >= p['tau_birth']:
                tk = Track(nxt, to_src(Cs[t][k], c), score[k], k); nxt += 1
                tk.confirmed = tk.hits >= p['min_hits'] or score[k] >= p['tau_instant']
                live.append(tk)
        tracks = live
        eh = p['emit_hi']
        pairs = [(tk, tk.cur_k) for tk in tracks if tk.cur_k is not None and tk.confirmed and
                 (tk.s >= p['tau_keep'] or (eh is not None and score[tk.cur_k] >= eh))]
        if len(pairs) > 1 and p['final_nms'] > 0:                                 # converging tracks collapse
            ks = np.array([k for _, k in pairs])
            m = f['nms_m'][np.ix_(ks, ks)].astype(np.float64)
            kp, _ = nms_keep(np.array([tk.s for tk, _ in pairs]), m, -np.inf, p['final_nms'], 'sym')
            pairs = [pr for pr, ok in zip(pairs, kp) if ok]
        out, em = [], set()
        for tk, k in pairs:
            tk.low_run = tk.low_run + 1 if score[k] < p['base_tau'] else 0
            em.add(tk.id)
            out.append((int(k), tk.id, float(tk.s), float(score[k]), tk.low_run))
        for tk in tracks:
            if tk.id not in em:
                tk.low_run = 0
        emit[t] = out
        prev = t
    return emit


def process(frames, ctx, **kw):
    p = dict(DEFAULTS); p.update(kw); p['_dt'] = ctx['dt']
    T = len(frames)
    Cs = [curves(f, p['npts']) for f in frames]
    cands = [list(np.flatnonzero(nms_keep(f['score'].astype(np.float64), f['nms_m'].astype(np.float64),
                                          p['tau_lo'], p['r'], 'sym')[0])) for f in frames]
    mot = kw.get('_motions') or motions(frames, Cs)
    fw = one_pass(frames, Cs, cands, mot, p, range(T))
    if p['offline']:
        bw = one_pass(frames, Cs, cands, mot, p, range(T - 1, -1, -1))
        fw = merge_passes(fw, bw, frames, p)
    out = []
    for t in range(T):
        e = fw[t]
        out.append({'arms': [Cs[t][k] for k, *_ in e], 'ids': [int(i) for _, i, *_ in e],
                    '_meta': [dict(k=int(k), s_ema=round(s, 4), s=round(st, 4), low_run=int(lr)) for k, _, s, st, lr in e]})
    return out


def merge_passes(fw, bw, frames, p):
    from collections import Counter, defaultdict
    share = defaultdict(Counter)
    for t in fw:
        fk = {k: i for k, i, *_ in fw[t]}
        for k, i, *_ in bw[t]:
            if k in fk:
                share[i][fk[k]] += 1
    base = 1 + max([i for t in fw for _, i, *_ in fw[t]] + [-1])
    bmap = {i: (share[i].most_common(1)[0][0] if share[i] else base + i) for t in bw for _, i, *_ in bw[t]}
    out = {}
    for t in fw:
        f = frames[t]
        rows = {k: r for k, *r in fw[t]}
        for k, i, s, st, lr in bw[t]:
            if k not in rows:
                rows[k] = [bmap[i], s, st, lr]
        ks = list(rows)
        if len(ks) > 1 and p['final_nms'] > 0:
            m = f['nms_m'][np.ix_(ks, ks)].astype(np.float64)
            kp, _ = nms_keep(np.array([rows[k][1] for k in ks]), m, -np.inf, p['final_nms'], 'sym')
            ks = [k for k, ok in zip(ks, kp) if ok]
        # one id per frame: if two emitted proposals share an id, keep the first id, give the other a fresh one
        seen, res = set(), []
        for k in ks:
            i = rows[k][0]
            if i in seen:
                i = 10 ** 6 + len(seen) + 1000 * t
            seen.add(i)
            res.append((k, i, *rows[k][1:]))
        out[t] = res
    return out
