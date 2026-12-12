"""tube_hmm: offline tube linking of H9 proposals + one globally optimal existence decision per tube.

OFFLINE / non-causal (uses the whole unit). Run with --base h9 --internals.
Based on Seq-NMS (Han et al. 2016, arXiv:1602.08465), REPP (Sabater et al. 2020, arXiv:2009.11050), and per-track
Viterbi filtering as in DIPLOMAT / Anipose / SLEAP track culling.

TUBE BUILDING (config-independent part, `build`)
  candidates C_t : proposals with score >= tau_floor surviving H9's symmetric NMS at 5 px (CPU replica of the
                   built-in NMS on the cached nms_m; identical to H9's keep at tau_floor = 0.31, checked on all frames).
  motion m_t     : t -> t+1 rigid ICP in source px on H9's kept curves (resampled 4 px, trim 0.8; identity when either
                   frame has < 3 kept arms) -- the LINK module of cand_byte_hyst (copied, not imported).
  links          : candidate curve at t (source px) warped by m_t, expressed in crop px of t+1; symmetric Chamfer on
                   100-pt curves; gated Hungarian, gate g = 16 crop px.  Clip detection gaps (dt mismatch) break tubes.
  gap bridging   : for k = 1..G, tube ends at t (no successor) vs tube starts at t+k+1 (no predecessor), composed
                   motion over k+1 steps, gate 1.5 g, Hungarian; processed k = 1 first, t ascending.
EXISTENCE DECISION (`decode`)
  mode 'hmm'     : 2-state Viterbi over the tube span [t0-1, t1+1] (padding only where the neighbour frame exists and
                   is contiguous). on at an observed frame: -beta (logit s - logit tau); on at an interior gap frame or
                   a padding frame: +beta_gap; off: 0; on<->off switch: c_sw; initial / final state free.
                   (Padding frames decoded on emit nothing: they have no bracketing observations.)
  (extension, not in the spec, added after the spec grid failed the recall guard: pad=False drops the padding
   frames, i.e. no birth/death cost; tau may be set below 0.31 for the decision only -- both logged as such.)
  mode 'seqnms'  : s_tube = lam mean(s) + (1 - lam) max(s) over the tube's observations; all-on iff s_tube >= tau.
  twin rule      : (optional) after decoding, every pair of tubes that are both on in >= 50 % of their shared frames
                   (frames where both have a curve, observed or interior gap); per frame where both are on:
                   d_sym, d_cont = min of the two directed mean distances (32-pt basis samples -> 100-pt curve),
                   cover = fraction of the shorter curve's 32 samples within 3 px of the longer curve.  Suppress (all
                   frames) the tube with the lower mean observed score over the shared frames if median d_cont <=
                   c_cont AND median cover >= 0.8.  Pairs are processed strongest-first; a suppressed tube suppresses
                   nothing.  Never on d_sym alone.
FINAL OUTPUT     : per frame, symmetric NMS at 5 px among on detections (nms_m for observed pairs, the same distance
                   recomputed for pairs involving an interpolated curve; ordered by s (hmm) or s_tube (seqnms));
                   interior gap frames decoded on emit control points interpolated in frame t's coordinates (both
                   bracketing observations warped into frame t with the composed ICP motion, time-weighted mean).
Identity: mode 'hmm', c_sw = 0, G = 0, tau_floor = 0.31, twin off reproduces H9 exactly (observed proposals kept
by H9 are emitted as the cached H9 polyline itself).
"""
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

H = Path('$CAMPAIGN/ours_hc/temporal/harness')
sys.path.insert(0, str(H))
from common import icp, resample  # noqa: E402
from api import basis  # noqa: E402

TAU = 0.31
NMS_R = 5.0
BIG = 1e6
DEFAULTS = dict(mode='hmm', tau_floor=0.10, tau=TAU, G=1, beta=1.0, c_sw=1.0, beta_gap=0.5, lam=0.5,
                twin=False, c_cont=3.0, cover_tol=3.0, cover_min=0.8, twin_on_frac=0.5,
                gate=16.0, gap_gate_mult=1.5, final_nms=NMS_R, pad=True)


# ------------------------------------------------------------------ helpers (copied from cand_byte_hyst/cand.py)
def nms_keep(score, m, tau, radius, mode="sym"):
    """CPU replica of H9's greedy NMS (copied from diagnose/diag_predictor.py, sym mode only used)."""
    keep0 = score >= tau
    d = 0.5 * (m + m.T) if mode == "sym" else np.minimum(m, m.T)
    K = len(score)
    keep = keep0.copy(); supp = np.full(K, -1)
    if radius <= 0:
        return keep, supp
    order = np.argsort(-np.where(keep0, score, -1.0), kind="stable")
    for a, i in enumerate(order):
        if not keep[i]:
            continue
        for j in order[a + 1:]:
            if keep[j] and d[i, j] <= radius:
                keep[j] = False; supp[j] = i
    return keep, supp


def to_src(p, c):
    return p * (c['side'] / 512.0) + np.array([c['left'], c['top']])


def to_crop(p, c):
    return (p - np.array([c['left'], c['top']])) * (512.0 / c['side'])


def frame_motion(fa, fb, Ca, Cb):
    """Rigid source px of a -> source px of b from H9's kept curves (ICP, 4 px resample, trim 0.8). 3x3 matrix."""
    ka, kb = np.flatnonzero(fa['keep']), np.flatnonzero(fb['keep'])
    M = np.eye(3)
    if len(ka) < 3 or len(kb) < 3:
        return M
    A = np.concatenate([resample(to_src(Ca[k], fa['crop']), 4.0) for k in ka])
    B = np.concatenate([resample(to_src(Cb[k], fb['crop']), 4.0) for k in kb])
    R, t = icp(A, B, trim=0.8)
    M[:2, :2], M[:2, 2] = R, t
    return M


def warp(M, p):
    return p @ M[:2, :2].T + M[:2, 2]


def chamfer_mat(A, B):
    """Symmetric Chamfer between curves A (na,P,2) and B (nb,Q,2) -> (na,nb)."""
    if len(A) == 0 or len(B) == 0:
        return np.zeros((len(A), len(B)))
    d = np.sqrt(((A[:, None, :, None, :] - B[None, :, None, :, :]) ** 2).sum(-1))   # na,nb,P,Q
    return 0.5 * (d.min(3).mean(2) + d.min(2).mean(2))


def gated_hungarian(cost, gate):
    if cost.size == 0:
        return []
    c = np.where(cost <= gate, cost, BIG)
    r, k = linear_sum_assignment(c)
    return [(int(i), int(j)) for i, j in zip(r, k) if c[i, j] <= gate]


def directed(a32, b100):
    """Mean over a's samples of the distance to b's dense curve."""
    return float(np.sqrt(((a32[:, None, :] - b100[None, :, :]) ** 2).sum(-1)).min(1).mean())


def logit(s):
    s = np.clip(s, 1e-4, 1 - 1e-4)
    return np.log(s / (1 - s))


# ------------------------------------------------------------------ tube building
def contiguity(frames, dt):
    times = np.array([f['time_s'] for f in frames])
    return np.abs(np.abs(np.diff(times)) - dt) < 1e-6 if len(frames) > 1 else np.zeros(0, bool)


def build(frames, ctx, tau_floor=0.10, G=1, gate=16.0, gap_gate_mult=1.5, motions=None):
    T = len(frames)
    B100 = basis(100)
    Cs = [np.einsum('pm,kmc->kpc', B100, f['ctrl'].astype(np.float64)) for f in frames]
    cand = [np.flatnonzero(nms_keep(f['score'].astype(np.float64), f['nms_m'].astype(np.float64), tau_floor, NMS_R)[0])
            for f in frames]
    contig = contiguity(frames, ctx['dt'])
    if motions is None:
        motions = [frame_motion(frames[t], frames[t + 1], Cs[t], Cs[t + 1]) if contig[t] else None for t in range(T - 1)]
    # node (t, k) -> tube; succ / pred links
    tube_of = [dict() for _ in range(T)]
    tubes = []
    nxt = {}   # (t,k) -> (t',k')
    prv = {}
    for t in range(T - 1):
        if not contig[t] or len(cand[t]) == 0 or len(cand[t + 1]) == 0:
            continue
        ca, cb = cand[t], cand[t + 1]
        A = np.stack([to_crop(warp(motions[t], to_src(Cs[t][k], frames[t]['crop'])), frames[t + 1]['crop']) for k in ca])
        cost = chamfer_mat(A, Cs[t + 1][cb])
        for i, j in gated_hungarian(cost, gate):
            nxt[(t, int(ca[i]))] = (t + 1, int(cb[j])); prv[(t + 1, int(cb[j]))] = (t, int(ca[i]))
    # chain
    for t in range(T):
        for k in cand[t]:
            k = int(k)
            if (t, k) in prv:
                continue
            obs, node = [], (t, k)
            while node is not None:
                obs.append(node); node = nxt.get(node)
            tid = len(tubes); tubes.append(obs)
            for tt, kk in obs:
                tube_of[tt][kk] = tid
    alive = [True] * len(tubes)
    n_bridge = {k: 0 for k in range(1, G + 1)}
    for k in range(1, G + 1):
        steps = k + 1
        for t in range(T - steps):
            if not contig[t:t + steps].all():
                continue
            ends = [i for i in range(len(tubes)) if alive[i] and tubes[i][-1][0] == t]
            starts = [i for i in range(len(tubes)) if alive[i] and tubes[i][0][0] == t + steps]
            if not ends or not starts:
                continue
            M = np.eye(3)
            for s in range(t, t + steps):
                M = motions[s] @ M
            A = np.stack([to_crop(warp(M, to_src(Cs[t][tubes[i][-1][1]], frames[t]['crop'])), frames[t + steps]['crop']) for i in ends])
            Bc = np.stack([Cs[t + steps][tubes[j][0][1]] for j in starts])
            for a, b in gated_hungarian(chamfer_mat(A, Bc), gap_gate_mult * gate):
                ia, ib = ends[a], starts[b]
                tubes[ia] = tubes[ia] + tubes[ib]; alive[ib] = False; n_bridge[k] += 1
    tubes = [tb for tb, al in zip(tubes, alive) if al]
    return dict(cand=cand, contig=contig, motions=motions, tubes=tubes, n_bridge=n_bridge, T=T)


# ------------------------------------------------------------------ decoding
def viterbi(on_cost, c_sw):
    """2-state Viterbi; state 0 off (cost 0), 1 on (on_cost); free initial/final state. Ties -> on."""
    n = len(on_cost)
    D = np.zeros((n, 2)); bp = np.zeros((n, 2), int)
    D[0] = [0.0, on_cost[0]]
    for i in range(1, n):
        for s, e in ((0, 0.0), (1, on_cost[i])):
            stay, sw = D[i - 1, s], D[i - 1, 1 - s] + c_sw
            if stay <= sw:
                D[i, s], bp[i, s] = stay + e, s
            else:
                D[i, s], bp[i, s] = sw + e, 1 - s
    st = np.zeros(n, int)
    st[-1] = 1 if D[-1, 1] <= D[-1, 0] else 0
    for i in range(n - 1, 0, -1):
        st[i - 1] = bp[i, st[i]]
    return st


def compose(motions, a, b):
    """Rigid source(a) -> source(b) for a <= b."""
    M = np.eye(3)
    for s in range(a, b):
        M = motions[s] @ M
    return M


def decode(frames, ctx, Bd, p, log=None):
    T, tubes, motions, contig = Bd['T'], Bd['tubes'], Bd['motions'], Bd['contig']
    tau = p['tau']; lt = logit(tau)
    items = [[] for _ in range(T)]       # per frame: dict(tube, kind 'o'/'i', k, ctrl, s)
    tube_on_frames = []
    tstat = []
    for tid, obs in enumerate(tubes):
        od = dict(obs); t0, t1 = obs[0][0], obs[-1][0]
        sc = np.array([float(frames[t]['score'][k]) for t, k in obs])
        span = list(range(t0, t1 + 1))
        if p['mode'] == 'seqnms':
            s_tube = p['lam'] * sc.mean() + (1 - p['lam']) * sc.max()
            on = {t: s_tube >= tau for t in span}
            rank_s = {t: s_tube for t in span}
        else:
            pad0 = p['pad'] and t0 > 0 and contig[t0 - 1]
            pad1 = p['pad'] and t1 < T - 1 and contig[t1]
            fr_list = ([t0 - 1] if pad0 else []) + span + ([t1 + 1] if pad1 else [])
            cost = np.array([-p['beta'] * (logit(float(frames[t]['score'][od[t]])) - lt) if t in od else p['beta_gap']
                             for t in fr_list])
            st = viterbi(cost, p['c_sw'])
            on = {t: bool(s) for t, s in zip(fr_list, st) if t0 <= t <= t1}
            rank_s = {t: float(frames[t]['score'][od[t]]) for t in od}
        # interior gap frames: interpolated score for ranking
        obs_t = [t for t, _ in obs]
        for t in span:
            if t in od and on[t]:
                items[t].append(dict(tube=tid, kind='o', k=od[t], s=float(frames[t]['score'][od[t]]), r=rank_s[t]))
        gaps = [t for t in span if t not in od and on[t]]
        for t in gaps:
            ia = max(x for x in obs_t if x < t); ib = min(x for x in obs_t if x > t)
            ka, kb = od[ia], od[ib]
            ca = to_crop(warp(compose(motions, ia, t), to_src(frames[ia]['ctrl'][ka].astype(np.float64), frames[ia]['crop'])), frames[t]['crop'])
            cb = to_crop(warp(np.linalg.inv(compose(motions, t, ib)), to_src(frames[ib]['ctrl'][kb].astype(np.float64), frames[ib]['crop'])), frames[t]['crop'])
            w = (ib - t) / (ib - ia)
            ctrl = w * ca + (1 - w) * cb
            sa, sb = float(frames[ia]['score'][ka]), float(frames[ib]['score'][kb])
            s_int = w * sa + (1 - w) * sb
            items[t].append(dict(tube=tid, kind='i', ctrl=ctrl, s=s_int, r=(rank_s[t] if p['mode'] == 'seqnms' else s_int)))
        tube_on_frames.append({t for t in span if on[t]})
        tstat.append(dict(t0=t0, t1=t1, n_obs=len(obs), n_on=sum(on.values())))
    B100, B32 = basis(100), basis(32)

    def curve(it, t, n=100):
        ctrl = frames[t]['ctrl'][it['k']].astype(np.float64) if it['kind'] == 'o' else it['ctrl']
        return (B100 if n == 100 else B32) @ ctrl

    suppressed = set()
    if p['twin']:
        frames_of = []
        for tid, obs in enumerate(tubes):
            frames_of.append(set(range(obs[0][0], obs[-1][0] + 1)))
        pair = {}
        for t in range(T):
            its = items[t]
            if len(its) < 2:
                continue
            c100 = [curve(it, t, 100) for it in its]; c32 = [curve(it, t, 32) for it in its]
            ln = [float(np.linalg.norm(np.diff(c, axis=0), axis=1).sum()) for c in c100]
            for a in range(len(its)):
                for b in range(a + 1, len(its)):
                    # cheap reject: centroids far apart
                    dab = directed(c32[a], c100[b]); dba = directed(c32[b], c100[a])
                    dcont = min(dab, dba)
                    if dcont > p['c_cont'] + 5.0:
                        continue
                    sh, lo = (a, b) if ln[a] <= ln[b] else (b, a)
                    cov = float((np.sqrt(((c32[sh][:, None, :] - c100[lo][None, :, :]) ** 2).sum(-1)).min(1) <= p['cover_tol']).mean())
                    ta, tb = its[a]['tube'], its[b]['tube']
                    key = (min(ta, tb), max(ta, tb))
                    pair.setdefault(key, []).append((t, 0.5 * (dab + dba), dcont, cov))
        cands = []
        for (ta, tb), rows in pair.items():
            shared = frames_of[ta] & frames_of[tb]
            both_on = len(tube_on_frames[ta] & tube_on_frames[tb] & shared)
            if not shared or both_on / len(shared) < p['twin_on_frac']:
                continue
            # rows only exist where both are on and close; frames where both on but far count as far
            n_far = both_on - len(rows)
            dc = np.array([r[2] for r in rows] + [BIG] * max(n_far, 0)); cv = np.array([r[3] for r in rows] + [0.0] * max(n_far, 0))
            if np.median(dc) <= p['c_cont'] and np.median(cv) >= p['cover_min']:
                oa = dict(tubes[ta]); ob = dict(tubes[tb])
                sa = np.mean([float(frames[t]['score'][k]) for t, k in oa.items() if t in shared] or [0])
                sb = np.mean([float(frames[t]['score'][k]) for t, k in ob.items() if t in shared] or [0])
                weak, strong = (ta, tb) if sa < sb else (tb, ta)
                cands.append((max(sa, sb), weak, strong, dict(span=[min(shared), max(shared)], s_weak=min(sa, sb), s_strong=max(sa, sb),
                                                             d_sym=float(np.median([r[1] for r in rows])), d_cont=float(np.median(dc)),
                                                             cover=float(np.median(cv)), n_shared=len(shared), n_both_on=both_on)))
        cands.sort(key=lambda x: -x[0])
        for _, weak, strong, info in cands:
            if weak in suppressed or strong in suppressed:
                continue
            suppressed.add(weak)
            if log is not None:
                log.append(dict(unit=ctx['name'], weak=int(weak), strong=int(strong),
                                weak_frames=[tubes[weak][0][0], tubes[weak][-1][0]], **info))
    out = []
    for t in range(T):
        its = [it for it in items[t] if it['tube'] not in suppressed]
        if len(its) > 1 and p['final_nms'] > 0:
            n = len(its)
            m = np.zeros((n, n))
            c100 = c32 = None
            for a in range(n):
                for b in range(n):
                    if a == b:
                        continue
                    if its[a]['kind'] == 'o' and its[b]['kind'] == 'o':
                        m[a, b] = float(frames[t]['nms_m'][its[a]['k'], its[b]['k']])
                    else:
                        if c100 is None:
                            c100 = [curve(it, t, 100) for it in its]; c32 = [curve(it, t, 32) for it in its]
                        m[a, b] = directed(c32[a], c100[b])
            kp, _ = nms_keep(np.array([it['r'] for it in its]), m, -np.inf, p['final_nms'], 'sym')
            its = [it for it, ok in zip(its, kp) if ok]
        out.append(its)
    return out, dict(suppressed=sorted(int(x) for x in suppressed), n_tubes=len(tubes), tstat=tstat)


def render(frames, items):
    """Decoded items -> harness entries; observed proposals kept by H9 use the cached H9 polyline itself."""
    B100 = basis(100)
    res = []
    for f, its in zip(frames, items):
        pos = np.cumsum(f['keep']) - 1
        obs = sorted([it for it in its if it['kind'] == 'o'], key=lambda it: it['k'])
        arms, ids, meta = [], [], []
        for it in obs:
            if f['keep'][it['k']]:
                arms.append(np.asarray(f['polys'][pos[it['k']]], np.float64))
            else:
                arms.append(B100 @ f['ctrl'][it['k']].astype(np.float64))
            ids.append(int(it['tube'])); meta.append(('o', int(it['k']), it['s']))
        for it in its:
            if it['kind'] == 'i':
                arms.append(B100 @ it['ctrl']); ids.append(int(it['tube'])); meta.append(('i', -1, it['s']))
        res.append(dict(arms=arms, ids=ids, _meta=meta))
    return res


def run(frames, ctx, built=None, log=None, **kw):
    p = dict(DEFAULTS); p.update(kw)
    Bd = built if built is not None else build(frames, ctx, p['tau_floor'], p['G'], p['gate'], p['gap_gate_mult'])
    items, info = decode(frames, ctx, Bd, p, log)
    return render(frames, items), info


def process(frames, ctx, **kw):
    """Harness entry point (offline). Returns {'arms', 'ids'} per frame. kw: see DEFAULTS; log_path optional."""
    log_path = kw.pop('log_path', None)
    log = [] if log_path else None
    res, _ = run(frames, ctx, log=log, **kw)
    if log_path and log:
        import json
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        with open(Path(log_path) / f"twin_{ctx['name']}.jsonl", 'w') as fh:
            for r in log:
                fh.write(json.dumps(r) + '\n')
    return [dict(arms=r['arms'], ids=r['ids']) for r in res]
