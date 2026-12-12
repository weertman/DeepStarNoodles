"""smooth_gap: body-frame per-track geometry smoother for H9 arm polylines, with short-gap filling.

Pipeline per unit (one pseudo sequence or one clip), see RESULT.md for the evaluation:
  1. ORIENT  each kept polyline base -> tip: the end nearer the centroid of the frame's kept curves (rate of agreement
     with H9's own order is logged); within a track the orientation is then made consistent link to link.
  2. LINK    consecutive frames (same contiguous segment, no detection-time gap) with the temporal_baseline linker:
     ICP of all arms, Hungarian on symmetric Chamfer (gate 16 crop px), two rigid refits from links. Returns the
     pairwise rigid transform (source px). Optional track break on a linked tip jump > 16 crop px.
     BRIDGE (for gap fill): track ends at t are matched (Hungarian, Chamfer after composed ICP transform, gate 16 crop
     px) to track starts at t+g+1, g = 1 then 2 (decided with frames <= t+g+1 only, i.e. causally).
  3. STATE   per track and frame: base b (2, src px), arc length L, chord tangent angles theta_k at K equally spaced
     normalised arc positions, unwrapped along the arm and (per window) across time.
  4. SMOOTH  for each target frame t, the track's observations in t-W..t+W are mapped into frame t's source
     coordinates by composing the pairwise ICP transforms (angles rotated by the composed rotation) and then
       'rts'   : local-level Kalman + RTS smoother per dimension group (base, L, theta), process var q*dt, measurement
                 var r / max(score, 0.05)^gamma (score = H9 proposal score); log10(q/r) per group is the knob.
       'oneeuro': causal One Euro filter (state warped by the ICP motion each step), per dimension.
       'sg'    : Savitzky-Golay (polyorder 2) on observed frames of a centred window.
       'none'  : no smoothing (representation round-trip check).
  5. RECON   'direct': integrate smoothed angles (linearly interpolated between segment midpoints) from the smoothed
     base with step L/(n-1) -> 100 pts.  'delta': observed polyline + decode(smoothed) - decode(observed) (identical to
     the input when nothing is smoothed; removes the K-angle representation error).  'tiphalf': keep the observed base
     half (positions) and the observed L/2 point, re-integrate the outer K/2 smoothed angles with smoothed L.
  6. GAP FILL  frames inside a bridged gap (<= G missing frames) get the smoothed state (offline: RTS interpolation;
     causal: the last filtered state warped by the composed ICP motion, emitted for up to G frames after a track's
     last observation whether or not it comes back). A filled arm is dropped if it lies within fill_supp crop px
     (symmetric Chamfer) of an observed arm in that frame.
Outputs {'arms': [...], 'ids': [...]} per frame (crop px). No ground truth is used here.
"""
import hashlib, os, pickle, sys
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

HARNESS = Path('$CAMPAIGN/ours_hc/temporal/harness')
sys.path.insert(0, str(HARNESS))
from common import icp, hung, rigid_from_links, resample, chamfer, arc_length  # noqa: E402  (read-only import)

HERE = Path(__file__).resolve().parent
PREP_CACHE = HERE / 'cache' / 'prep'
GATE, JUMP_TIP = 16.0, 16.0
PREP_VERSION = 'v3'


# ----------------------------------------------------------------------------------------------- geometry helpers
def to_src(a, c):
    return a * (c['side'] / 512.0) + np.array([c['left'], c['top']])


def to_crop(a, c):
    return (a - np.array([c['left'], c['top']])) * (512.0 / c['side'])


def H(R, t):
    M = np.eye(3); M[:2, :2] = R; M[:2, 2] = t
    return M


def happly(M, p):
    return p @ M[:2, :2].T + M[:2, 2]


def hrot(M):
    return float(np.arctan2(M[1, 0], M[0, 0]))


def link(A, B, sc):
    """temporal_baseline transition() linking (ICP + Hungarian + 2 rigid refits); returns links, R, t, link Chamfer."""
    g = GATE * sc
    if not A or not B:
        return [], np.eye(2), np.zeros(2), {}
    R, t = icp(np.concatenate(A), np.concatenate(B))
    L, C = hung([a @ R.T + t for a in A], B, g)
    for _ in range(2):
        if not L:
            break
        rt = rigid_from_links(A, B, L)
        if rt is None:
            break
        R, t = rt
        L, C = hung([a @ R.T + t for a in A], B, g)
    cost = {(i, j): float(C[i, j]) for i, j in L}
    return L, R, t, cost


def resample_n(p, n):
    p = np.asarray(p, np.float64)
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    keep = np.concatenate([[True], seg > 1e-12])
    s = np.linspace(0, cum[-1], n)
    return np.stack([np.interp(s, cum[keep], p[keep, 0]), np.interp(s, cum[keep], p[keep, 1])], 1)


def encode(p, K):
    """polyline (src px, base first) -> (base (2,), L, theta (K,) chord angles, unwrapped along the arm)."""
    q = resample_n(p, 8 * K + 1)
    L = arc_length(q)
    ch = q[8::8] - q[:-8:8]
    th = np.unwrap(np.arctan2(ch[:, 1], ch[:, 0]))
    return q[0].copy(), L, th


def decode(b, L, th, n=100):
    """Integrate angles (linear between segment midpoints, held at the ends) from b with total length L."""
    K = len(th)
    m = (np.arange(K) + 0.5) / K
    s = (np.arange(n - 1) + 0.5) / (n - 1)
    a = np.interp(s, m, th)
    step = L / (n - 1)
    d = np.stack([np.cos(a), np.sin(a)], 1) * step
    return np.concatenate([b[None], b[None] + np.cumsum(d, 0)], 0)


def decode_tiphalf(obs_p, L, th, n=100):
    """Observed base half kept as is; tip half re-integrated from the observed midpoint with smoothed L, outer angles."""
    K = len(th)
    q = resample_n(obs_p, n)
    half = n // 2
    mid = q[half - 1]
    m = (np.arange(K) + 0.5) / K
    s = (np.arange(half - 1, n - 1) + 0.5) / (n - 1)
    a = np.interp(s, m, th)
    d = np.stack([np.cos(a), np.sin(a)], 1) * (L / (n - 1))
    return np.concatenate([q[:half], mid[None] + np.cumsum(d, 0)], 0)


# ----------------------------------------------------------------------------------------------- prep (cached)
def _unit_key(frames, ctx, base, extra):
    h = hashlib.sha1()
    h.update(f"{PREP_VERSION}|{ctx['kind']}|{ctx['name']}|{base}|{extra}|{len(frames)}".encode())
    for f in frames[:3] + frames[-3:]:
        h.update(f['uid'].encode())
        for p in f['polys'][:2]:
            h.update(np.round(p, 3).tobytes())
    return h.hexdigest()[:16]


def arm_scores(f):
    """H9 proposal score of each kept polyline (matched to its proposal), or None without internals."""
    if 'score' not in f or 'ctrl' not in f:
        return None
    from api import curves
    C = curves(f, 100); k = np.where(f['keep'])[0]
    out = []
    for p in f['polys']:
        d = np.abs(C[k] - p[None]).max((1, 2))
        out.append(float(f['score'][k[int(d.argmin())]]))
    return out


def prep(frames, ctx, break_jump=True, K=8, use_cache=True):
    base = ctx.get('base', 'h9')
    key = _unit_key(frames, ctx, base, f'bj{int(break_jump)}K{K}')
    path = PREP_CACHE / f"{ctx['kind']}_{ctx['name']}_{key}.pkl"
    if use_cache and path.exists():
        with open(path, 'rb') as fh:
            return pickle.load(fh)
    T = len(frames); dt = ctx['dt']
    times = np.array([f['time_s'] for f in frames])
    contig = [bool(abs(times[t + 1] - times[t] - dt) < 1e-6) for t in range(T - 1)]
    sc = [f['crop']['side'] / 512.0 for f in frames]
    # orientation
    arms, n_flip_orient, n_arms = [], 0, 0
    for f in frames:
        P = [np.asarray(p, np.float64) for p in f['polys']]
        out = []
        if P:
            cen = np.mean([p.mean(0) for p in P], 0)
            for p in P:
                n_arms += 1
                if np.linalg.norm(p[-1] - cen) < np.linalg.norm(p[0] - cen):
                    p = p[::-1].copy(); n_flip_orient += 1
                out.append(p)
        arms.append(out)
    scores = [arm_scores(f) for f in frames]
    src = [[to_src(p, f['crop']) for p in A] for A, f in zip(arms, frames)]
    src2 = [[resample(p, 2.0) for p in S] for S in src]
    # pairwise links + transforms
    links, Ts, costs = [], [], []
    n_break = 0
    for t in range(T - 1):
        if not contig[t]:
            links.append([]); Ts.append(np.eye(3)); costs.append({}); continue
        L, R, tt, cost = link(src2[t], src2[t + 1], sc[t])
        M = H(R, tt)
        if break_jump:
            keep = []
            for i, j in L:
                a = happly(M, src[t][i]); b = src[t + 1][j]
                tip = min(np.linalg.norm(a[-1] - b[-1]), np.linalg.norm(a[-1] - b[0]))
                if tip > JUMP_TIP * sc[t]:
                    n_break += 1
                else:
                    keep.append((i, j))
            L = keep
        links.append(L); Ts.append(M); costs.append(cost)
    # orientation consistency along links: flip B's arm if crossed endpoints fit better
    n_flip_link = 0
    for t in range(T - 1):
        for i, j in links[t]:
            a = happly(Ts[t], src[t][i]); b = src[t + 1][j]
            direct = np.linalg.norm(a[0] - b[0]) + np.linalg.norm(a[-1] - b[-1])
            cross = np.linalg.norm(a[0] - b[-1]) + np.linalg.norm(a[-1] - b[0])
            if cross < direct:
                src[t + 1][j] = src[t + 1][j][::-1].copy(); arms[t + 1][j] = arms[t + 1][j][::-1].copy()
                n_flip_link += 1
    # segment-cumulative transforms G_t (segment reference -> frame t)
    seg = np.zeros(T, int); G = [np.eye(3)]
    for t in range(1, T):
        if contig[t - 1]:
            seg[t] = seg[t - 1]; G.append(Ts[t - 1] @ G[t - 1])
        else:
            seg[t] = seg[t - 1] + 1; G.append(np.eye(3))
    # bridges over g = 1, 2 missing frames (causal decision: uses frames <= t+g+1)
    nxt = {(t, i): (t + 1, j) for t in range(T - 1) for i, j in links[t]}
    prv = {v: k for k, v in nxt.items()}
    bridges = []
    for g in (1, 2):
        for t in range(T - g - 1):
            t2 = t + g + 1
            if seg[t2] != seg[t]:
                continue
            ends = [i for i in range(len(src[t])) if (t, i) not in nxt]
            starts = [j for j in range(len(src[t2])) if (t2, j) not in prv]
            if not ends or not starts:
                continue
            M = G[t2] @ np.linalg.inv(G[t])
            A = [resample(happly(M, src[t][i]), 2.0) for i in ends]
            B = [src2[t2][j] for j in starts]
            Lb, C = hung(A, B, GATE * sc[t2])
            for ii, jj in Lb:
                i, j = ends[ii], starts[jj]
                a = happly(M, src[t][i]); b = src[t2][j]
                if np.linalg.norm(a[0] - b[-1]) + np.linalg.norm(a[-1] - b[0]) < np.linalg.norm(a[0] - b[0]) + np.linalg.norm(a[-1] - b[-1]):
                    continue   # orientation would flip across the bridge: skip
                nxt[(t, i)] = (t2, j); prv[(t2, j)] = (t, i)
                bridges.append(dict(a=(t, i), b=(t2, j), g=g, cost=float(C[ii, jj])))
    enc = [[encode(p, K) for p in S] for S in src]
    P = dict(T=T, dt=dt, contig=contig, sc=sc, crops=[f['crop'] for f in frames], uids=[f['uid'] for f in frames],
             arms_crop=arms, src=src, scores=scores, links=links, Ts=Ts, costs=costs, seg=seg, G=G, bridges=bridges, enc=enc,
             K=K, log=dict(n_arms=n_arms, orient_flip_centroid=n_flip_orient, orient_flip_link=n_flip_link,
                           jump_breaks=n_break, bridges_g1=sum(b['g'] == 1 for b in bridges), bridges_g2=sum(b['g'] == 2 for b in bridges)),
             _path=str(path))
    if use_cache:
        PREP_CACHE.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f'.tmp{os.getpid()}')
        with open(tmp, 'wb') as fh:
            pickle.dump(P, fh)
        os.replace(tmp, path)
    return P


def build_tracks(P, G_fill):
    """Chains of links plus bridges with gap <= G_fill. Returns list of tracks: list of (t, j) observations."""
    nxt = {}
    for t, L in enumerate(P['links']):
        for i, j in L:
            nxt[(t, i)] = (t + 1, j)
    for b in P['bridges']:
        if b['g'] <= G_fill:
            nxt[b['a']] = b['b']
    has_prev = set(nxt.values())
    tracks = []
    for t in range(P['T']):
        for j in range(len(P['src'][t])):
            if (t, j) in has_prev:
                continue
            tr, cur = [], (t, j)
            while cur is not None:
                tr.append(cur); cur = nxt.get(cur)
            tracks.append(tr)
    return tracks


# ----------------------------------------------------------------------------------------------- smoothers
def warp_state(M, b, th):
    return happly(M, b[None])[0], th + hrot(M)


def window_obs(P, obs, t, W):
    """Observations of a track (dict t -> j) in t-W..t+W of t's segment, mapped into frame t source coords."""
    out = []
    Gt_inv = None
    for a in range(t - W, t + W + 1):
        if a not in obs or a < 0 or a >= P['T'] or P['seg'][a] != P['seg'][t]:
            continue
        M = P['G'][t] @ np.linalg.inv(P['G'][a])
        b, L, th = P['enc'][a][obs[a]]
        b2, th2 = warp_state(M, b, th)
        s = P['scores'][a][obs[a]] if P['scores'][a] is not None else 1.0
        out.append((a - t, b2, L, th2, s))
    return out


def local_level_weights(steps, obs_idx, rvar, q):
    """RTS smoother of a local-level model on integer steps; returns weights over observations for the value at step 0.
    steps: sorted int array of candidate time offsets (window grid); obs_idx: indices into steps with an observation;
    rvar: measurement variance per observation. Computes smoothed mean at offset 0 as a linear combination."""
    n = len(steps); m = len(obs_idx)
    # propagate the identity basis: state mean expressed as weights over the m observations
    obs_at = {k: (o, rv) for o, (k, rv) in enumerate(zip(obs_idx, rvar))}
    xf = np.zeros((n, m)); Pf = np.zeros(n); xp = np.zeros((n, m)); Pp = np.zeros(n)
    x = None; Pv = None
    for k in range(n):
        if x is None:
            if k not in obs_at:
                xp[k] = np.nan; Pp[k] = np.inf; xf[k] = np.nan; Pf[k] = np.inf
                continue
            o, rv = obs_at[k]; x = np.zeros(m); x[o] = 1.0; Pv = rv
            xp[k] = x; Pp[k] = np.inf; xf[k] = x; Pf[k] = Pv
            continue
        xpr, Ppr = x, Pv + q
        xp[k] = xpr; Pp[k] = Ppr
        if k in obs_at:
            o, rv = obs_at[k]; Kg = Ppr / (Ppr + rv)
            e = np.zeros(m); e[o] = 1.0
            x = xpr + Kg * (e - xpr); Pv = (1 - Kg) * Ppr
        else:
            x, Pv = xpr, Ppr
        xf[k] = x; Pf[k] = Pv
    # backward RTS
    k0 = int(np.where(steps == 0)[0][0])
    last = max(obs_idx)
    xs = xf[last].copy()
    if k0 > last:   # extrapolation beyond the last observation (causal coast): random walk holds the last estimate
        return xs
    for k in range(last - 1, k0 - 1, -1):
        if not np.isfinite(Pf[k]):
            return None
        Cg = Pf[k] / Pp[k + 1]
        xs = xf[k] + Cg * (xs - xp[k + 1])
    if np.isnan(xs).any():
        return None
    return xs


def rts_at(P, obs, t, cfg):
    W = cfg['W']; dt = P['dt']; gamma = cfg['gamma']
    wo = window_obs(P, obs, t, W)
    if not wo:
        return None
    offs = [o[0] for o in wo]
    lo, hi = min(min(offs), 0), max(max(offs), 0)
    steps = np.arange(lo, hi + 1)
    oidx = [int(o - lo) for o in offs]
    rv = [1.0 / max(o[4], 0.05) ** gamma for o in wo]
    # reference for time unwrapping: obs at t if present, else nearest
    ref = min(wo, key=lambda o: abs(o[0]))[3]
    Bs = np.array([o[1] for o in wo]); Ls = np.array([o[2] for o in wo])
    Th = np.array([o[3] + 2 * np.pi * np.round((ref - o[3]) / (2 * np.pi)) for o in wo])
    out = []
    for grp, Y in (('base', Bs), ('L', Ls[:, None]), ('theta', Th)):
        q = 10.0 ** cfg[f'lq_{grp}'] * dt
        if q >= 1e6:
            if 0 in offs:
                out.append(Y[offs.index(0)]); continue
        w = local_level_weights(steps, oidx, rv, q)
        if w is None:
            return None
        out.append(w @ Y)
    return out[0], float(out[1][0]), out[2]


def sg_at(P, obs, t, cfg):
    W = cfg['sg_win'] // 2
    wo = window_obs(P, obs, t, W)
    if not wo:
        return None
    x = np.array([o[0] for o in wo], float)
    ref = min(wo, key=lambda o: abs(o[0]))[3]
    Y = np.array([np.concatenate([o[1], [o[2]], o[3] + 2 * np.pi * np.round((ref - o[3]) / (2 * np.pi))]) for o in wo])
    deg = min(2, len(wo) - 1)
    if len(wo) < 4:
        deg = min(deg, 1)
    if deg <= 0:
        y = Y.mean(0)
    else:
        V = np.vander(x, deg + 1)
        coef, *_ = np.linalg.lstsq(V, Y, rcond=None)
        y = coef[-1]
    return y[:2], float(y[2]), y[3:]


def _alpha(fc, dt):
    tau = 1.0 / (2 * np.pi * fc)
    return 1.0 / (1.0 + tau / dt)


def oneeuro_track(P, tr, cfg, G_fill):
    """Causal One Euro along one track; returns {t: (b, L, th, filled)} including coasted frames (<= G_fill)."""
    dt = P['dt']; out = {}
    x = dx = None; tprev = None
    obs = {t: j for t, j in tr}
    t_end = tr[-1][0]
    ts = list(range(tr[0][0], t_end + 1))
    # causal coasting after the last observation, up to G_fill frames, within the segment
    for g in range(1, G_fill + 1):
        if t_end + g < P['T'] and P['seg'][t_end + g] == P['seg'][t_end]:
            ts.append(t_end + g)
    last_obs_t = None
    for t in ts:
        if x is not None:
            M = P['G'][t] @ np.linalg.inv(P['G'][tprev])
            b, th = warp_state(M, x[0], x[2]); x = (b, x[1], th)
            dxb = M[:2, :2] @ dx[0]; dx = (dxb, dx[1], dx[2])
            tprev = t
        if t in obs:
            b, L, th = P['enc'][t][obs[t]]
            if x is None:
                x = (b.copy(), L, th.copy()); dx = (np.zeros(2), 0.0, np.zeros_like(th)); tprev = t
            else:
                th = th + 2 * np.pi * np.round((x[2] - th) / (2 * np.pi))
                sc = P['sc'][t]
                new_x, new_dx = [], []
                for k, (y, xo, dxo, unit) in enumerate(((b, x[0], dx[0], 1.0 / sc), (np.array([L]), np.array([x[1]]), np.array([dx[1]]), 1.0 / sc),
                                                         (th, x[2], dx[2], 180.0 / np.pi))):
                    d = (y - xo) / dt
                    ad = _alpha(cfg['dcutoff'], dt)
                    dh = dxo + ad * (d - dxo)
                    if k == 0:
                        mag = np.linalg.norm(dh) * unit; fc = cfg['mincutoff'] + cfg['beta'] * mag
                    else:
                        fc = cfg['mincutoff'] + cfg['beta'] * np.abs(dh) * unit
                    a = _alpha(fc, dt)
                    new_x.append(xo + a * (y - xo)); new_dx.append(dh)
                x = (new_x[0], float(new_x[1][0]), new_x[2]); dx = (new_dx[0], float(new_dx[1][0]), new_dx[2])
            last_obs_t = t
            out[t] = (x[0].copy(), x[1], x[2].copy(), False)
        else:
            if last_obs_t is not None and t - last_obs_t <= G_fill:
                out[t] = (x[0].copy(), x[1], x[2].copy(), True)
    return out


def _rts_series(Y, q, r=1.0, causal=False):
    """Full-length local-level RTS smoother of a (T, d) series (all observed, unit steps)."""
    T = len(Y); xf = np.zeros_like(Y); Pf = np.zeros(T); Pp = np.zeros(T)
    x, Pv = Y[0].copy(), r
    xf[0], Pf[0], Pp[0] = x, Pv, np.inf
    for k in range(1, T):
        Ppr = Pv + q; Kg = Ppr / (Ppr + r)
        x = x + Kg * (Y[k] - x); Pv = (1 - Kg) * Ppr
        xf[k], Pf[k], Pp[k] = x, Pv, Ppr
    if causal:
        return xf
    xs = xf.copy()
    for k in range(T - 2, -1, -1):
        xs[k] = xf[k] + Pf[k] / Pp[k + 1] * (xs[k + 1] - xf[k])
    return xs


def transform_variant(P, cfg):
    """'identity': no motion compensation (DIAGNOSTIC ONLY: ceiling for transform noise at rest; wrong under motion).
    'filter_inc': the same with the forward Kalman filter only (causal; for the One Euro variant).
    'smooth_inc': the pairwise ICP increments (angle, translation of the frame-t star centre) are smoothed with a
    local-level RTS (log10 q/r = lq_inc) per segment and re-composed, so per-step ICP noise is averaged."""
    T = P['T']; G = [None] * T
    if cfg['xform'] == 'identity':
        return [np.eye(3) for _ in range(T)]
    seg = P['seg']
    for sgi in np.unique(seg):
        ts = np.where(seg == sgi)[0]
        G[ts[0]] = np.eye(3)
        if len(ts) == 1:
            continue
        inc = []
        for t in ts[:-1]:
            M = P['Ts'][t]; c = np.array([P['crops'][t]['left'], P['crops'][t]['top']]) + 256 * P['sc'][t]
            phi = hrot(M); d = happly(M, c[None])[0] - c   # displacement of the crop centre
            inc.append(np.concatenate([[phi], d / P['sc'][t]]))
        inc = np.array(inc)
        sm = _rts_series(inc, 10.0 ** cfg.get('lq_inc', 0.0) * P['dt'], causal=cfg['xform'] == 'filter_inc') if len(inc) > 1 else inc
        for k, t in enumerate(ts[:-1]):
            phi = sm[k, 0]; d = sm[k, 1:] * P['sc'][t]
            c = np.array([P['crops'][t]['left'], P['crops'][t]['top']]) + 256 * P['sc'][t]
            R = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
            M = H(R, c + d - R @ c)
            G[t + 1] = M @ G[t]
    return G


# ----------------------------------------------------------------------------------------------- main entry
DEFAULT = dict(mode='rts', W=6, lq_base=0.0, lq_L=0.0, lq_theta=0.0, gamma=0, recon='delta', G=0, fill_supp=6.0,
               mincutoff=0.6, beta=0.05, dcutoff=1.0, sg_win=5, break_jump=True, K=8, tiphalf=False, causal_fill=None, xform='icp', lq_inc=0.0)


def smooth_unit(P, cfg):
    cfg = {**DEFAULT, **cfg}
    T = P['T']; mode = cfg['mode']; G_fill = int(cfg['G'])
    if cfg.get('xform', 'icp') != 'icp':
        P = dict(P, G=transform_variant(P, cfg))
    if int(cfg['K']) != P['K']:      # re-encode at another number of angles (cheap; links/transforms unchanged)
        P = dict(P, K=int(cfg['K']), enc=[[encode(p, int(cfg['K'])) for p in S] for S in P['src']])
    tracks = build_tracks(P, G_fill)
    res = [[] for _ in range(T)]          # (crop polyline, track id, filled)
    for tid, tr in enumerate(tracks):
        obs = {t: j for t, j in tr}
        if mode == 'oneeuro':
            est = oneeuro_track(P, tr, cfg, G_fill)
            items = sorted(est.items())
        else:
            ts = range(tr[0][0], tr[-1][0] + 1)
            items = []
            for t in ts:
                filled = t not in obs
                if mode == 'none' or (mode in ('sg',) and filled):
                    if filled:
                        continue
                    b, L, th = P['enc'][t][obs[t]]
                    items.append((t, (b, L, th, False)))
                    continue
                e = rts_at(P, obs, t, cfg) if mode == 'rts' else sg_at(P, obs, t, cfg)
                if e is None:
                    if filled:
                        continue
                    b, L, th = P['enc'][t][obs[t]]; e = (b, L, th)
                items.append((t, (e[0], e[1], e[2], filled)))
        for t, (b, L, th, filled) in items:
            if filled:
                p_src = decode(b, L, th)
            else:
                ob = P['src'][t][obs[t]]
                if cfg['tiphalf']:
                    if cfg['recon'] == 'delta':
                        b0, L0, th0 = P['enc'][t][obs[t]]
                        p_src = resample_n(ob, 100) + decode_tiphalf(ob, L, th) - decode_tiphalf(ob, L0, th0)
                    else:
                        p_src = decode_tiphalf(ob, L, th)
                elif cfg['recon'] == 'delta':
                    b0, L0, th0 = P['enc'][t][obs[t]]
                    p_src = resample_n(ob, 100) + decode(b, L, th) - decode(b0, L0, th0)
                else:
                    p_src = decode(b, L, th)
            res[t].append((to_crop(p_src, P['crops'][t]), tid, filled))
    out, nfill, nfill_supp = [], 0, 0
    for t in range(T):
        obs_arms = [r[0] for r in res[t] if not r[2]]
        arms, ids, fl = [], [], []
        for p, tid, filled in res[t]:
            if filled:
                q = resample(p, 2.0)
                if obs_arms and min(chamfer(q, resample(o, 2.0)) for o in obs_arms) < cfg['fill_supp']:
                    nfill_supp += 1; continue
                nfill += 1
            arms.append(p); ids.append(tid); fl.append(filled)
        out.append({'arms': arms, 'ids': ids, 'filled': fl})
    return out, dict(n_fill=nfill, n_fill_supp=nfill_supp, n_tracks=len(tracks))


def process(frames, ctx, **kw):
    """Harness entry point (run_postproc.py --internals --base h9). Offline unless mode='oneeuro'."""
    cfg = {**DEFAULT, **kw}
    P = prep(frames, ctx, break_jump=cfg['break_jump'], K=cfg['K'])
    out, _ = smooth_unit(P, cfg)
    return [{'arms': o['arms'], 'ids': o['ids']} for o in out]
