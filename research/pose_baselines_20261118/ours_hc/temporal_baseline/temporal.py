"""Temporal-stability baseline (2026-11-26) on the two unlabelled clips, five methods.

Extends analysis/video_downstream/clips.py (copied helpers in common_copy.py; originals untouched).
Per method and clip:
  (1) arm-count flicker: |n(t+1)-n(t)|, fraction of transitions with a change, variance of n in 30-s windows
      (windows at rest = median image activity < REST_ACT grey levels; flip_i2 has none, so its 10-s block
      variance is also given);
  (2) linking t -> t+1: ICP initial alignment of all arm points, Hungarian on symmetric Chamfer (gate 16
      crop-px equivalents), rigid refit (trimmed Kabsch on arc-length-matched points of linked arms), relink;
      unlinked arms -> appear / vanish / split / merge / jump events per 100 arm-frames; tracks = chains of
      links, mean track length (frames);
  (3) jitter after the rigid refit: residual tip and base displacement, |delta arc length| per linked arm (source px);
  (4) H9 event list, 20 worst, with before/after images in events/.
Paired block bootstrap over time (same resampled blocks for both methods), method - h9, ratio of pooled sums.

python temporal.py  -> results/temporal_<clip>.json, results/events_h9_all.json, results/summary.txt, events/*.jpg
"""
import json, os
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import cv2
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from common_copy import load_arms, resample, chamfer, arc_length

ROOT = Path('$CAMPAIGN')
OUT = ROOT / 'ours_hc' / 'temporal_baseline'
METHODS = ['h9', 'ours', 'stage1', 'd4', 'yolo_pose']
REF = 'h9'
CLIPS = {'flip_i2': dict(dt=0.5, block=20), 'sleepy_t04A': dict(dt=1.0, block=30)}
GATE = 16.0          # crop px (x side/512 -> source px)
JUMP_TIP = 16.0      # linked arm whose residual tip moves more than this (crop px) is also a 'jump' event
REST_ACT = 2.0       # grey levels; sleepy windows 0.65-0.95, flip 3.5-17
SEED, NBOOT, NPROC = 20261126, 2000, 12


def to_src(a, c):
    return a * (c['side'] / 512.0) + np.array([c['left'], c['top']])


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


def kabsch(P, Q):
    mp, mq = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - mp).T @ (Q - mq))
    D = np.diag([1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, mq - mp @ R.T


def at_arclen(p, s):
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    keep = np.concatenate([[True], seg > 1e-12])
    return np.stack([np.interp(s, cum[keep], p[keep, 0]), np.interp(s, cum[keep], p[keep, 1])], 1)


def rigid_from_links(A, B, L, step=4.0, trim=0.8):
    """Trimmed Kabsch on points at equal arc length from the base of each linked pair (A -> B)."""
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


def one_sided(a, b):
    """Mean distance from points of a to the polyline points of b."""
    return float(cKDTree(b).query(a)[0].mean())


def transition(args):
    """Links, residuals and classified events for one transition t -> t+1 of one method."""
    A, B, side = args                      # lists of source-px arms (resampled 2 px)
    sc = side / 512.0
    g = GATE * sc
    out = {'nA': len(A), 'nB': len(B), 'links': [], 'tip': [], 'base': [], 'dlen': [], 'ch': [], 'events': [],
           'rot_deg': np.nan, 'trans': np.nan}
    if not A or not B:
        out['events'] = [dict(kind='vanish', a=i, b=None, sev=arc_length(A[i])) for i in range(len(A))] + \
                        [dict(kind='appear', a=None, b=j, sev=arc_length(B[j])) for j in range(len(B))]
        return out
    R, t = icp(np.concatenate(A), np.concatenate(B))
    L, _ = hung([a @ R.T + t for a in A], B, g)
    for _ in range(2):                          # rigid refit from linked arm points, then relink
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
            out['events'].append(dict(kind='jump', a=i, b=j, sev=out['tip'][-1], linked=True))
    la = {i for i, _ in L}; lb = {j for _, j in L}
    ua = [i for i in range(len(A)) if i not in la]; ub = [j for j in range(len(B)) if j not in lb]
    # unlinked arm pairs that are each other's match within 3 gates: the arm jumped beyond the gate
    jumped_a, jumped_b = set(), set()
    if ua and ub:
        Lj, Cj = hung([Ar[i] for i in ua], [B[j] for j in ub], 3 * g)
        for ii, jj in Lj:
            i, j = ua[ii], ub[jj]
            jumped_a.add(i); jumped_b.add(j)
            out['events'].append(dict(kind='jump', a=i, b=j, sev=float(np.linalg.norm(Ar[i][-1] - B[j][-1])),
                                      linked=False, ch=float(Cj[ii, jj])))
    for j in ub:
        if j in jumped_b:
            continue
        d = [one_sided(B[j], Ar[i]) for i in range(len(A))]
        i = int(np.argmin(d))
        kind = 'split' if (d[i] <= g and i in la) else 'appear'
        out['events'].append(dict(kind=kind, a=i if kind == 'split' else None, b=j, sev=arc_length(B[j]),
                                  near=float(d[i]), pb=dict(L).get(i) if kind == 'split' else None))
    for i in ua:
        if i in jumped_a:
            continue
        d = [one_sided(Ar[i], B[j]) for j in range(len(B))]
        j = int(np.argmin(d))
        kind = 'merge' if (d[j] <= g and j in lb) else 'vanish'
        out['events'].append(dict(kind=kind, a=i, b=j if kind == 'merge' else None, sev=arc_length(A[i]),
                                  near=float(d[j]), pa={b_: a_ for a_, b_ in L}.get(j) if kind == 'merge' else None))
    return out


def activity(base, f0, f1):
    """Method-independent motion (copied from video_downstream/clips.py)."""
    a = cv2.imread(str(base / f0['image']), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    b = cv2.imread(str(base / f1['image']), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    c0, c1 = f0['crop'], f1['crop']
    s = c0['side'] / c1['side']
    ox = (c0['left'] - c1['left']) * 512 / c1['side']; oy = (c0['top'] - c1['top']) * 512 / c1['side']
    M = np.array([[s, 0, ox], [0, s, oy]], np.float32)
    bw = cv2.warpAffine(b, M, (512, 512), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR, borderValue=-1)
    yy, xx = np.mgrid[:512, :512]
    ok = (bw >= 0) & ((xx - 256) ** 2 + (yy - 256) ** 2 <= 200 ** 2)
    return float(np.abs(a[ok] - bw[ok]).mean())


def build_tracks(F, trans, tr):
    """Chain links into tracks. Returns per-frame arm->track id, list of track lengths, starts per frame."""
    tid = [None] * F
    nxt = 0
    lengths = []
    tmap = {t: k for k, t in enumerate(trans)}
    for t in range(F):
        n = tr['n'][t]
        ids = [-1] * n
        if t - 1 in tmap:
            for i, j in tr['rec'][tmap[t - 1]]['links']:
                ids[j] = tid[t - 1][i]; lengths[ids[j]] += 1
        for j in range(n):
            if ids[j] < 0:
                ids[j] = nxt; nxt += 1; lengths.append(1)
        tid[t] = ids
    start_frame = {}
    for t in range(F):
        for k in tid[t]:
            start_frame.setdefault(k, t)
    return tid, np.array(lengths), start_frame


COL = {'appear': (0, 200, 0), 'vanish': (0, 0, 255), 'jump': (0, 140, 255), 'split': (255, 0, 255), 'merge': (255, 200, 0)}


def draw_event(clip, fr, P, t, ev, path, title):
    """Full crops of frames t and t+1 plus a zoom on the event arm(s). Event arm thick in the kind colour
    (base ring, tip dot); for split/merge the overlapped partner arm is yellow; other arms grey."""
    base = ROOT / 'viz' / 'clips' / clip
    frames = [(fr[t], ev['a'], ev.get('pa')), (fr[t + 1], ev['b'], ev.get('pb'))]
    if ev['kind'] in ('appear', 'split'):
        frames[0] = (fr[t], None, ev['a'] if ev['kind'] == 'split' else None)
    if ev['kind'] in ('vanish', 'merge'):
        frames[1] = (fr[t + 1], None, ev['b'] if ev['kind'] == 'merge' else None)
    # zoom box in source px around all highlighted arms
    pts = []
    for f, hl, pt in frames:
        arms = load_arms(P[f['uid']])
        for k in (hl, pt):
            if k is not None and k < len(arms):
                pts.append(to_src(arms[k], f['crop']))
    pts = np.concatenate(pts) if pts else np.array([[256.0, 256.0]])
    s0 = fr[t]['crop']['side'] / 512
    c = (pts.min(0) + pts.max(0)) / 2
    half = max((pts.max(0) - pts.min(0)).max() / 2 + 30 * s0, 80 * s0)
    full, zoom = [], []
    for side_i, (f, hl, pt) in enumerate(frames):
        im = cv2.imread(str(base / f['image']))
        arms = load_arms(P[f['uid']])
        sc = f['crop']['side'] / 512
        lw = max(1, int(round(2 * 512 / (2 * half / sc) * 0.6)))
        def paint(img, z, w):
            for k, a in enumerate(arms):
                if k in (hl, pt):
                    continue
                p = np.int32(np.round(z(a)))
                cv2.polylines(img, [p], False, (190, 190, 190), w, cv2.LINE_AA); cv2.circle(img, tuple(p[-1]), w + 1, (190, 190, 190), -1)
            if hl is not None and hl < len(arms):
                p = np.int32(np.round(z(arms[hl])))
                cv2.polylines(img, [p], False, COL[ev['kind']], 2 * w + 1, cv2.LINE_AA)
                cv2.circle(img, tuple(p[-1]), 2 * w + 3, COL[ev['kind']], -1); cv2.circle(img, tuple(p[0]), 2 * w + 2, COL[ev['kind']], 2)
            if pt is not None and pt < len(arms):
                p = np.int32(np.round(z(arms[pt])))
                cv2.polylines(img, [p], False, (0, 255, 255), w, cv2.LINE_AA); cv2.circle(img, tuple(p[-1]), w + 2, (0, 255, 255), -1)
        a = im.copy(); paint(a, lambda q: q, 2)
        cv2.putText(a, f"{'t' if side_i == 0 else 't+1'} f{f['frame']} n={len(arms)}", (8, 30), 0, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        full.append(cv2.resize(a, (256, 256), interpolation=cv2.INTER_AREA))
        # zoom: source box -> this crop's pixels, upsample to 256
        lo = (c - half - np.array([f['crop']['left'], f['crop']['top']])) / sc
        k_ = 256 / (2 * half / sc)
        M = np.array([[k_, 0, -lo[0] * k_], [0, k_, -lo[1] * k_]], np.float32)
        zi = cv2.warpAffine(im, M, (256, 256), flags=cv2.INTER_LINEAR, borderValue=(40, 40, 40))
        paint(zi, lambda q: (q - lo) * k_, 1)
        zoom.append(zi)
    img = np.hstack([full[0], full[1], zoom[0], zoom[1]])
    head = np.zeros((26, img.shape[1], 3), np.uint8)
    cv2.putText(head, title, (6, 18), 0, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    out = np.vstack([head, img])
    cv2.imwrite(str(path), out, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return out


def ratio_boot(bidx, nB, W, num_m, den_m, num_r, den_r, msk):
    """Paired block bootstrap of (sum num_m / sum den_m) - (sum num_r / sum den_r)."""
    S = [np.bincount(bidx[msk], x[msk], nB) for x in (num_m, den_m, num_r, den_r)]
    vm = S[0].sum() / S[1].sum() if S[1].sum() else np.nan
    vr = S[2].sum() / S[3].sum() if S[3].sum() else np.nan
    with np.errstate(invalid='ignore', divide='ignore'):
        d = (W @ S[0]) / (W @ S[1]) - (W @ S[2]) / (W @ S[3])
    d = d[np.isfinite(d)]
    ci = [float(x) for x in np.percentile(d, [2.5, 97.5])] if len(d) else [np.nan, np.nan]
    return {'method': float(vm), 'ref': float(vr), 'diff': float(vm - vr), 'ci95': ci}


def main():
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    all_events = []
    summary = {}
    for clip, cfg in CLIPS.items():
        base = ROOT / 'viz' / 'clips' / clip
        fr = [json.loads(l) for l in open(base / 'frames.jsonl')]
        fr = [f for f in fr if f['detected']]
        F = len(fr)
        P = {m: json.load(open(base / 'preds_base' / f'{m}.json')) for m in METHODS}
        times = np.array([f['time_s'] for f in fr])
        trans = [t for t in range(F - 1) if abs(times[t + 1] - times[t] - cfg['dt']) < 1e-6]
        T = len(trans)
        sa = {m: [[resample(to_src(a, f['crop']), 2.0) for a in load_arms(P[m][f['uid']])] for f in fr] for m in METHODS}
        with Pool(NPROC) as pool:
            acts = np.array(pool.starmap(activity, [(base, fr[t], fr[t + 1]) for t in trans]))
            recs = {m: pool.map(transition, [(sa[m][t], sa[m][t + 1], fr[t]['crop']['side']) for t in trans], chunksize=4)
                    for m in METHODS}
        blk = np.array([t // cfg['block'] for t in trans]); ub = np.unique(blk)
        bidx = np.searchsorted(ub, blk); nB = len(ub)
        bact = np.array([np.median(acts[bidx == b]) for b in range(nB)])
        rng = np.random.default_rng(SEED)
        W = np.stack([np.bincount(rng.integers(0, nB, nB), minlength=nB) for _ in range(NBOOT)]).astype(float)
        allT = np.ones(T, bool)
        # 30-s count windows (non-overlapping, frames), rest = median activity of the window's transitions < REST_ACT
        wlen = int(round(30 / cfg['dt']))
        wins = [list(range(s, min(F, s + wlen))) for s in range(0, F, wlen)]
        wins = [w for w in wins if len(w) >= wlen // 2]
        wact = [np.median([acts[k] for k, t in enumerate(trans) if w[0] <= t < w[-1]]) for w in wins]
        rest_w = [k for k, a in enumerate(wact) if a < REST_ACT]
        res = {'clip': clip, 'frames': F, 'transitions': T, 'blocks': nB, 'block_transitions': cfg['block'],
               'activity_block_median': bact.round(3).tolist(), 'windows_30s': len(wins), 'rest_windows_30s': rest_w,
               'window_activity': np.round(wact, 3).tolist(), 'methods': {}, 'vs_h9': {}}
        per = {}
        for m in METHODS:
            n = np.array([len(sa[m][t]) for t in range(F)], float)
            rec = recs[m]
            tr = {'n': [len(x) for x in sa[m]], 'rec': rec}
            tid, lengths, start_frame = build_tracks(F, trans, tr)
            dn = np.array([abs(n[t + 1] - n[t]) for t in trans])
            armf = np.array([(r['nA'] + r['nB']) / 2 for r in rec])
            kinds = ['appear', 'vanish', 'split', 'merge', 'jump']
            kc = {k: np.array([sum(e['kind'] == k for e in r['events']) for r in rec], float) for k in kinds}
            unl = np.array([(r['nA'] - len(r['links'])) + (r['nB'] - len(r['links'])) for r in rec], float)
            nl = np.array([len(r['links']) for r in rec], float)
            sums = {k: np.array([sum(r[k]) for r in rec]) for k in ('tip', 'base', 'dlen', 'ch')}
            # track starts per transition block (a track starting at frame s>0 is charged to transition s-1)
            starts = np.zeros(T); tpos = {t: k for k, t in enumerate(trans)}
            first = 0
            for k_, s in start_frame.items():
                if s - 1 in tpos:
                    starts[tpos[s - 1]] += 1
                else:
                    first += 1             # tracks alive in the first frame (or after a detection gap)
            arm_frames_t = np.array([n[t + 1] for t in trans])   # arm-frames gained per transition
            per[m] = dict(n=n, dn=dn, armf=armf, kc=kc, unl=unl, nl=nl, sums=sums, starts=starts,
                          armft=arm_frames_t, first=first)
            vals, cnts = np.unique(n, return_counts=True)
            wv_rest = [float(np.var(n[wins[k]])) for k in rest_w]
            wv_all = [float(np.var(n[w])) for w in wins]
            bv = [float(np.var(n[[t for k, t in enumerate(trans) if bidx[k] == b] + [trans[np.flatnonzero(bidx == b)[-1]] + 1]]))
                  for b in range(nB)]
            def q(key):
                v = np.concatenate([r[key] for r in rec] or [[]])
                return {'mean': float(v.mean()), 'median': float(np.median(v)), 'p90': float(np.percentile(v, 90))} if len(v) else None
            d = {'count_mean': float(n.mean()), 'count_mode': int(vals[cnts.argmax()]), 'frac_at_mode': float(cnts.max() / F),
                 'count_absdiff': float(dn.mean()), 'count_change_frac': float((dn > 0).mean()),
                 'count_var_30s_rest': float(np.mean(wv_rest)) if wv_rest else None,
                 'count_var_30s_all': float(np.mean(wv_all)), 'count_var_block': float(np.mean(bv)),
                 'unlinked_per100': float(100 * unl.sum() / armf.sum()),
                 **{f'{k}_per100': float(100 * kc[k].sum() / armf.sum()) for k in kinds},
                 'n_tracks': int(len(lengths)), 'track_len_mean': float(lengths.mean()),
                 'track_len_median': float(np.median(lengths)),
                 'track_len_armframe_weighted': float((lengths ** 2).sum() / lengths.sum()),
                 'tip': q('tip'), 'base': q('base'), 'dlen': q('dlen'), 'ch': q('ch'),
                 'rot_deg_abs_median': float(np.nanmedian(np.abs([r['rot_deg'] for r in rec]))),
                 'trans_median': float(np.nanmedian([r['trans'] for r in rec]))}
            if clip == 'flip_i2':
                d['frac_eq7'] = float((n == 7).mean())
            res['methods'][m] = d
            if m == REF:
                for k, r in enumerate(rec):
                    t = trans[k]
                    for e in r['events']:
                        a_tid = tid[t][e['a']] if e['a'] is not None else None
                        b_tid = tid[t + 1][e['b']] if e['b'] is not None else None
                        note = ''
                        if e['kind'] == 'vanish' and t + 2 < F:
                            back = [one_sided(sa[m][t][e['a']], x) for x in sa[m][t + 2]]
                            if back and min(back) <= GATE * fr[t]['crop']['side'] / 512 and \
                                    start_frame[tid[t + 2][int(np.argmin(back))]] == t + 2:
                                note = 'returns at t+2 (one-frame dropout)'
                        if e['kind'] == 'appear':
                            L = lengths[b_tid]
                            if L <= 2:
                                note = f'spurious: lives {int(L)} frame(s)'
                        all_events.append(dict(clip=clip, t_index=t, frame=fr[t]['frame'], frame_next=fr[t + 1]['frame'],
                                               time_s=float(times[t]), kind=e['kind'], arm_t=e['a'], arm_t1=e['b'],
                                               track_t=a_tid, track_t1=b_tid, pa=e.get('pa'), pb=e.get('pb'),
                                               poly=(sa[m][t + 1][e['b']] if e['kind'] in ('appear', 'split')
                                                     else sa[m][t][e['a']]), gate_src=GATE * fr[t]['crop']['side'] / 512,
                                               sev_src_px=round(float(e['sev']), 2),
                                               sev_crop_px=round(float(e['sev']) * 512 / fr[t]['crop']['side'], 2),
                                               activity=round(float(acts[k]), 3), note=note,
                                               linked=e.get('linked'), n_t=r['nA'], n_t1=r['nB']))
        # paired bootstrap vs h9
        R = per[REF]
        for m in METHODS:
            if m == REF:
                continue
            M = per[m]; c = {}
            one = np.ones(T)
            c['count_absdiff'] = ratio_boot(bidx, nB, W, M['dn'], one, R['dn'], one, allT)
            c['unlinked_per100'] = ratio_boot(bidx, nB, W, 100 * M['unl'], M['armf'], 100 * R['unl'], R['armf'], allT)
            for k in ['appear', 'vanish', 'split', 'merge', 'jump']:
                c[f'{k}_per100'] = ratio_boot(bidx, nB, W, 100 * M['kc'][k], M['armf'], 100 * R['kc'][k], R['armf'], allT)
            for k in ('tip', 'base', 'dlen', 'ch'):
                c[k] = ratio_boot(bidx, nB, W, M['sums'][k], M['nl'], R['sums'][k], R['nl'], allT)
            # mean track length = arm-frames / tracks; block-wise: arm-frames gained vs track starts (first frame
            # tracks are charged to block 0)
            def tl(X):
                num = X['armft'].copy(); den = X['starts'].copy()
                uncovered = sorted(set(range(F)) - {t + 1 for t in trans})   # first frame and frames after gaps
                num[0] += X['n'][uncovered].sum(); den[0] += X['first']
                return num, den
            nm_, dm_ = tl(M); nr_, dr_ = tl(R)
            c['track_len_mean'] = ratio_boot(bidx, nB, W, nm_, dm_, nr_, dr_, allT)
            # count variance in 30-s windows at rest: bootstrap over rest windows
            if len(res['rest_windows_30s']) >= 3:
                vm_ = np.array([np.var(M['n'][wins[k]]) for k in res['rest_windows_30s']])
                vr_ = np.array([np.var(R['n'][wins[k]]) for k in res['rest_windows_30s']])
                nw = len(vm_); rr = np.random.default_rng(SEED + 1)
                Ww = np.stack([np.bincount(rr.integers(0, nw, nw), minlength=nw) for _ in range(NBOOT)]).astype(float)
                dd = (Ww @ (vm_ - vr_)) / nw
                c['count_var_30s_rest'] = {'method': float(vm_.mean()), 'ref': float(vr_.mean()),
                                           'diff': float(vm_.mean() - vr_.mean()),
                                           'ci95': [float(x) for x in np.percentile(dd, [2.5, 97.5])]}
            else:   # flip: no rest window; use the 10-s bootstrap blocks
                bvm = np.array([np.var(M['n'][[t for k, t in enumerate(trans) if bidx[k] == b] + [trans[np.flatnonzero(bidx == b)[-1]] + 1]]) for b in range(nB)])
                bvr = np.array([np.var(R['n'][[t for k, t in enumerate(trans) if bidx[k] == b] + [trans[np.flatnonzero(bidx == b)[-1]] + 1]]) for b in range(nB)])
                dd = (W @ (bvm - bvr)) / nB
                c['count_var_block'] = {'method': float(bvm.mean()), 'ref': float(bvr.mean()), 'diff': float(bvm.mean() - bvr.mean()),
                                        'ci95': [float(x) for x in np.percentile(dd, [2.5, 97.5])]}
            res['vs_h9'][m] = c
        json.dump(res, open(OUT / 'results' / f'temporal_{clip}.json', 'w'), indent=1)
        summary[clip] = res
        np.savez(OUT / 'results' / f'series_{clip}.npz', activity=acts, trans_t=np.array(trans), time_s=times,
                 **{f'{m}__n': per[m]['n'] for m in METHODS})
        print(clip, 'done', F, T, 'rest windows', len(rest_w), '/', len(wins), flush=True)
    # H9 events: rank by severity in crop px (comparable across clips); group repeats of the same instability
    # (same clip, within 30 s, event arms within 2 gates) into episodes and list the 20 worst episodes
    all_events.sort(key=lambda e: -e['sev_crop_px'])
    episodes = []
    for e in all_events:
        for ep in episodes:
            h = ep['events'][0]
            if h['clip'] == e['clip'] and abs(h['time_s'] - e['time_s']) <= 30 and \
                    min(one_sided(e['poly'], h['poly']), one_sided(h['poly'], e['poly'])) <= 2 * e['gate_src']:
                ep['events'].append(e); break
        else:
            episodes.append({'events': [e]})
    from collections import Counter
    top = []
    for ep in episodes[:20]:
        h = dict(ep['events'][0])
        fs = [x['frame'] for x in ep['events']]
        h['episode_events'] = len(ep['events']); h['episode_frames'] = [min(fs), max(fs) + 1]
        h['episode_kinds'] = dict(Counter(x['kind'] for x in ep['events']))
        top.append(h)
    for e in all_events:
        e.pop('poly'); e.pop('gate_src')
    for h in top:
        h.pop('poly', None); h.pop('gate_src', None)
    json.dump(all_events, open(OUT / 'results' / 'events_h9_all.json', 'w'), indent=1)
    Pcache = {c: json.load(open(ROOT / 'viz' / 'clips' / c / 'preds_base' / f'{REF}.json')) for c in CLIPS}
    frc = {c: [f for f in (json.loads(l) for l in open(ROOT / 'viz' / 'clips' / c / 'frames.jsonl')) if f['detected']]
           for c in CLIPS}
    sheet = []
    for r, e in enumerate(top, 1):
        ev = {'kind': e['kind'], 'a': e['arm_t'], 'b': e['arm_t1'], 'pa': e['pa'], 'pb': e['pb']}
        name = f"{r:02d}_{e['clip']}_f{e['frame']:05d}_{e['kind']}.jpg"
        e['image'] = f'events/{name}'
        title = (f"#{r} {e['clip']} f{e['frame']}->{e['frame_next']} {e['kind']} sev {e['sev_crop_px']:.0f} crop-px; "
                 f"episode {e['episode_events']} ev f{e['episode_frames'][0]}-{e['episode_frames'][1]} {e['note']}")
        sheet.append(draw_event(e['clip'], frc[e['clip']], Pcache[e['clip']], e['t_index'], ev, OUT / 'events' / name, title))
    rows = [np.hstack(sheet[i:i + 2]) if i + 1 < len(sheet) else np.hstack([sheet[i], np.zeros_like(sheet[i])])
            for i in range(0, len(sheet), 2)]
    cv2.imwrite(str(OUT / 'events' / 'contact_sheet.jpg'), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])
    json.dump(top, open(OUT / 'results' / 'events_h9_top20.json', 'w'), indent=1)
    write_summary(summary, top, all_events)


def write_summary(S, top, all_events):
    L = []
    keys = ['count_mean', 'frac_at_mode', 'count_absdiff', 'count_change_frac', 'count_var_30s_rest', 'count_var_block',
            'unlinked_per100', 'appear_per100', 'vanish_per100', 'split_per100', 'merge_per100', 'jump_per100',
            'n_tracks', 'track_len_mean', 'track_len_armframe_weighted']
    for clip, r in S.items():
        L.append(f'===== {clip}  frames {r["frames"]} transitions {r["transitions"]} blocks {r["blocks"]}x{r["block_transitions"]}'
                 f'  rest 30-s windows {len(r["rest_windows_30s"])}/{r["windows_30s"]}')
        L.append('metric'.ljust(30) + ''.join(m.rjust(11) for m in METHODS))
        for k in keys:
            v = [r['methods'][m].get(k) for m in METHODS]
            L.append(k.ljust(30) + ''.join(('%11.3f' % x if x is not None else '         NA') for x in v))
        for k in ('tip', 'base', 'dlen', 'ch'):
            for s in ('mean', 'median', 'p90'):
                L.append(f'{k}_{s}_srcpx'.ljust(30) + ''.join('%11.2f' % r['methods'][m][k][s] for m in METHODS))
        L.append('-- method - h9, paired block bootstrap 95% CI (* excludes 0)')
        for k in list(r['vs_h9'][METHODS[1]].keys()):
            parts = []
            for m in METHODS[1:]:
                x = r['vs_h9'][m][k]
                star = '*' if x['ci95'][0] > 0 or x['ci95'][1] < 0 else ' '
                parts.append(f"{m} {x['diff']:+.3f}[{x['ci95'][0]:+.3f},{x['ci95'][1]:+.3f}]{star}")
            L.append(k.ljust(20) + ' | '.join(parts))
    L.append('===== H9 instability episodes, 20 worst by worst-event severity (crop px; arm length for appear/vanish/split/merge, residual tip '
             'displacement for jump)')
    from collections import Counter
    L.append('all H9 events: ' + str(dict(Counter((e['clip'], e['kind']) for e in all_events))))
    for i, e in enumerate(top, 1):
        L.append(f"{i:2d} {e['clip']:12s} frame {e['frame']:5d}->{e['frame_next']:5d} {e['kind']:7s} arm_t={e['arm_t']} "
                 f"arm_t1={e['arm_t1']} sev {e['sev_crop_px']:6.1f} crop-px ({e['sev_src_px']:.0f} src) n {e['n_t']}->{e['n_t1']} "
                 f"act {e['activity']:.2f} episode {e['episode_events']} ev f{e['episode_frames'][0]}-{e['episode_frames'][1]} "
                 f"{e['episode_kinds']} {e['note']}  {e['image']}")
    open(OUT / 'results' / 'summary.txt', 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
