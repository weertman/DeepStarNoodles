"""(1)-(3) Temporal stability on the two unlabelled clips (flip_i2, sleepy_t04A).

python clips.py   -> results/clips_<clip>.json, results/series_<clip>.npz
"""
import json
from multiprocessing import Pool
import numpy as np
import cv2
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from common import (ROOT, OUT, METHODS, OTHERS, SEED, NBOOT, load_arms, resample, chamfer, frame_measures, arc_length,
                    curvature_smooth)

CLIPS = {'flip_i2': dict(dt=0.5, block=20), 'sleepy_t04A': dict(dt=1.0, block=30)}
GATES = (8, 16, 32)     # link gates in crop-px equivalents (x side/512 -> source px)
LINK_GATE = 16
LEARNED = [m for m in METHODS if m != 'classical']
MEAS = ['n', 'fold_asym', 'fold_asym_cons', 'len_iqr', 'curv_med', 'curv_med_s8', 'len_med']


def to_src(a, c):
    return a * (c['side'] / 512.0) + np.array([c['left'], c['top']])


def icp(A, B, iters=30, trim=0.8):
    """Rigid (R, t) mapping point set A onto B; trimmed point-to-point ICP, identity start."""
    R, t = np.eye(2), np.zeros(2)
    tree = cKDTree(B)
    for _ in range(iters):
        Ap = A @ R.T + t
        d, j = tree.query(Ap)
        keep = d <= np.quantile(d, trim)
        P, Q = A[keep], B[j[keep]]
        mp, mq = P.mean(0), Q.mean(0)
        U, _, Vt = np.linalg.svd((P - mp).T @ (Q - mq))
        D = np.diag([1, np.sign(np.linalg.det(Vt.T @ U.T))])
        Rn = Vt.T @ D @ U.T
        tn = mq - mp @ Rn.T
        if np.allclose(Rn, R, atol=1e-7) and np.allclose(tn, t, atol=1e-5):
            R, t = Rn, tn
            break
        R, t = Rn, tn
    return R, t


def link(As, Bs, gate):
    """Hungarian on Chamfer; returns list of (i, j, cost) with cost <= gate."""
    if not As or not Bs:
        return []
    C = np.array([[chamfer(a, b) for b in Bs] for a in As])
    r, c = linear_sum_assignment(C)
    return [(i, j, C[i, j]) for i, j in zip(r, c) if C[i, j] <= gate]


def greedy_match(As, Bs, tol):
    pairs = sorted((chamfer(a, b), i, j) for i, a in enumerate(As) for j, b in enumerate(Bs))
    ui, uj, out = set(), set(), {}
    for c, i, j in pairs:
        if c > tol or i in ui or j in uj:
            continue
        out[i] = j; ui.add(i); uj.add(j)
    return out


def activity(base, f0, f1):
    """Method-independent motion: mean |grey diff| after mapping crop t+1 into crop t's source frame."""
    a = cv2.imread(str(base / f0['image']), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    b = cv2.imread(str(base / f1['image']), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    c0, c1 = f0['crop'], f1['crop']
    s = c0['side'] / c1['side']
    ox = (c0['left'] - c1['left']) * 512 / c1['side']; oy = (c0['top'] - c1['top']) * 512 / c1['side']
    M = np.array([[s, 0, ox], [0, s, oy]], np.float32)       # crop-t pixel -> crop-t+1 pixel
    bw = cv2.warpAffine(b, M, (512, 512), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR, borderValue=-1)
    yy, xx = np.mgrid[:512, :512]
    ok = (bw >= 0) & ((xx - 256) ** 2 + (yy - 256) ** 2 <= 200 ** 2)
    return float(np.abs(a[ok] - bw[ok]).mean())


def frame_job(args):
    clip, fr, P = args
    base = ROOT / 'viz' / 'clips' / clip
    out = {}
    srcarms = {}
    for m in METHODS:
        out[m] = []
        srcarms[m] = []
        for f in fr:
            c = f['crop']; arms = load_arms(P[m][f['uid']]); s = c['side'] / 512
            meas = frame_measures(arms, scale=s)
            o_src = to_src(meas['origin'], c) if len(arms) else np.array([np.nan, np.nan])
            out[m].append(dict(meas, origin_src=o_src))
            srcarms[m].append([resample(to_src(a, c), 2.0) for a in arms])
    return out, srcarms


def transition(args):
    """All per-transition stats for one transition t -> t+1, every method."""
    sa0, sa1, side0 = args            # dict m -> list of source arms (resampled 2 px)
    scale = side0 / 512
    res = {}
    for m in METHODS:
        A, B = sa0[m], sa1[m]
        r = {'nA': len(A), 'nB': len(B)}
        for g in GATES:
            L = link(A, B, g * scale)
            r[f'unlinked_{g}'] = (len(A) - len(L)) + (len(B) - len(L))
        L = link(A, B, LINK_GATE * scale)
        r['raw_ch'] = [c for _, _, c in L]
        r['raw_tip'] = [float(np.linalg.norm(A[i][-1] - B[j][-1])) for i, j, _ in L]
        if A and B:
            R, t = icp(np.concatenate(A), np.concatenate(B))
            Ar = [a @ R.T + t for a in A]
            r['rot_deg'] = float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))); r['trans'] = float(np.linalg.norm(t))
        else:
            Ar = []
            r['rot_deg'] = np.nan; r['trans'] = np.nan
        Lr = link(Ar, B, LINK_GATE * scale)
        r['res_links'] = [(int(i), int(j)) for i, j, _ in Lr]
        r['res_ch'] = [float(c) for _, _, c in Lr]
        r['res_tip'] = [float(np.linalg.norm(Ar[i][-1] - B[j][-1])) for i, j, _ in Lr]
        r['res_base'] = [float(np.linalg.norm(Ar[i][0] - B[j][0])) for i, j, _ in Lr]
        r['unlinked_res'] = (len(A) - len(Lr)) + (len(B) - len(Lr))
        # per-arm inputs of the downstream measures: change of arc length and smoothed curvature over a link
        r['res_dlen'] = [abs(arc_length(A[i]) - arc_length(B[j])) for i, j, _ in Lr]
        r['res_dcurv'] = [abs(curvature_smooth(A[i], 8.0) - curvature_smooth(B[j], 8.0)) for i, j, _ in Lr]
        res[m] = r
    # shared arms (ours <-> method in both frames, both linked consistently)
    tol = 8 * scale
    for m in OTHERS:
        mt0 = greedy_match(sa0['ours'], sa0[m], tol)
        mt1 = greedy_match(sa1['ours'], sa1[m], tol)
        lo = {i: (j, k) for k, (i, j) in enumerate(res['ours']['res_links'])}
        lm = {i: (j, k) for k, (i, j) in enumerate(res[m]['res_links'])}
        KEYS = {'ch': 'res_ch', 'tip': 'res_tip', 'dlen': 'res_dlen', 'dcurv': 'res_dcurv'}
        so = {k: [] for k in KEYS}; sm = {k: [] for k in KEYS}; n_cand = len(mt0)
        for i, j in mt0.items():
            if i in lo and j in lm and mt1.get(lo[i][0]) == lm[j][0]:
                for k, rk in KEYS.items():
                    so[k].append(res['ours'][rk][lo[i][1]]); sm[k].append(res[m][rk][lm[j][1]])
        res[m]['shared'] = {'n_cand': n_cand, **{f'ours_{k}': so[k] for k in KEYS}, **{f'm_{k}': sm[k] for k in KEYS}}
    return res


def boot_paired(unit_idx, nU, W, vo, vm, cnt):
    ok = np.isfinite(vo) & np.isfinite(vm) & (cnt > 0)
    So = np.bincount(unit_idx[ok], vo[ok], nU); Sm = np.bincount(unit_idx[ok], vm[ok], nU)
    N = np.bincount(unit_idx[ok], cnt[ok], nU)
    if N.sum() == 0:
        return None
    po, pm = So.sum() / N.sum(), Sm.sum() / N.sum()
    bn = W @ N
    with np.errstate(invalid='ignore', divide='ignore'):
        d = (W @ Sm) / bn - (W @ So) / bn
    d = d[np.isfinite(d)]
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {'ours': round(float(po), 4), 'method': round(float(pm), 4), 'diff': round(float(pm - po), 4),
            'ci95': [round(float(lo), 4), round(float(hi), 4)], 'n': float(N.sum())}


def main():
    (OUT / 'results').mkdir(parents=True, exist_ok=True)
    rng_master = np.random.default_rng(SEED)
    for clip, cfg in CLIPS.items():
        base = ROOT / 'viz' / 'clips' / clip
        fr = [json.loads(l) for l in open(base / 'frames.jsonl')]
        fr = [f for f in fr if f['detected']]
        P = {m: json.load(open(base / 'preds_base' / f'{m}.json')) for m in METHODS}
        chunks = [fr[i:i + 20] for i in range(0, len(fr), 20)]
        with Pool(16) as pool:
            parts = pool.map(frame_job, [(clip, ch, {m: {f['uid']: P[m][f['uid']] for f in ch} for m in METHODS})
                                         for ch in chunks])
        fm = {m: sum((p[0][m] for p in parts), []) for m in METHODS}
        sa = {m: sum((p[1][m] for p in parts), []) for m in METHODS}
        F = len(fr)
        # consensus origin (median of the six learned methods' own base centroids), in source px
        O = np.stack([[fm[m][t]['origin_src'] for t in range(F)] for m in LEARNED])   # (6, F, 2)
        cons = np.nanmedian(O, 0)
        for m in METHODS:
            for t, f in enumerate(fr):
                arms = load_arms(P[m][f['uid']]); c = f['crop']; s = c['side'] / 512
                oc = (cons[t] - np.array([c['left'], c['top']])) / s
                fm[m][t]['fold_asym_cons'] = frame_measures(arms, origin=oc, scale=s)['fold_asym'] if arms else np.nan
        times = np.array([f['time_s'] for f in fr])
        trans = [t for t in range(F - 1) if abs(times[t + 1] - times[t] - cfg['dt']) < 1e-6]
        with Pool(16) as pool:
            acts = pool.starmap(activity, [(base, fr[t], fr[t + 1]) for t in trans])
            tr = pool.map(transition, [({m: sa[m][t] for m in METHODS}, {m: sa[m][t + 1] for m in METHODS},
                                        fr[t]['crop']['side']) for t in trans], chunksize=4)
        acts = np.array(acts)
        series = {f'{m}__{k}': np.array([fm[m][t][k] for t in range(F)], float) for m in METHODS for k in MEAS}
        series['time_s'] = times; series['side'] = np.array([f['crop']['side'] for f in fr], float)
        series['trans_t'] = np.array(trans); series['activity'] = acts
        for m in METHODS:
            series[f'{m}__rot_deg'] = np.array([r[m]['rot_deg'] for r in tr])
            series[f'{m}__trans'] = np.array([r[m]['trans'] for r in tr])
        np.savez(OUT / 'results' / f'series_{clip}.npz', **series)

        # blocks of consecutive transitions = bootstrap units
        T = len(trans)
        blk = np.array([trans[k] // cfg['block'] for k in range(T)])
        ub = np.unique(blk); bidx = np.searchsorted(ub, blk); nB = len(ub)
        bact = np.array([np.median(acts[bidx == b]) for b in range(nB)])
        rest_thr = float(np.median(bact))
        rest_blocks = set(np.flatnonzero(bact <= rest_thr))
        rest_T = np.array([b in rest_blocks for b in bidx])
        rng = np.random.default_rng(SEED)
        Wall = np.stack([np.bincount(rng.integers(0, nB, nB), minlength=nB) for _ in range(NBOOT)]).astype(float)
        rb = np.array(sorted(rest_blocks)); nR = len(rb)
        Wrest = np.zeros((NBOOT, nB))
        Wrest[:, rb] = np.stack([np.bincount(rng.integers(0, nR, nR), minlength=nR) for _ in range(NBOOT)])

        out = {'clip': clip, 'frames': F, 'transitions': T, 'blocks': nB, 'block_transitions': cfg['block'],
               'rest_blocks': sorted(int(b) for b in rest_blocks), 'activity_block_median': bact.round(3).tolist(),
               'rest_threshold': rest_thr, 'descriptive': {}, 'vs_ours': {}}
        one = np.ones(T)
        n_ser = {m: series[f'{m}__n'] for m in METHODS}
        for m in METHODS:
            d = {}
            n = n_ser[m]
            dn = np.array([abs(n[t + 1] - n[t]) for t in trans])
            d['count_mean'] = float(n.mean()); d['count_sd'] = float(n.std())
            vals, cnts = np.unique(n, return_counts=True); d['count_mode'] = int(vals[cnts.argmax()])
            d['frac_at_mode'] = float(cnts.max() / len(n))
            if clip == 'flip_i2':
                d['frac_eq7'] = float((n == 7).mean())
            d['count_absdiff_mean'] = float(dn.mean()); d['count_change_frac'] = float((dn > 0).mean())
            d['count_absdiff_per_arm'] = float(dn.mean() / n.mean())
            d['count_absdiff_mean_rest'] = float(dn[rest_T].mean())
            wv = [np.var(n[[t for k, t in enumerate(trans) if bidx[k] == b] + [trans[np.flatnonzero(bidx == b)[-1]] + 1]])
                  for b in range(nB)]
            d['count_window_var_rest'] = float(np.mean([wv[b] for b in rest_blocks]))
            d['count_window_var_all'] = float(np.mean(wv))
            for g in GATES:
                d[f'unlinked_frac_{g}'] = float(sum(r[m][f'unlinked_{g}'] for r in tr) / max(1, sum(r[m]['nA'] + r[m]['nB'] for r in tr)))
            d['unlinked_frac_rigid16'] = float(sum(r[m]['unlinked_res'] for r in tr) / max(1, sum(r[m]['nA'] + r[m]['nB'] for r in tr)))
            for key in ['raw_ch', 'raw_tip', 'res_ch', 'res_tip', 'res_base', 'res_dlen', 'res_dcurv']:
                for sub, mask in [('all', np.ones(T, bool)), ('rest', rest_T)]:
                    v = np.concatenate([r[m][key] for k, r in enumerate(tr) if mask[k]] or [[]])
                    d[f'{key}_{sub}'] = {'median': float(np.median(v)) if len(v) else None,
                                        'mean': float(v.mean()) if len(v) else None,
                                        'p90': float(np.percentile(v, 90)) if len(v) else None}
            for k in MEAS[1:]:
                x = series[f'{m}__{k}']
                dx = np.array([abs(x[t + 1] - x[t]) for t in trans])
                lvl = float(np.nanmedian(x))
                d[f'{k}_level'] = lvl
                d[f'{k}_absdiff_all'] = float(np.nanmean(dx))
                d[f'{k}_absdiff_rest'] = float(np.nanmean(dx[rest_T]))
                d[f'{k}_absdiff_rest_median'] = float(np.nanmedian(dx[rest_T]))
                d[f'{k}_defined_frac'] = float(np.isfinite(x).mean())
            out['descriptive'][m] = d
        for m in OTHERS:
            c = {}
            for sub, W in [('all', Wall), ('rest', Wrest)]:
                msk = np.ones(T, bool) if sub == 'all' else rest_T
                def pb(vo, vm, cnt):
                    vo = np.where(msk, vo, np.nan); vm = np.where(msk, vm, np.nan)
                    return boot_paired(bidx, nB, W, vo, vm, cnt)
                no, nm = n_ser['ours'], n_ser[m]
                c[f'count_absdiff_{sub}'] = pb(np.array([abs(no[t + 1] - no[t]) for t in trans], float),
                                               np.array([abs(nm[t + 1] - nm[t]) for t in trans], float), one)
                for g in GATES + ('rigid16',):
                    key = f'unlinked_{g}' if g != 'rigid16' else 'unlinked_res'
                    # fraction of arms with no link: per-transition sums / arm counts (ratio of pooled sums)
                    uo = np.array([r['ours'][key] for r in tr], float); um = np.array([r[m][key] for r in tr], float)
                    no_ = np.array([r['ours']['nA'] + r['ours']['nB'] for r in tr], float)
                    nm_ = np.array([r[m]['nA'] + r[m]['nB'] for r in tr], float)
                    ok = msk
                    So = np.bincount(bidx[ok], uo[ok], nB); Sm = np.bincount(bidx[ok], um[ok], nB)
                    No = np.bincount(bidx[ok], no_[ok], nB); Nm = np.bincount(bidx[ok], nm_[ok], nB)
                    dd = (W @ Sm) / (W @ Nm) - (W @ So) / (W @ No)
                    c[f'unlinked_frac_{g}_{sub}'] = {'ours': round(So.sum() / No.sum(), 4), 'method': round(Sm.sum() / Nm.sum(), 4),
                                                    'diff': round(Sm.sum() / Nm.sum() - So.sum() / No.sum(), 4),
                                                    'ci95': [round(float(x), 4) for x in np.nanpercentile(dd, [2.5, 97.5])]}
                for key in ['res_ch', 'res_tip', 'raw_ch', 'res_dlen', 'res_dcurv']:
                    so = np.array([sum(r['ours'][key]) for r in tr]); sm = np.array([sum(r[m][key]) for r in tr])
                    # per-method arm-weighted mean: use separate denominators -> do it as ratio of sums
                    co = np.array([len(r['ours'][key]) for r in tr], float); cm = np.array([len(r[m][key]) for r in tr], float)
                    ok = msk
                    So = np.bincount(bidx[ok], so[ok], nB); Sm = np.bincount(bidx[ok], sm[ok], nB)
                    No = np.bincount(bidx[ok], co[ok], nB); Nm = np.bincount(bidx[ok], cm[ok], nB)
                    dd = (W @ Sm) / (W @ Nm) - (W @ So) / (W @ No)
                    c[f'{key}_mean_{sub}'] = {'ours': round(So.sum() / No.sum(), 4), 'method': round(Sm.sum() / Nm.sum(), 4),
                                             'diff': round(Sm.sum() / Nm.sum() - So.sum() / No.sum(), 4),
                                             'ci95': [round(float(x), 4) for x in np.nanpercentile(dd, [2.5, 97.5])]}
                for key in ['ch', 'tip', 'dlen', 'dcurv']:
                    so = np.array([sum(r[m]['shared'][f'ours_{key}']) for r in tr])
                    sm = np.array([sum(r[m]['shared'][f'm_{key}']) for r in tr])
                    cnt = np.array([len(r[m]['shared'][f'ours_{key}']) for r in tr], float)
                    c[f'shared_res_{key}_{sub}'] = pb(so, sm, cnt)
                for k in MEAS[1:]:
                    xo, xm = series[f'ours__{k}'], series[f'{m}__{k}']
                    c[f'{k}_absdiff_{sub}'] = pb(np.array([abs(xo[t + 1] - xo[t]) for t in trans]),
                                                 np.array([abs(xm[t + 1] - xm[t]) for t in trans]), one)
            out['vs_ours'][m] = c
        # flip trajectories: agreement between methods
        if clip == 'flip_i2':
            agree = {}
            for k in ['fold_asym', 'fold_asym_cons', 'len_iqr', 'curv_med', 'curv_med_s8', 'len_med']:
                X = np.stack([series[f'{m}__{k}'] for m in LEARNED])
                a = {}
                for i, m in enumerate(LEARNED):
                    oth = np.nanmedian(np.delete(X, i, 0), 0)
                    ok = np.isfinite(X[i]) & np.isfinite(oth)
                    a[m] = {'r_vs_others_median': float(np.corrcoef(X[i][ok], oth[ok])[0, 1]),
                            'mad_vs_others_median': float(np.median(np.abs(X[i][ok] - oth[ok])))}
                    oko = np.isfinite(X[i]) & np.isfinite(X[0])
                    a[m]['r_vs_ours'] = float(np.corrcoef(X[i][oko], X[0][oko])[0, 1])
                agree[k] = a
            out['flip_agreement'] = agree
        json.dump(out, open(OUT / 'results' / f'clips_{clip}.json', 'w'), indent=1)
        print(clip, 'done', F, T, 'rest blocks', len(rest_blocks), '/', nB)


if __name__ == '__main__':
    main()
