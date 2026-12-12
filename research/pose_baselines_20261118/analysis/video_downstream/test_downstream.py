"""(4) Downstream behaviour measures on labelled crops: error of each method vs GT, paired group bootstrap vs ours.

python test_downstream.py            -> results/downstream_{test,val}.json
"""
import json, os
from collections import defaultdict
from multiprocessing import Pool
import numpy as np
from common import (ROOT, OUT, METHODS, OTHERS, SEED, NBOOT, pred_path, load_arms, frame_measures, arc_length,
                    curvature, curvature_smooth)
from deepstarnoodles.evaluate_decode import match_arms

FRAME_KEYS = ['fold_asym', 'len_iqr', 'curv_med', 'curv_med_native', 'curv_med_s4', 'curv_med_s8', 'len_med']
PREDS = {}


def straightness(a):
    L = arc_length(a)
    return float(np.linalg.norm(a[-1] - a[0]) / L) if L > 1e-6 else np.nan


def arm_feats(a):
    return dict(L=arc_length(a), k=curvature(a, 4.0), kn=curvature(a, None), k4=curvature_smooth(a, 4), k8=curvature_smooth(a, 8),
                s=straightness(a), base=a[0], tip=a[-1])


def do_crop(r):
    uid = r['uid']
    gt = load_arms(r['arms_gt'])
    go = np.array([g[0] for g in gt]).mean(0)
    G = frame_measures(gt)
    res = {'uid': uid, 'group': r['split_group_id'], 'n_gt': len(gt), 'gt': {k: G[k] for k in FRAME_KEYS}}
    gtf = [arm_feats(g) for g in gt]
    match = {}
    for m in METHODS:
        P = load_arms(PREDS[m][uid])
        A = frame_measures(P)
        B = frame_measures(P, origin=go)
        mm = match_arms([p.astype(np.float32) for p in P], [g.astype(np.float32) for g in gt], 8.0)
        g2p = {j: i for i, j, _ in mm['matches']}
        match[m] = (P, g2p)
        gi = sorted(g2p)
        Cg = frame_measures([gt[j] for j in gi], origin=go)
        Cm = frame_measures([P[g2p[j]] for j in gi], origin=go)
        res[m] = {'n': len(P), 'tp': len(gi),
                  'A': {k: A[k] for k in FRAME_KEYS}, 'B_fold': B['fold_asym'],
                  'C_gt': {k: Cg[k] for k in FRAME_KEYS}, 'C_m': {k: Cm[k] for k in FRAME_KEYS}}
    Po, g2o = match['ours']
    for m in OTHERS:
        P, g2p = match[m]
        both = sorted(set(g2o) & set(g2p))
        Dg = frame_measures([gt[j] for j in both], origin=go)
        Do = frame_measures([Po[g2o[j]] for j in both], origin=go)
        Dm = frame_measures([P[g2p[j]] for j in both], origin=go)
        arm = defaultdict(lambda: [0.0, 0.0, 0])   # key -> [sum ours, sum m, count]
        for j in both:
            fg, fo, fm = gtf[j], arm_feats(Po[g2o[j]]), arm_feats(P[g2p[j]])
            for key, fn in [('len_abs', lambda f: abs(f['L'] - fg['L'])), ('len_signed', lambda f: f['L'] - fg['L']),
                            ('tip_err', lambda f: float(np.linalg.norm(f['tip'] - fg['tip']))),
                            ('base_err', lambda f: float(np.linalg.norm(f['base'] - fg['base']))),
                            ('curv_abs', lambda f: abs(f['k'] - fg['k'])),
                            ('curv_signed', lambda f: f['k'] - fg['k']),
                            ('curv_native_abs', lambda f: abs(f['kn'] - fg['kn'])),
                            ('curv_s4_abs', lambda f: abs(f['k4'] - fg['k4'])), ('curv_s4_signed', lambda f: f['k4'] - fg['k4']),
                            ('curv_s8_abs', lambda f: abs(f['k8'] - fg['k8'])), ('curv_s8_signed', lambda f: f['k8'] - fg['k8']),
                            ('straight_abs', lambda f: abs(f['s'] - fg['s']))]:
                vo, vm = fn(fo), fn(fm)
                if np.isfinite(vo) and np.isfinite(vm):
                    arm[key][0] += vo; arm[key][1] += vm; arm[key][2] += 1
        res[m]['D'] = {'n_both': len(both), 'gt': {k: Dg[k] for k in FRAME_KEYS},
                       'ours': {k: Do[k] for k in FRAME_KEYS}, 'm': {k: Dm[k] for k in FRAME_KEYS},
                       'arm': {k: v for k, v in arm.items()}}
    return res


def init(split):
    global PREDS
    PREDS = {m: json.load(open(pred_path(m, split))) for m in METHODS}


def boot_counts(groups, rng):
    ug = sorted(set(groups)); gi = {g: i for i, g in enumerate(ug)}
    idx = np.array([gi[g] for g in groups])
    W = np.stack([np.bincount(rng.integers(0, len(ug), len(ug)), minlength=len(ug)) for _ in range(NBOOT)])
    return idx, len(ug), W.astype(float)


def paired(vo, vm, cnt, idx, nG, W):
    """vo, vm: per-crop sums (or values), cnt: per-crop weights; mean = sum/cnt over pooled crops."""
    ok = np.isfinite(vo) & np.isfinite(vm) & (cnt > 0)
    So = np.bincount(idx[ok], vo[ok], nG); Sm = np.bincount(idx[ok], vm[ok], nG); N = np.bincount(idx[ok], cnt[ok], nG)
    po, pm = So.sum() / N.sum(), Sm.sum() / N.sum()
    bn = W @ N
    d = (W @ Sm) / bn - (W @ So) / bn
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {'ours': round(float(po), 5), 'method': round(float(pm), 5), 'diff': round(float(pm - po), 5),
            'ci95': [round(float(lo), 5), round(float(hi), 5)], 'n_crops': int(ok.sum()),
            'n_units': float(N.sum()), 'p_le0': round(float((d <= 0).mean()), 4)}


def analyse(rows):
    rng = np.random.default_rng(SEED)
    idx, nG, W = boot_counts([r['group'] for r in rows], rng)
    one = np.ones(len(rows))
    out = {'n_crops': len(rows), 'n_groups': nG, 'absolute': {}, 'vs_ours': {}}
    # absolute summaries (each method on its own defined crops) + coverage
    for m in METHODS:
        s = {}
        for k in FRAME_KEYS:
            e = np.array([abs(r[m]['A'][k] - r['gt'][k]) for r in rows])
            sg = np.array([r[m]['A'][k] - r['gt'][k] for r in rows])
            gdef = np.isfinite([r['gt'][k] for r in rows])
            s[k] = {'mae': float(np.nanmean(e)), 'median_ae': float(np.nanmedian(e)), 'bias': float(np.nanmean(sg)),
                    'coverage': float(np.isfinite(e).sum() / gdef.sum())}
        e = np.array([abs(r[m]['B_fold'] - r['gt']['fold_asym']) for r in rows])
        s['fold_asym_gt_origin'] = {'mae': float(np.nanmean(e))}
        s['count_mae'] = float(np.mean([abs(r[m]['n'] - r['n_gt']) for r in rows]))
        s['count_bias'] = float(np.mean([r[m]['n'] - r['n_gt'] for r in rows]))
        out['absolute'][m] = s
    for m in OTHERS:
        c = {}
        for k in FRAME_KEYS:
            g = np.array([r['gt'][k] for r in rows])
            eo = np.abs(np.array([r['ours']['A'][k] for r in rows]) - g)
            em = np.abs(np.array([r[m]['A'][k] for r in rows]) - g)
            c[f'A_{k}'] = paired(eo, em, one, idx, nG, W)
            # C: matched arms only, per method
            eo = np.abs(np.array([r['ours']['C_m'][k] - r['ours']['C_gt'][k] for r in rows]))
            em = np.abs(np.array([r[m]['C_m'][k] - r[m]['C_gt'][k] for r in rows]))
            c[f'C_{k}'] = paired(eo, em, one, idx, nG, W)
            # D: GT arms matched by both
            g = np.array([r[m]['D']['gt'][k] for r in rows])
            eo = np.abs(np.array([r[m]['D']['ours'][k] for r in rows]) - g)
            em = np.abs(np.array([r[m]['D']['m'][k] for r in rows]) - g)
            c[f'D_{k}'] = paired(eo, em, one, idx, nG, W)
        g = np.array([r['gt']['fold_asym'] for r in rows])
        c['B_fold_asym'] = paired(np.abs(np.array([r['ours']['B_fold'] for r in rows]) - g),
                                  np.abs(np.array([r[m]['B_fold'] for r in rows]) - g), one, idx, nG, W)
        ng = np.array([r['n_gt'] for r in rows], float)
        c['count_abs'] = paired(np.abs(np.array([r['ours']['n'] for r in rows]) - ng),
                                np.abs(np.array([r[m]['n'] for r in rows]) - ng), one, idx, nG, W)
        for key in ['len_abs', 'len_signed', 'tip_err', 'base_err', 'curv_abs', 'curv_signed', 'curv_native_abs',
                    'curv_s4_abs', 'curv_s4_signed', 'curv_s8_abs', 'curv_s8_signed', 'straight_abs']:
            so = np.array([r[m]['D']['arm'].get(key, [0, 0, 0])[0] for r in rows])
            sm = np.array([r[m]['D']['arm'].get(key, [0, 0, 0])[1] for r in rows])
            n = np.array([r[m]['D']['arm'].get(key, [0, 0, 0])[2] for r in rows], float)
            c[f'arm_{key}'] = paired(so, sm, n, idx, nG, W)
        for k in FRAME_KEYS:
            g = np.array([r['gt'][k] for r in rows]); xo = np.array([r['ours']['A'][k] for r in rows])
            xm = np.array([r[m]['A'][k] for r in rows])
            c[f'corr_{k}'] = paired_corr(g, xo, xm, idx, W)
        out['vs_ours'][m] = c
    return out


def wcorr(x, y, w):
    w = w / w.sum(); mx, my = (w * x).sum(), (w * y).sum()
    return (w * (x - mx) * (y - my)).sum() / np.sqrt((w * (x - mx) ** 2).sum() * (w * (y - my) ** 2).sum())


def paired_corr(g, xo, xm, idx, W):
    ok = np.isfinite(g) & np.isfinite(xo) & np.isfinite(xm)
    g, xo, xm, ix = g[ok], xo[ok], xm[ok], idx[ok]
    one = np.ones(len(g))
    ro, rm = wcorr(g, xo, one), wcorr(g, xm, one)
    d = np.array([wcorr(g, xm, W[b, ix]) - wcorr(g, xo, W[b, ix]) for b in range(len(W))])
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {'ours': round(float(ro), 4), 'method': round(float(rm), 4), 'diff': round(float(rm - ro), 4),
            'ci95': [round(float(lo), 4), round(float(hi), 4)], 'n_crops': int(ok.sum())}


def main():
    (OUT / 'results').mkdir(parents=True, exist_ok=True)
    for split, lab in [('test', ROOT / 'test_locked' / 'test.jsonl'), ('val', ROOT / 'data' / 'val.jsonl')]:
        rows = [json.loads(l) for l in open(lab)]
        with Pool(16, initializer=init, initargs=(split,)) as pool:
            per = pool.map(do_crop, rows, chunksize=4)
        json.dump(per, open(OUT / 'results' / f'percrop_{split}.json', 'w'), default=lambda x: x.tolist() if hasattr(x, 'tolist') else float(x))
        res = analyse(per)
        res['split'] = split
        json.dump(res, open(OUT / 'results' / f'downstream_{split}.json', 'w'), indent=1)
        print(split, 'done', len(per))


if __name__ == '__main__':
    main()
