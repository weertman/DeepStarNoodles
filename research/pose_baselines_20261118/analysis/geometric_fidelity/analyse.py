#!/usr/bin/env python3
"""Paired group bootstrap of geometric-fidelity metrics (method - ours), test with a val direction check.

Bootstrap: 2,000 draws, seed 20261119, resample split_group_id with replacement; every metric and every method
is recomputed on the same draws (ratio of sums over the drawn groups, i.e. pooled mean over arms).
Subsets of GT arms: own = arms the method matches (8 px); both = arms matched by the method AND ours;
common = arms matched by all six GPU methods.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path('$CAMPAIGN/analysis/geometric_fidelity')
METHODS = ['ours', 'keypoint_rcnn', 'yolo_pose', 'sleap', 'dlc', 'armseg', 'classical']
GPU = METHODS[:6]
OTHERS = METHODS[1:]
B, SEED = 2000, 20261119
TOLS = [1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0]

# metric -> (better, description)
METRICS = {
    'chamfer': ('lower', 'symmetric mean NN Chamfer, px (scorer value)'),
    'len_ratio': ('closer_to_1', 'arc length pred / GT'),
    'len_abs_err': ('lower', '|L_pred - L_gt|, px'),
    'len_signed_err': ('closer_to_0', 'L_pred - L_gt, px'),
    'hausdorff': ('lower', 'symmetric Hausdorff (max deviation), px'),
    'hd_gt2pred': ('lower', 'max distance GT -> pred (missed part), px'),
    'hd_pred2gt': ('lower', 'max distance pred -> GT (stray part), px'),
    'coverage3': ('higher', 'fraction of GT arm length within 3 px of trace'),
    'coverage2': ('higher', 'fraction of GT arm length within 2 px of trace'),
    'coverage1': ('higher', 'fraction of GT arm length within 1 px of trace'),
    'pred_on_gt3': ('higher', 'fraction of trace length within 3 px of GT'),
    'base_err_ag': ('lower', 'base endpoint error, orientation-agnostic, px'),
    'tip_err_ag': ('lower', 'tip endpoint error, orientation-agnostic, px'),
    'base_err_aw': ('lower', 'base endpoint error, orientation-aware (pred[0] vs GT base), px'),
    'tip_err_aw': ('lower', 'tip endpoint error, orientation-aware (pred[-1] vs GT tip), px'),
    'orient_ok': ('higher', 'fraction with base->tip direction correct'),
    'tip_reach5': ('higher', 'fraction whose trace passes within 5 px of the GT tip'),
    'base_reach5': ('higher', 'fraction whose trace passes within 5 px of the GT base'),
    'tip_end5_aw': ('higher', 'fraction with pred[-1] within 5 px of GT tip'),
    'base_end5_aw': ('higher', 'fraction with pred[0] within 5 px of GT base'),
    'both_ends5_aw': ('higher', 'fraction with both ends within 5 px, direction correct'),
    'tip_signed_ext': ('closer_to_0', 'tip position along GT tip tangent (+ overshoot, - short), px'),
    'tip_short5': ('lower', 'fraction stopping >5 px short of the tip (along tangent)'),
    'tip_over5': ('lower', 'fraction overshooting the tip by >5 px (along tangent)'),
    'curv_mae': ('lower', 'mean |curvature error| at covered GT samples, deg per 10 px'),
    'curv_rmse': ('lower', 'RMS curvature error at covered GT samples, deg per 10 px'),
    'curv_corr': ('higher', 'Pearson r of curvature profiles at covered GT samples'),
    'tt_signed_err': ('lower', '|net turning pred - net turning GT|, deg'),
    'tt_abs_err': ('lower', '|total absolute turning pred - GT|, deg'),
    'tt_abs_ratio': ('closer_to_1', 'total absolute turning pred / GT'),
    'wiggle_ratio': ('closer_to_1', 'RMS curvature change per sample, pred / GT'),
    'base_signed_ext': ('closer_to_0', 'trace start along GT base tangent (+ starts distal, - inside disc), px'),
    'base_short5': ('lower', 'fraction starting >5 px distal to the GT base (along tangent)'),
    'mid_lateral': ('lower', 'mean GT->trace distance over 20-80% of GT arc length, px'),
    'mid_lateral_med': ('lower', 'median GT->trace distance over 20-80% of GT arc, px'),
    'mid_coverage2': ('higher', 'fraction of 20-80% GT arc within 2 px of trace'),
    'mid_hd': ('lower', 'max GT->trace distance over 20-80% of GT arc, px'),
    'prox_lateral': ('lower', 'mean GT->trace distance over 0-20% of GT arc (base), px'),
    'distal_lateral': ('lower', 'mean GT->trace distance over 80-100% of GT arc (tip), px'),
    'curv16_mae': ('lower', 'mean |curvature error| with 16-px chords at covered GT samples, deg per 10 px'),
    'chamfer_le1': ('higher', 'fraction of matched pairs with Chamfer <= 1 px'),
    'chamfer_le2': ('higher', 'fraction of matched pairs with Chamfer <= 2 px'),
    'chamfer_le3': ('higher', 'fraction of matched pairs with Chamfer <= 3 px'),
    'hausdorff_le5': ('higher', 'fraction of matched pairs with Hausdorff <= 5 px'),
}
PROFILE = {f'prof_{k}{b}': ('lower' if k == 'd' else 'higher', f"{'mean GT->trace distance' if k == 'd' else 'coverage3'} in GT arc bin {b}/10")
           for k in 'dc' for b in range(10)}
CURV_SCALE = 180 / np.pi * 10  # rad/px -> deg per 10 px


def load(split):
    a = pd.read_parquet(OUT / f'arms_{split}.parquet'); c = pd.read_parquet(OUT / f'crops_{split}.parquet')
    for m in METHODS:
        a[f'{m}__matched'] = a[f'{m}__chamfer'].notna()
        for k in ('curv_mae', 'curv_rmse', 'curv16_mae'):
            a[f'{m}__{k}'] = a[f'{m}__{k}'] * CURV_SCALE
        for k in ('tt_signed_err', 'tt_abs_err'):
            a[f'{m}__{k}'] = np.degrees(a[f'{m}__{k}'])
        ch = a[f'{m}__chamfer']; hd = a[f'{m}__hausdorff']; ext = a[f'{m}__tip_signed_ext']
        for t in (1, 2, 3):
            a[f'{m}__chamfer_le{t}'] = np.where(ch.notna(), (ch <= t).astype(float), np.nan)
        a[f'{m}__hausdorff_le5'] = np.where(hd.notna(), (hd <= 5).astype(float), np.nan)
        a[f'{m}__tip_short5'] = np.where(ext.notna(), (ext < -5).astype(float), np.nan)
        a[f'{m}__tip_over5'] = np.where(ext.notna(), (ext > 5).astype(float), np.nan)
        be = a[f'{m}__base_signed_ext']
        a[f'{m}__base_short5'] = np.where(be.notna(), (be > 5).astype(float), np.nan)
    a = a.copy()
    a['all_gpu'] = np.logical_and.reduce([a[f'{m}__matched'] for m in GPU])
    a['len_bin'] = pd.cut(a['gt_len'], [0, 60, 100, 140, 1e9], right=False, labels=['<60', '60-100', '100-140', '>=140'])
    a['touching'] = a['touch_dist'] < 3.0
    return a, c


def weights(groups, seed=SEED):
    ug = np.array(sorted(set(groups)))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ug), size=(B, len(ug)))
    W = np.zeros((B, len(ug)))
    for b in range(B):
        W[b] = np.bincount(idx[b], minlength=len(ug))
    return ug, W


def gsum(df, col, mask, ug):
    v = df[col].to_numpy(float); ok = mask & np.isfinite(v)
    g = pd.Series(np.where(ok, v, 0.0)).groupby(df['group'].to_numpy()).sum().reindex(ug, fill_value=0).to_numpy()
    n = pd.Series(ok.astype(float)).groupby(df['group'].to_numpy()).sum().reindex(ug, fill_value=0).to_numpy()
    return g, n


def boot_mean(df, col, mask, ug, W):
    s, n = gsum(df, col, mask, ug)
    point = s.sum() / n.sum() if n.sum() else np.nan
    with np.errstate(invalid='ignore', divide='ignore'):
        bs = (W @ s) / (W @ n)
    return point, bs, int(n.sum())


def summarise(diff_pt, diff_bs, better):
    lo, hi = np.nanpercentile(diff_bs, [2.5, 97.5])
    return dict(diff=float(diff_pt), lo=float(lo), hi=float(hi), sig=bool(lo > 0 or hi < 0))


def compare_metric(a, ug, W, metric, subset, method):
    """returns dict with ours/method values, diff (method - ours) and CI. For closer_to_x metrics the
    diff reported is |method - x| - |ours - x| on the pooled means (lower = method closer)."""
    better = {**METRICS, **PROFILE}[metric][0]
    if not isinstance(subset, str):
        mo = mm = subset
    elif subset == 'own':
        mo = a['ours__matched'].to_numpy(); mm = a[f'{method}__matched'].to_numpy()
    elif subset == 'both':
        mo = mm = (a['ours__matched'] & a[f'{method}__matched']).to_numpy()
    elif subset == 'common':
        mo = mm = a['all_gpu'].to_numpy()
    po, bo, no = boot_mean(a, f'ours__{metric}', mo, ug, W)
    pm, bm, nm = boot_mean(a, f'{method}__{metric}', mm, ug, W)
    if better.startswith('closer_to'):
        x = float(better.split('_')[-1])
        d_pt = abs(pm - x) - abs(po - x); d_bs = np.abs(bm - x) - np.abs(bo - x)
    else:
        d_pt = pm - po; d_bs = bm - bo
    r = summarise(d_pt, d_bs, better)
    r.update(ours=float(po), method=float(pm), n_ours=no, n_method=nm)
    if better == 'higher':
        r['ours_better'] = r['diff'] < 0
    else:
        r['ours_better'] = r['diff'] > 0
    return r


def f1_from(tp, fp, fn):
    p = tp / np.maximum(tp + fp, 1e-12); r = tp / np.maximum(tp + fn, 1e-12)
    return 2 * p * r / np.maximum(p + r, 1e-12)


def tolerance_curve(c, ug, W):
    out = {}
    for t in TOLS:
        res = {}
        bs_all = {}
        for m in METHODS:
            sums = []
            for k in ('tp', 'fp', 'fn'):
                sums.append(c[f'{m}__{k}{t:g}'].groupby(c['group']).sum().reindex(ug, fill_value=0).to_numpy(float))
            pt = f1_from(*(s.sum() for s in sums)); bs = f1_from(*(W @ s for s in sums))
            res[m] = float(pt); bs_all[m] = bs
        cmp = {m: summarise(res[m] - res['ours'], bs_all[m] - bs_all['ours'], 'higher') for m in OTHERS}
        out[f'{t:g}'] = dict(f1=res, vs_ours=cmp)
    return out


def recall_strata(a, ug, W, col, levels, hit='hit8'):
    out = {}
    for lv in levels:
        mask = (a[col] == lv).to_numpy()
        res = {}
        for m in METHODS:
            res[m] = boot_mean(a, f'{m}__{hit}', mask, ug, W)
        out[str(lv)] = dict(n=int(mask.sum()), recall={m: float(res[m][0]) for m in METHODS},
                            vs_ours={m: summarise(res[m][0] - res['ours'][0], res[m][1] - res['ours'][1], 'higher')
                                     for m in OTHERS})
    return out


def run(split):
    a, c = load(split)
    ug, W = weights(a['group'].tolist())
    R = dict(split=split, n_arms=len(a), n_groups=len(ug), n_common=int(a['all_gpu'].sum()),
             n_touching=int(a['touching'].sum()), n_crossing=int(a['crosses'].sum()))
    R['metrics'] = {}
    for metric in METRICS:
        R['metrics'][metric] = {sub: {m: compare_metric(a, ug, W, metric, sub, m) for m in OTHERS}
                                for sub in ('own', 'both', 'common')}
    # medians (point estimates only)
    R['medians'] = {sub: {m: {k: float(np.nanmedian(a.loc[(a[f'{m}__matched'] if sub == 'own' else a['all_gpu']), f'{m}__{k}']))
                              for k in METRICS} for m in (METHODS if sub == 'own' else GPU)} for sub in ('own', 'common')}
    R['tolerance_f1'] = tolerance_curve(c, ug, W)
    R['profile_common'] = {}
    cm = a['all_gpu'].to_numpy()
    for kind in ('d', 'c'):
        for b in range(10):
            col = f'prof_{kind}{b}'
            R['profile_common'][col] = {m: compare_metric(a, ug, W, col, cm, m) for m in GPU[1:]}
    # recall at tolerance per GT arm, by strata
    R['recall_by_len'] = {h: recall_strata(a, ug, W, 'len_bin', ['<60', '60-100', '100-140', '>=140'], h) for h in ('hit8', 'hit3', 'hit2')}
    R['recall_by_touch'] = {h: recall_strata(a, ug, W, 'touching', [True, False], h) for h in ('hit8', 'hit3', 'hit2')}
    R['recall_by_cross'] = {h: recall_strata(a, ug, W, 'crosses', [True, False], h) for h in ('hit8', 'hit3')}
    # geometry by strata on common subset
    strata_metrics = ['chamfer', 'hausdorff', 'coverage3', 'tip_reach5', 'tip_end5_aw', 'len_ratio', 'len_abs_err',
                      'tip_err_aw', 'base_err_aw', 'curv_mae', 'tt_signed_err', 'orient_ok', 'chamfer_le2']
    R['geom_by_len'] = {}
    for lv in ['<60', '60-100', '100-140', '>=140']:
        mask = (a['all_gpu'] & (a['len_bin'] == lv)).to_numpy()
        R['geom_by_len'][lv] = dict(n=int(mask.sum()), m={k: {m: compare_metric(a, ug, W, k, mask, m) for m in GPU[1:]} for k in strata_metrics})
    R['geom_by_touch'] = {}
    for lv in [True, False]:
        mask = (a['all_gpu'] & (a['touching'] == lv)).to_numpy()
        R['geom_by_touch'][str(lv)] = dict(n=int(mask.sum()), m={k: {m: compare_metric(a, ug, W, k, mask, m) for m in GPU[1:]} for k in strata_metrics})
    # error vs length: Spearman of each per-arm error with GT length on common subset
    from scipy.stats import spearmanr
    R['len_scaling'] = {}
    cm = a['all_gpu']
    for k in ['chamfer', 'hausdorff', 'len_abs_err', 'tip_err_aw', 'base_err_aw', 'coverage3', 'curv_mae']:
        R['len_scaling'][k] = {m: float(spearmanr(a.loc[cm, 'gt_len'], a.loc[cm, f'{m}__{k}'], nan_policy='omit')[0]) for m in GPU}
    return R


def main():
    res = {s: run(s) for s in ('test', 'val')}
    # val direction check
    for metric in METRICS:
        for sub in ('own', 'both', 'common'):
            for m in OTHERS:
                t = res['test']['metrics'][metric][sub][m]; v = res['val']['metrics'][metric][sub][m]
                t['val_diff'] = v['diff']; t['val_lo'] = v['lo']; t['val_hi'] = v['hi']
                t['val_same_dir'] = bool(np.sign(t['diff']) == np.sign(v['diff']))
    for t in TOLS:
        for m in OTHERS:
            x = res['test']['tolerance_f1'][f'{t:g}']['vs_ours'][m]; v = res['val']['tolerance_f1'][f'{t:g}']['vs_ours'][m]
            x['val_diff'] = v['diff']; x['val_same_dir'] = bool(np.sign(x['diff']) == np.sign(v['diff']))
    (OUT / 'results.json').write_text(json.dumps(res, indent=1, default=float))
    # flat table
    rows = []
    for metric, (better, desc) in METRICS.items():
        for sub in ('own', 'both', 'common'):
            for m in OTHERS:
                t = res['test']['metrics'][metric][sub][m]
                rows.append(dict(metric=metric, better=better, subset=sub, method=m, ours=t['ours'], method_val=t['method'],
                                 diff=t['diff'], lo=t['lo'], hi=t['hi'], sig=t['sig'], ours_better=t['ours_better'],
                                 val_diff=t['val_diff'], val_lo=t['val_lo'], val_hi=t['val_hi'], val_same_dir=t['val_same_dir'],
                                 n_ours=t['n_ours'], n_method=t['n_method']))
    pd.DataFrame(rows).to_csv(OUT / 'comparisons_test_with_val.csv', index=False)
    print('done')


if __name__ == '__main__':
    main()
