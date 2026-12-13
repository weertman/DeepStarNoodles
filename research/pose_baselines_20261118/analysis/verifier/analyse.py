"""Paired group bootstrap (2,000 draws, seed 20261119) of (method - ours), Holm across all test comparisons,
val direction check. Reads features_<split>.pkl from compute.py."""
import json, pickle
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import norm

OUT = Path(__file__).resolve().parent
BASE = ['keypoint_rcnn', 'yolo_pose', 'sleap', 'dlc', 'armseg', 'classical']
GPU = ['ours', 'keypoint_rcnn', 'yolo_pose', 'sleap', 'dlc', 'armseg']
NDRAW, SEED = 2000, 20261119

# (name, key, better, kind) ; kind: 'pair' = per matched pair metric, transform applied
PAIR = [
    ('chamfer_px', 'chamfer', 'lower', None),
    ('mid_arm_lateral_px', 'lat_mid', 'lower', None),
    ('length_ratio', 'len_ratio', 'two', None),
    ('base_offset_px (+ = starts out along arm)', 'base_off', 'two', None),
    ('base_starts_>5px_out', 'base_off', 'lower', lambda v: float(v > 5)),
    ('base_reach_5px', 'base_reach5', 'higher', None),
    ('tip_offset_px (- short, + overshoot)', 'tip_off', 'two', None),
    ('tip_short_>5px', 'tip_off', 'lower', lambda v: float(v < -5)),
    ('tip_overshoot_>5px', 'tip_off', 'lower', lambda v: float(v > 5)),
    ('tip_abs_offset_px', 'tip_off', 'lower', abs),
    ('tip_reach_5px (GT tip within 5px of trace)', 'tip_reach5', 'higher', None),
    ('tip_endpoint_within_5px', 'tip_err', 'higher', lambda v: float(v <= 5)),
    ('direction_err_deg_8px_chord', 'dir_err_raw_h4', 'lower', None),
    ('direction_err_deg_16px_chord', 'dir_err_raw_h8', 'lower', None),
    ('direction_err_deg_16px_chord_both_smoothed_s4', 'dir_err_s4_h8', 'lower', None),
    ('curvature_err_deg_per_10px_8px_chord', 'curv_err_raw_h4', 'lower', None),
    ('curvature_err_deg_per_10px_16px_chord', 'curv_err_raw_h8', 'lower', None),
    ('curvature_err_8px_chord_both_smoothed_s4', 'curv_err_s4_h4', 'lower', None),
    ('curvature_err_16px_chord_both_smoothed_s4', 'curv_err_s4_h8', 'lower', None),
    ('curvature_bias_16px_chord_s4 (|k|pred-|k|gt, deg/10px)', 'curv_bias_s4_h8', 'two', None),
    ('net_turning_err_deg_10to90pct', 'net_turn_err_raw', 'lower', None),
    ('bend_err_rotation_removed_deg_8px_chord', 'dir_err_rot_raw_h4', 'lower', None),
    ('bend_err_rotation_removed_deg_16px_chord_s4', 'dir_err_rot_s4_h8', 'lower', None),
]


def load(split):
    return pickle.load(open(OUT / f'features_{split}.pkl', 'rb'))


def weights(groups, rng):
    G = len(groups)
    idx = rng.integers(0, G, (NDRAW, G))
    W = np.zeros((NDRAW, G))
    for d in range(NDRAW):
        W[d] = np.bincount(idx[d], minlength=G)
    return W


def summarise(point, boot_diff):
    lo, hi = np.percentile(boot_diff, [2.5, 97.5])
    sd = boot_diff.std(ddof=1)
    z = point / sd if sd > 0 else np.inf
    return dict(diff=float(point), lo=float(lo), hi=float(hi), p=float(2 * norm.sf(abs(z))))


def analyse(split):
    crops = load(split)
    groups = sorted({c['group'] for c in crops}); gi = {g: k for k, g in enumerate(groups)}
    G = len(groups)
    W = np.vstack([np.ones(G), weights(groups, np.random.default_rng(SEED))])  # row 0 = point estimate
    res = {}

    def ratio(num, den):
        return (W @ num) / np.maximum(W @ den, 1e-12)

    # ---- detection level
    det = defaultdict(lambda: defaultdict(lambda: np.zeros(G)))
    for c in crops:
        g = gi[c['group']]
        long_j = [j for j, a in enumerate(c['gt']) if a['L'] >= 140]
        touch_j = [j for j, a in enumerate(c['gt']) if a['touch']]
        for m, e in c['m'].items():
            d = det[m]
            for t, mt in e['tol'].items():
                tp = len(mt); d[f'tp{t}'][g] += tp; d[f'fp{t}'][g] += e['n_pred'] - tp; d[f'fn{t}'][g] += c['n_gt'] - tp
            mj = {j for _, j in e['tol'][8.0]}
            d['ngt'][g] += c['n_gt']; d['npred'][g] += e['n_pred']; d['ncrop'][g] += 1
            d['abs_cnt'][g] += abs(e['n_pred'] - c['n_gt']); d['cnt_bias'][g] += e['n_pred'] - c['n_gt']
            d['long_hit'][g] += sum(j in mj for j in long_j); d['long_n'][g] += len(long_j)
            d['touch_hit'][g] += sum(j in mj for j in touch_j); d['touch_n'][g] += len(touch_j)
            d['dup'][g] += e['dup_pairs']
            d['tpd'][g] += e['tp_dedup']; d['fpd'][g] += e['n_dedup'] - e['tp_dedup']; d['fnd'][g] += c['n_gt'] - e['tp_dedup']
            d['fp_dup'][g] += e['fp_dup']
            d['abs_cnt_d'][g] += abs(e['n_dedup'] - c['n_gt']); d['cnt_bias_d'][g] += e['n_dedup'] - c['n_gt']
    stats = {}
    for m, d in det.items():
        s = {}
        for t in (2.0, 3.0, 5.0, 8.0):
            s[f'F1@{t:g}px'] = ratio(2 * d[f'tp{t}'], 2 * d[f'tp{t}'] + d[f'fp{t}'] + d[f'fn{t}'])
        s['precision@8px'] = ratio(d['tp8.0'], d['tp8.0'] + d['fp8.0'])
        s['recall@8px'] = ratio(d['tp8.0'], d['ngt'])
        s['count_MAE'] = ratio(d['abs_cnt'], d['ncrop'])
        s['count_bias'] = ratio(d['cnt_bias'], d['ncrop'])
        s['recall_long_arms_>=140px'] = ratio(d['long_hit'], d['long_n'])
        s['recall_touching_arms'] = ratio(d['touch_hit'], d['touch_n'])
        s['dup_pairs_per_100_preds'] = 100 * ratio(d['dup'], d['npred'])
        s['F1@8px_after_GTfree_dedup'] = ratio(2 * d['tpd'], 2 * d['tpd'] + d['fpd'] + d['fnd'])
        s['FP_that_duplicate_a_TP_per_100_preds'] = 100 * ratio(d['fp_dup'], d['npred'])
        s['count_MAE_after_dedup'] = ratio(d['abs_cnt_d'], d['ncrop'])
        s['count_bias_after_dedup'] = ratio(d['cnt_bias_d'], d['ncrop'])
        stats[m] = s
    better = {'count_MAE': 'lower', 'count_bias': 'two', 'count_MAE_after_dedup': 'lower', 'count_bias_after_dedup': 'two', 'dup_pairs_per_100_preds': 'lower',
              'FP_that_duplicate_a_TP_per_100_preds': 'lower'}
    for name in stats['ours']:
        res[('det', name)] = dict(better=better.get(name, 'higher'), values={m: float(stats[m][name][0]) for m in stats},
                                  vs={m: summarise(stats[m][name][0] - stats['ours'][name][0], stats[m][name][1:] - stats['ours'][name][1:]) for m in BASE})

    # ---- pair level: both-matched (ours & method) and common (all six GPU methods)
    for name, key, bet, f in PAIR:
        f = f or (lambda v: v)
        both = {m: [np.zeros(G), np.zeros(G), np.zeros(G)] for m in BASE}  # sum_m, sum_ours, n
        common = {m: [np.zeros(G), np.zeros(G)] for m in GPU}
        own = {m: [np.zeros(G), np.zeros(G)] for m in ['ours'] + BASE}
        for c in crops:
            g = gi[c['group']]
            po = c['m']['ours']['pairs']
            for m in ['ours'] + BASE:
                for j, pm in c['m'][m]['pairs'].items():
                    v = f(pm[key])
                    if np.isfinite(v):
                        own[m][0][g] += v; own[m][1][g] += 1
            for m in BASE:
                pmm = c['m'][m]['pairs']
                for j in set(po) & set(pmm):
                    a, b = f(pmm[j][key]), f(po[j][key])
                    if np.isfinite(a) and np.isfinite(b):
                        both[m][0][g] += a; both[m][1][g] += b; both[m][2][g] += 1
            cj = set.intersection(*[set(c['m'][m]['pairs']) for m in GPU])
            for j in cj:
                vals = [f(c['m'][m]['pairs'][j][key]) for m in GPU]
                if all(np.isfinite(vals)):
                    for m, v in zip(GPU, vals):
                        common[m][0][g] += v; common[m][1][g] += 1
        r = dict(better=bet, own={m: float(own[m][0].sum() / own[m][1].sum()) for m in own}, both={}, common={})
        for m in BASE:
            sm, so, n = both[m]
            bm, bo = ratio(sm, n), ratio(so, n)
            r['both'][m] = dict(n=int(n.sum()), method=float(bm[0]), ours=float(bo[0]), **summarise(bm[0] - bo[0], bm[1:] - bo[1:]))
        co = ratio(*common['ours'])
        r['common_values'] = {m: float(ratio(*common[m])[0]) for m in GPU}
        r['n_common'] = int(common['ours'][1].sum())
        for m in GPU[1:]:
            cm = ratio(*common[m])
            r['common'][m] = summarise(cm[0] - co[0], cm[1:] - co[1:])
        res[('pair', name)] = r
    return res, G, len(crops)


def holm(ps):
    order = np.argsort(ps); n = len(ps); adj = np.empty(n); run = 0
    for rank, k in enumerate(order):
        run = max(run, min(1.0, (n - rank) * ps[k])); adj[k] = run
    return adj


def main():
    T, Gt, Nt = analyse('test'); V, Gv, Nv = analyse('val')
    # Holm family: every (metric x baseline) test comparison; pair metrics use the both-matched set
    fam = []
    for (kind, name), r in T.items():
        for m in BASE:
            p = r['vs'][m]['p'] if kind == 'det' else r['both'][m]['p']
            fam.append(((kind, name), m, p))
    adj = holm(np.array([f[2] for f in fam]))
    out = {'test_groups': Gt, 'test_crops': Nt, 'val_groups': Gv, 'val_crops': Nv, 'holm_family_size': len(fam), 'rows': []}
    for ((kind, name), m, p), pa in zip(fam, adj):
        rt, rv = T[(kind, name)], V[(kind, name)]
        st = rt['vs'][m] if kind == 'det' else rt['both'][m]
        sv = rv['vs'][m] if kind == 'det' else rv['both'][m]
        row = dict(kind=kind, metric=name, method=m, better=rt['better'],
                   ours=rt['values']['ours'] if kind == 'det' else st['ours'],
                   method_value=rt['values'][m] if kind == 'det' else st['method'],
                   diff=st['diff'], lo=st['lo'], hi=st['hi'], p=p, p_holm=float(pa),
                   val_diff=sv['diff'], val_lo=sv['lo'], val_hi=sv['hi'],
                   val_same_sign=bool(np.sign(sv['diff']) == np.sign(st['diff'])),
                   val_sig=bool(sv['lo'] > 0 or sv['hi'] < 0))
        if kind == 'pair':
            row['n_both'] = st['n']
            c = rt['common'].get(m)
            if c:
                row.update(common_diff=c['diff'], common_lo=c['lo'], common_hi=c['hi'],
                           common_val_diff=rv['common'][m]['diff'], common_val_lo=rv['common'][m]['lo'], common_val_hi=rv['common'][m]['hi'])
        out['rows'].append(row)
    out['pair_own_values_test'] = {name: r['own'] for (k, name), r in T.items() if k == 'pair'}
    out['pair_common_values_test'] = {name: r['common_values'] for (k, name), r in T.items() if k == 'pair'}
    out['n_common_test'] = T[('pair', 'chamfer_px')]['n_common']; out['n_common_val'] = V[('pair', 'chamfer_px')]['n_common']
    out['det_values_test'] = {name: r['values'] for (k, name), r in T.items() if k == 'det'}
    out['det_values_val'] = {name: r['values'] for (k, name), r in V.items() if k == 'det'}
    json.dump(out, open(OUT / 'results.json', 'w'), indent=1)
    # compact table
    with open(OUT / 'table.tsv', 'w') as fh:
        cols = ['metric', 'method', 'better', 'ours', 'method_value', 'diff', 'lo', 'hi', 'p_holm', 'val_diff', 'val_lo', 'val_hi', 'n_both', 'common_diff', 'common_lo', 'common_hi', 'common_val_diff']
        fh.write('\t'.join(cols) + '\n')
        for r in out['rows']:
            fh.write('\t'.join(f'{r[c]:.4g}' if isinstance(r.get(c), float) else str(r.get(c, '')) for c in cols) + '\n')
    print('family', len(fam), 'test groups', Gt, 'val groups', Gv, 'common', out['n_common_test'], out['n_common_val'])


if __name__ == '__main__':
    main()
