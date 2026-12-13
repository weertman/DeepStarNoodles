#!/usr/bin/env python3
"""Paired group bootstrap (2,000 draws, seed 20261119) of the shape / arm-set metrics; (method - ours).

Reads features_{test,val}.npz from compute.py, writes results.json and results_table.tsv.
For 'closer_to_gt' metrics the compared quantity is |value - GT value| (GT computed on the same draw).
"""
import json
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent
METHODS = ['ours', 'keypoint_rcnn', 'yolo_pose', 'dlc', 'sleap', 'armseg', 'classical']
NDRAW, SEED = 2000, 20261119
BINS = np.arange(0.0, 180.0001, 0.25)


def r(n, d):
    return np.divide(n, d, out=np.full(np.broadcast(n, d).shape, np.nan), where=np.asarray(d) != 0)


def w1(hp, hg):
    cp = np.cumsum(hp, -1) / np.maximum(hp.sum(-1, keepdims=True), 1)
    cg = np.cumsum(hg, -1) / np.maximum(hg.sum(-1, keepdims=True), 1)
    return np.abs(cp - cg).sum(-1) * (BINS[1] - BINS[0])


def ks(hp, hg):
    cp = np.cumsum(hp, -1) / np.maximum(hp.sum(-1, keepdims=True), 1)
    cg = np.cumsum(hg, -1) / np.maximum(hg.sum(-1, keepdims=True), 1)
    return np.abs(cp - cg).max(-1)


def metric_defs():
    """name -> (better, fn(T, Hh) -> value, gt_fn or None, description). T: key->array, Hh: hkey->array(..., bins)."""
    D = {}
    D['count_exact'] = ('higher', lambda T, H: r(T['count_exact'], T['crops']), None, 'fraction of crops with n_pred == n_gt')
    D['count_mae'] = ('lower', lambda T, H: r(T['count_abs'], T['crops']), None, 'mean |n_pred - n_gt| per crop')
    D['count_bias'] = ('closer_to_gt', lambda T, H: r(T['count_signed'], T['crops']), lambda T, H: 0 * T['crops'], 'mean (n_pred - n_gt) per crop')
    D['count_over'] = ('lower', lambda T, H: r(T['count_over'], T['crops']), None, 'fraction of crops with too many arms')
    D['count_under'] = ('lower', lambda T, H: r(T['count_under'], T['crops']), None, 'fraction of crops with too few arms')
    for R, lab in (('R1', 'as drawn, 4 px'), ('R1c', 'own vertices Chaikin x2, 4 px'), ('R2', 'common: 8 nodes + Chaikin x2, 4 px')):
        D[f'{R}_kink_per100'] = ('closer_to_gt', (lambda R: lambda T, H: 100 * r(T[f'{R}_kink'], T[f'{R}_ang']))(R),
                                 (lambda R: lambda T, H: 100 * r(T[f'gt_{R}_kink'], T[f'gt_{R}_ang']))(R),
                                 f'all predicted arms ({lab}): turning angles > 30 deg per 100 4-px steps')
        D[f'{R}_kinkyarm'] = ('closer_to_gt', (lambda R: lambda T, H: r(T[f'{R}_kinkyarm'], T[f'{R}_arms']))(R),
                              (lambda R: lambda T, H: r(T[f'gt_{R}_kinkyarm'], T[f'gt_{R}_arms']))(R),
                              f'all predicted arms ({lab}): fraction of arms with >= 1 kink > 30 deg')
        D[f'{R}_W1_all'] = ('lower', (lambda R: lambda T, H: w1(H[f'{R}_all'], H[f'{R}_gtall']))(R), None,
                            f'W1 (deg per 4 px) between pooled turning angles of all predicted arms and all GT arms ({lab})')
        D[f'{R}_KS_all'] = ('lower', (lambda R: lambda T, H: ks(H[f'{R}_all'], H[f'{R}_gtall']))(R), None, f'KS, same ({lab})')
        D[f'{R}_W1_matched'] = ('lower', (lambda R: lambda T, H: w1(H[f'{R}_mpred'], H[f'{R}_mgt']))(R), None,
                                f'W1 between turning angles of matched predictions and their own GT arms ({lab})')
        D[f'{R}_KS_matched'] = ('lower', (lambda R: lambda T, H: ks(H[f'{R}_mpred'], H[f'{R}_mgt']))(R), None, f'KS, matched ({lab})')
        D[f'm_{R}_kink_per100'] = ('closer_to_gt', (lambda R: lambda T, H: 100 * r(T[f'm_{R}_kink'], T[f'm_{R}_ang']))(R),
                                   (lambda R: lambda T, H: 100 * r(T[f'm_{R}_gtkink'], T[f'm_{R}_gtang']))(R),
                                   f'matched arms ({lab}): kinks > 30 deg per 100 steps (GT = their GT arms)')
        D[f'm_{R}_rate_abserr'] = ('lower', (lambda R: lambda T, H: r(T[f'm_{R}_rate_abserr'], T['m_n']))(R), None,
                                   f'matched arms ({lab}): |mean turning per 4 px (pred) - (GT)|, deg')
        D[f'm_{R}_rate_err'] = ('closer_to_gt', (lambda R: lambda T, H: r(T[f'm_{R}_rate_err'], T['m_n']))(R), lambda T, H: 0 * T['m_n'],
                                f'matched arms ({lab}): signed excess mean turning per 4 px (pred - GT), deg')
        D[f'm_{R}_armW1'] = ('lower', (lambda R: lambda T, H: r(T[f'm_{R}_armW1'], T['m_n']))(R), None,
                             f'matched arms ({lab}): per-arm W1 between pred and GT turning angles, mean over arms')
    D['nat_spacing'] = ('info', lambda T, H: r(T['nat_seglen'], T['nat_seg']), None, 'mean native vertex spacing (px)')
    D['nat_verts'] = ('info', lambda T, H: r(T['nat_verts'], T['nat_arms']), None, 'mean native vertices per arm')
    D['nat_kink_per100'] = ('info', lambda T, H: 100 * r(T['nat_kink'], T['nat_ang']), None, 'native vertices: turning > 30 deg per 100 vertices')
    D['m_tort_abserr'] = ('lower', lambda T, H: r(T['m_tort_abserr'], T['m_n']), None, 'matched: |tortuosity pred - GT| (arc/chord, capped 5)')
    D['m_len_abslog'] = ('lower', lambda T, H: r(T['m_len_ratio_abslog'], T['m_n']), None, 'matched: mean |log(length pred / GT)|')
    D['m_orient_ok'] = ('higher', lambda T, H: r(T['m_orient_ok'], T['m_n']), None, 'matched: fraction drawn base->tip')
    D['m_base_err'] = ('lower', lambda T, H: r(T['m_base_err_free'], T['m_n']), None, 'matched: mean base-end error (px, orientation-free)')
    D['m_heading_err'] = ('lower', lambda T, H: r(T['m_heading_err'], T['m_n']), None, 'matched: mean |heading difference| over 20 equal-arc segments (deg)')
    D['m_bend_err'] = ('lower', lambda T, H: r(T['m_bend_err'], T['m_n']), None, 'matched: heading-profile error with global rotation removed (deg)')
    D['m_net_turn_err'] = ('lower', lambda T, H: r(T['m_net_turn_err'], T['m_n']), None, 'matched: |net signed turning pred - GT| (deg, R2)')
    D['m_tip_err'] = ('lower', lambda T, H: r(T['m_tip_err'], T['m_n']), None, 'matched: tip-end error (px)')
    D['m_len_logratio'] = ('closer_to_gt', lambda T, H: r(T['m_len_logratio'], T['m_n']), lambda T, H: 0 * T['m_n'], 'matched: mean log(length pred / GT)')
    D['m_wiggle_per100px'] = ('closer_to_gt', lambda T, H: 100 * r(T['m_wiggle'], T['m_len_pred']), lambda T, H: 100 * r(T['m_gt_wiggle'], T['m_len_gt']),
                              'matched: inflections (sign changes of turning > 2 deg) per 100 px')
    D['all_wiggle_per100px'] = ('closer_to_gt', lambda T, H: 100 * r(T['all_wiggle'], T['all_len']), lambda T, H: 100 * r(T['gt_all_wiggle'], T['gt_all_len']),
                                'all arms: inflections per 100 px')
    D['pp_dup_per100pred'] = ('lower', lambda T, H: 100 * r(T['pp_dup_pairs'], T['n_pred']), None, 'pairs of predictions within 8 px Chamfer of each other (GT-free duplicates), per 100 predictions')
    for q in range(4):
        D[f'recall_curlQ{q+1}'] = ('higher', (lambda q: lambda T, H: r(T[f'c{q}_tp'], T[f'c{q}_n']))(q), None, f'recall of GT arms in val curl quartile {q+1} (R2 total turning)')
    D['recall_long_curled'] = ('higher', lambda T, H: r(T['longcurl_tp'], T['longcurl_n']), None, 'recall of GT arms in top length AND top curl quartile')
    # arm-set taxonomy, per 100 GT arms
    for k, lab in (('fp_merged', 'unmatched predictions spanning two GT arms'),
                   ('fp_duplicate', 'unmatched predictions duplicating an already matched GT arm'),
                   ('fp_fragment', 'unmatched on-arm pieces covering < 50% of a GT arm'),
                   ('fp_onarm_unmatched', 'unmatched on-arm predictions covering >= 50% but failing 8-px gate'),
                   ('fp_partial', 'unmatched predictions 30-80% on an arm (drifted / overextended)'),
                   ('fp_spur_in', 'unmatched predictions < 30% on any GT arm, inside the star hull'),
                   ('fp_spur_out', 'unmatched predictions < 30% on any GT arm, outside the star hull (neighbour / background)'),
                   ('fn_merged', 'missed GT arms absorbed by a merged or elsewhere-matched prediction'),
                   ('fn_split', 'missed GT arms split into >= 2 on-arm pieces covering >= 50%'),
                   ('fn_onarm', 'missed GT arms with an on-arm prediction covering >= 50% (gate failure)'),
                   ('fn_displaced', 'missed GT arms 30%+ covered by an off-arm prediction'),
                   ('fn_missed', 'missed GT arms with < 30% covered by any prediction (nothing drawn)'),
                   ('gt_dup', 'GT arms with >= 2 full on-arm predictions'),
                   ('fp', 'all unmatched predictions'), ('fn', 'all missed GT arms')):
        D[k + '_per100gt'] = ('lower', (lambda k: lambda T, H: 100 * r(T[k], T['n_gt']))(k), None, lab + ', per 100 GT arms')
    D['fp_spur_out_per100pred'] = ('lower', lambda T, H: 100 * r(T['fp_spur_out'], T['n_pred']), None, 'outside-hull spurious, per 100 predictions')
    D['fp_duplicate_per100pred'] = ('lower', lambda T, H: 100 * r(T['fp_duplicate'], T['n_pred']), None, 'duplicates per 100 predictions')
    D['merged_any_per100pred'] = ('lower', lambda T, H: 100 * r(T['merged_any'], T['n_pred']), None, 'any prediction (matched or not) spanning two GT arms, per 100 predictions')
    D['short_recall'] = ('higher', lambda T, H: r(T['short_tp'], T['short_n']), None, 'recall of short GT arms (< val length Q1)')
    D['short_missed_frac'] = ('lower', lambda T, H: r(T['short_missed'], T['short_n']), None, 'short GT arms with nothing drawn (< 30% covered)')
    for q in range(4):
        D[f'recall_lenQ{q+1}'] = ('higher', (lambda q: lambda T, H: r(T[f'q{q}_tp'], T[f'q{q}_n']))(q), None, f'recall of GT arms in val length quartile {q+1}')
    # crossings
    D['pred_cross_per_crop'] = ('closer_to_gt', lambda T, H: r(T['pred_cross_pairs'], T['crops']), lambda T, H: r(T['gt_cross_pairs'], T['crops']),
                                'crossing pairs per crop (distinct arms, Chamfer > 8 px; outside disc, >= 8 px from ends)')
    D['crop_spurious_cross'] = ('lower', lambda T, H: r(T['crop_gt_nocross_predcross'], T['crop_gt_nocross']), None,
                                'crops whose GT arms do not cross but predicted arms do')
    D['crop_missed_cross'] = ('lower', lambda T, H: r(T['crop_gt_cross_prednone'], T['crop_gt_cross']), None,
                              'crops whose GT arms cross but no predicted arms do')
    D['mp_spur_per1000'] = ('lower', lambda T, H: 1000 * r(T['mp_spur'], T['mp_gtnocross']), None, 'matched arm pairs: pred cross, GT not, per 1000 non-crossing GT pairs')
    D['mp_missed'] = ('lower', lambda T, H: r(T['mp_missed'], T['mp_gtcross']), None, 'matched arm pairs: GT cross, pred not (fraction of crossing GT pairs)')
    # bases / central disc
    D['base_out'] = ('lower', lambda T, H: r(T['base_out'], T['base_n']), None, 'predicted arms whose first vertex is outside the GT disc (max GT base radius + 8 px)')
    D['base_out_free'] = ('lower', lambda T, H: r(T['base_out_free'], T['base_n']), None, 'same, nearer endpoint (orientation-free)')
    D['mbase_out'] = ('lower', lambda T, H: r(T['mbase_out'], T['mbase_n']), None, 'matched arms only, first vertex outside GT disc')
    D['disp_abslogratio'] = ('lower', lambda T, H: r(T['disp_abslogratio'], T['disp_n']), None, 'mean |log(RMS base dispersion pred / GT)| per crop')
    D['disp_logratio'] = ('closer_to_gt', lambda T, H: r(T['disp_logratio'], T['disp_n']), lambda T, H: 0 * T['disp_n'], 'mean log(RMS dispersion pred / GT)')
    D['disp_med_abslogratio'] = ('lower', lambda T, H: r(T['disp_med_abslogratio'], T['disp_n']), None, 'mean |log(median base radius pred / GT)|')
    D['disp_med_logratio'] = ('closer_to_gt', lambda T, H: r(T['disp_med_logratio'], T['disp_n']), lambda T, H: 0 * T['disp_n'], 'mean log(median base radius pred / GT)')
    D['disp_centroid_off'] = ('lower', lambda T, H: r(T['disp_centroid_off'], T['disp_n']), None, 'mean distance between median pred base and median GT base (px)')
    return D


COMMON = [  # per-arm vkeys, on GT arms matched by both ours and the method
    ('c_R1_kink_per100', 'closer_to_gt', lambda V: 100 * r(V['R1_kink'], V['R1_ang']), lambda V: 100 * r(V['R1_gtkink'], V['R1_gtang'])),
    ('c_R2_kink_per100', 'closer_to_gt', lambda V: 100 * r(V['R2_kink'], V['R2_ang']), lambda V: 100 * r(V['R2_gtkink'], V['R2_gtang'])),
    ('c_R1c_kink_per100', 'closer_to_gt', lambda V: 100 * r(V['R1c_kink'], V['R1c_ang']), lambda V: 100 * r(V['R1c_gtkink'], V['R1c_gtang'])),
    ('c_R1_rate_abserr', 'lower', lambda V: r(V['R1_rate_abserr'], V['n']), None),
    ('c_R1c_rate_abserr', 'lower', lambda V: r(V['R1c_rate_abserr'], V['n']), None),
    ('c_R2_rate_abserr', 'lower', lambda V: r(V['R2_rate_abserr'], V['n']), None),
    ('c_R1_armW1', 'lower', lambda V: r(V['R1_armW1'], V['n']), None),
    ('c_R1c_armW1', 'lower', lambda V: r(V['R1c_armW1'], V['n']), None),
    ('c_R2_armW1', 'lower', lambda V: r(V['R2_armW1'], V['n']), None),
    ('c_heading_err', 'lower', lambda V: r(V['heading_err'], V['n']), None),
    ('c_bend_err', 'lower', lambda V: r(V['bend_err'], V['n']), None),
    ('c_net_turn_err', 'lower', lambda V: r(V['net_turn_err'], V['n']), None),
    ('c_tip_err', 'lower', lambda V: r(V['tip_err'], V['n']), None),
    ('c_len_logratio', 'closer_to_gt', lambda V: r(V['len_logratio'], V['n']), lambda V: 0 * V['n']),
    ('c_wiggle_per100px', 'closer_to_gt', lambda V: 100 * r(V['wiggle'], V['len_pred']), lambda V: 100 * r(V['gt_wiggle'], V['len_gt'])),
    ('c_tort_abserr', 'lower', lambda V: r(V['tort_abserr'], V['n']), None),
    ('c_len_abslog', 'lower', lambda V: r(V['len_ratio_abslog'], V['n']), None),
    ('c_chamfer', 'lower', lambda V: r(V['chamfer'], V['n']), None),
    ('c_base_err', 'lower', lambda V: r(V['base_err_free'], V['n']), None),
    ('c_orient_ok', 'higher', lambda V: r(V['orient_ok'], V['n']), None),
]


def load(split):
    z = np.load(OUT / f'features_{split}.npz', allow_pickle=False)
    groups = z['groups']; ug, gi = np.unique(groups, return_inverse=True)
    keys = list(z['keys']); hkeys = list(z['hkeys']); vkeys = list(z['vkeys'])

    def gsum(A):
        S = np.zeros((len(ug),) + A.shape[1:]); np.add.at(S, gi, A); return S
    data = {}
    for m in METHODS:
        data[m] = {'F': gsum(z[f'F_{m}']), 'H': gsum(z[f'H_{m}'])}
        if m != 'ours':
            data[m]['Co'] = gsum(z[f'Cours_{m}']); data[m]['Cm'] = gsum(z[f'Cm_{m}'])
    return data, keys, hkeys, vkeys, len(ug)


def weights(G):
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, G, (NDRAW, G))
    W = np.zeros((NDRAW, G))
    for b in range(NDRAW):
        W[b] = np.bincount(idx[b], minlength=G)
    return np.vstack([np.ones((1, G)), W])  # row 0 = full sample


def evaluate(split):
    data, keys, hkeys, vkeys, G = load(split)
    W = weights(G)
    D = metric_defs()
    vals = {}  # metric -> method -> array(NDRAW+1)  (comparison quantity)
    raw = {}   # metric -> method -> point value ; plus 'GT'
    for name, (better, fn, gfn, _) in D.items():
        vals[name] = {}; raw[name] = {}
        for m in METHODS:
            T = {k: W @ data[m]['F'][:, i] for i, k in enumerate(keys)}
            Hh = {k: W @ data[m]['H'][:, i, :] for i, k in enumerate(hkeys)}
            v = fn(T, Hh)
            raw[name][m] = float(v[0])
            if gfn is not None:
                g = gfn(T, Hh)
                if m == 'ours':
                    raw[name]['GT'] = float(np.asarray(g)[0])
                v = np.abs(v - g)
            vals[name][m] = v
    for name, better, fn, gfn in COMMON:
        vals[name] = {}; raw[name] = {}
        for m in METHODS[1:]:
            Vo = {k: W @ data[m]['Co'][:, i] for i, k in enumerate(vkeys)}
            Vm = {k: W @ data[m]['Cm'][:, i] for i, k in enumerate(vkeys)}
            vo, vm = fn(Vo), fn(Vm)
            raw[name][m] = float(vm[0]); raw[name][f'ours_vs_{m}'] = float(vo[0])
            raw[name][f'n_common_{m}'] = float(Vo['n'][0])
            if gfn is not None:
                go, gm = gfn(Vo), gfn(Vm)
                raw[name][f'GT_common_{m}'] = float(go[0])
                vo, vm = np.abs(vo - go), np.abs(vm - gm)
            vals[name][m] = vm; vals[name][f'ours@{m}'] = vo
    return D, vals, raw


def main():
    D = metric_defs(); better = {k: v[0] for k, v in D.items()}; desc = {k: v[3] for k, v in D.items()}
    for name, b, _, g in COMMON:
        better[name] = b; desc[name] = 'GT arms matched by both ours and the method; ' + name
    res = {}
    E = {s: evaluate(s) for s in ('test', 'val')}
    for name in better:
        entry = {'better': better[name], 'definition': desc[name], 'test': E['test'][2][name], 'val': E['val'][2][name], 'vs_ours': {}}
        for m in METHODS[1:]:
            out = {}
            for s in ('test', 'val'):
                vv = E[s][1][name]
                o = vv[f'ours@{m}'] if f'ours@{m}' in vv else vv['ours']
                d = vv[m] - o
                ok = np.isfinite(d[1:])
                lo, hi = np.percentile(d[1:][ok], [2.5, 97.5]) if ok.any() else (np.nan, np.nan)
                out[s] = {'diff': float(d[0]), 'ci95': [float(lo), float(hi)]}
            if better[name] == 'info':
                pass
            # 'diff' is on the comparison quantity (|value - GT| for closer_to_gt)
            sgn = lambda x: 0 if not np.isfinite(x) or x == 0 else (1 if x > 0 else -1)
            out['direction_holds_on_val'] = sgn(out['test']['diff']) == sgn(out['val']['diff'])
            lo, hi = out['test']['ci95']
            if better[name] in ('lower', 'closer_to_gt'):
                out['ours_is'] = 'better' if lo > 0 else 'worse' if hi < 0 else 'n.s.'
            elif better[name] == 'higher':
                out['ours_is'] = 'better' if hi < 0 else 'worse' if lo > 0 else 'n.s.'
            else:
                out['ours_is'] = 'info'
            entry['vs_ours'][m] = out
        res[name] = entry
    (OUT / 'results.json').write_text(json.dumps(res, indent=1))
    # table
    lines = ['metric\tbetter\tGT(test)\t' + '\t'.join(METHODS) + '\t' + '\t'.join(f'{m}-ours [95% CI] (val diff) verdict' for m in METHODS[1:])]
    for name, e in res.items():
        t = e['test']
        cells = [f"{t.get(m, np.nan):.4g}" if m in t else '' for m in METHODS]
        if name.startswith('c_'):
            cells[0] = 'per pair'
        cmp = []
        for m in METHODS[1:]:
            o = e['vs_ours'][m]
            extra = f" ours={t[f'ours_vs_{m}']:.4g} n={t[f'n_common_{m}']:.0f}" if name.startswith('c_') else ''
            cmp.append(f"{o['test']['diff']:+.4g} [{o['test']['ci95'][0]:+.3g},{o['test']['ci95'][1]:+.3g}] (val {o['val']['diff']:+.3g}{'' if o['direction_holds_on_val'] else ' FLIP'}) {o['ours_is']}{extra}")
        lines.append(f"{name}\t{e['better']}\t{t.get('GT', '')}\t" + '\t'.join(cells) + '\t' + '\t'.join(cmp))
    (OUT / 'results_table.tsv').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
