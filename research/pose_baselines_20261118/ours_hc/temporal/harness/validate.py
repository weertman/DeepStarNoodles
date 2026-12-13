#!/usr/bin/env python3
"""Validate the pseudo-video against the labels and against the real clips (raw base models, no post-processing).

python validate.py  -> results/validation.json, results/validation.txt
  1. renderer: clean re-render (identity geometry, no nuisances; pseudo_clean0) vs the val PNG (grey-level MAE) and
     H9 F1 on: the same 160 val crops / clean re-render / frame 0 with nuisances / all pseudo frames / full val;
  2. instability on pseudo-video (rest / move regimes, arm-count strata, sleepy_stars family) vs real clips, per
     base model, from results/<m>/metrics.json;
  3. strength sensitivity of the rest regime (pseudo_k<k>_rest builds, results/<m>_k<k>_rest/metrics.json);
  4. does the pseudo-video rank the base models' stability as the real clips do?
"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np, cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import ROOT, CACHE, load_arms, match_arms  # noqa: E402

METHODS = ['h9', 'd4', 'yolo_pose']
KEYS = ['count_absdiff', 'events_per100', 'appear_per100', 'vanish_per100', 'split_per100', 'merge_per100', 'jump_per100']


def f1(preds, rows, tol, gt_key='arms_gt'):
    tp = fp = fn = 0
    for r in rows:
        m = match_arms(load_arms(preds[r['uid']]), [np.asarray(g, float) for g in r[gt_key]], tol)
        tp += m['tp']; fp += m['fp']; fn += m['fn']
    return 2 * tp / (2 * tp + fp + fn)


def main():
    L = []; out = {}
    val = {r['uid']: r for r in map(json.loads, open(ROOT / 'data' / 'val.jsonl'))}
    clean = [json.loads(l) for l in open(HERE / 'pseudo_clean0' / 'labels.jsonl')]
    pseudo = [json.loads(l) for l in open(HERE / 'pseudo' / 'labels.jsonl')]
    mae = [float(np.abs(cv2.imread(str(HERE / 'pseudo_clean0' / r['image'])).astype(float) -
                        cv2.imread(str(ROOT / 'data' / val[r['src_uid']]['image'])).astype(float)).mean()) for r in clean]
    out['render_mae'] = dict(median=float(np.median(mae)), p90=float(np.percentile(mae, 90)), max=float(np.max(mae)))
    L.append(f"1. renderer: clean re-render vs val PNG, grey-level MAE median {np.median(mae):.2f} p90 {np.percentile(mae, 90):.2f} max {np.max(mae):.2f} (0-255)")
    sub = [val[r['src_uid']] for r in clean]
    f0 = [r for r in pseudo if r['t'] == 0]
    out['f1'] = {}
    L.append('   F1 @8 / @4          full val (478)  same 160 val crops  clean re-render  frame 0 (nuisance)  all 5120 frames')
    for m in METHODS:
        if not (CACHE / m / 'pseudo_preds.json').exists():
            continue
        vp = json.load(open(CACHE / m / 'val_preds.json')); pp = json.load(open(CACHE / m / 'pseudo_preds.json'))
        cp = json.load(open(CACHE / m / 'pseudo_clean0_preds.json')) if (CACHE / m / 'pseudo_clean0_preds.json').exists() else None
        row = {}
        for tol in (8, 4):
            row[tol] = [f1(vp, list(val.values()), tol), f1(vp, sub, tol), f1(cp, clean, tol) if cp else np.nan, f1(pp, f0, tol), f1(pp, pseudo, tol)]
        out['f1'][m] = row
        L.append(f'   {m:10s} ' + '  '.join(f'{a:.4f}/{b:.4f}' for a, b in zip(row[8], row[4])))
    # 0. baseline table
    L.insert(0, '0. BASELINE (raw per-frame models). pseudo: 160 seq x 32 frames; * = CI of (method - h9) excludes 0')
    pos = 1
    hdr = '   method      F1@8    F1@4   F1@8rest F1@8move |dn|    ev/100  spl+mrg detflk dupblk tipjit idswL'
    L.insert(pos, hdr); pos += 1
    out['baseline'] = {}
    for m in METHODS:
        p = HERE / 'results' / m / 'metrics.json'
        if not p.exists():
            continue
        r = json.load(open(p)); d = r['pseudo']['all']; v = r['pseudo'].get('vs_ref', {})
        st = lambda k: ('*' if v.get(k, {}).get('sig') else ' ')
        out['baseline'][m] = r['pseudo']['all'] | {'clips': {c: {k: x[k] for k in ('count_absdiff', 'events_per100', 'count_mean')} for c, x in r['clips'].items()}}
        L.insert(pos, f"   {m:10s} {d['F1@8']:.4f}{st('F1@8')}{d['F1@4']:.4f}{st('F1@4')} {r['pseudo']['rest']['F1@8']:.4f}  {r['pseudo']['move']['F1@8']:.4f}  "
                      f"{d['count_absdiff']:.3f}{st('count_absdiff')} {d['events_per100']:6.2f}{st('events_per100')} "
                      f"{d['split_per100'] + d['merge_per100']:6.2f}  {d['det_flicker_per100']:5.2f}{st('det_flicker_per100')} "
                      f"{d['dup_blink_per100']:5.2f}{st('dup_blink_per100')} {d['err_tip_jitter_mean']:5.2f}{st('err_tip_jitter_mean')} {d['idsw_linker_per100']:5.2f}")
        pos += 1
    clips = sorted({c for m in out['baseline'] for c in out['baseline'][m]['clips']}, key=lambda c: (c not in ('flip_i2', 'sleepy_t04A'), c))
    L.insert(pos, '   clips |dn| / events per 100 arm-frames (mean count):'); pos += 1
    for m in out['baseline']:
        r = json.load(open(HERE / 'results' / m / 'metrics.json'))
        cells = []
        for c in clips:
            x = r['clips'].get(c)
            if x is None:
                cells.append(f'{c} NA'); continue
            v = x.get('vs_ref', {})
            st = lambda k: ('*' if v.get(k, {}).get('sig') else '')
            cells.append(f"{c} {x['count_absdiff']:.3f}{st('count_absdiff')}/{x['events_per100']:.2f}{st('events_per100')} ({x['count_mean']:.1f})")
        L.insert(pos, f'   {m:10s} ' + '; '.join(cells)); pos += 1
    # 2. instability
    L.append('2. instability of the raw models: pseudo-video (exact known-transform linking) vs real clips (ICP linking)')
    L.append('   ' + 'set'.ljust(34) + ''.join(k.replace('_per100', '').rjust(10) for k in KEYS) + '   dup/100  dupblink  count')
    out['instability'] = defaultdict(dict)
    for m in METHODS:
        p = HERE / 'results' / m / 'metrics.json'
        if not p.exists():
            continue
        r = json.load(open(p))
        if r.get('pseudo'):
            for k in ['all', 'rest', 'move', 'rest_arms_3-7', 'rest_arms_8-12', 'rest_arms_13+', 'move_arms_3-7', 'move_arms_8-12', 'move_arms_13+', 'family_sleepy_stars']:
                d = r['pseudo'].get(k)
                if d is None:
                    continue
                out['instability'][m][f'pseudo_{k}'] = {x: d[x] for x in KEYS + ['dup_per100', 'dup_blink_per100', 'count_mae']}
                L.append(f'   {m:9s} pseudo {k:20s}' + ''.join(f'{d[x]:10.3f}' for x in KEYS) +
                         f"{d['dup_per100']:10.2f}{d['dup_blink_per100']:10.2f}  (n/a)")
        for c, d in r['clips'].items():
            out['instability'][m][f'clip_{c}'] = {x: d[x] for x in KEYS + ['count_mean']}
            L.append(f'   {m:9s} clip   {c:20s}' + ''.join(f'{d[x]:10.3f}' for x in KEYS) + f"{'':20s}{d['count_mean']:7.2f}")
    # 3. strength sensitivity
    L.append('3. strength sensitivity, rest regime only (82 sequences each; k = photometric nuisance multiplier)')
    out['strength'] = {}
    for m in METHODS:
        for k in ('0', '0.5', '1', '2'):
            p = HERE / 'results' / (f'{m}' if k == '1' else f'{m}_k{k}_rest') / 'metrics.json'
            if not p.exists():
                continue
            d = json.load(open(p))['pseudo']['rest' if k == '1' else 'all']
            out['strength'][f'{m}_k{k}'] = {x: d[x] for x in KEYS + ['F1@8', 'F1@4', 'dup_blink_per100']}
            L.append(f'   {m:9s} k={k:4s} F1@8 {d["F1@8"]:.4f} F1@4 {d["F1@4"]:.4f}' + ''.join(f' {x.replace("_per100", "")} {d[x]:.3f}' for x in KEYS) +
                     f' dupblink {d["dup_blink_per100"]:.2f}')
    # 4. ranking agreement
    L.append('4. stability ranking of the base models (lower |dn| and events/100 = steadier)')
    for key in ('count_absdiff', 'events_per100'):
        for setname in sorted({s for m in out['instability'] for s in out['instability'][m]}):
            vals = {m: out['instability'][m][setname][key] for m in out['instability'] if setname in out['instability'][m]}
            if len(vals) > 1:
                L.append(f'   {key:14s} {setname:28s} ' + ' < '.join(f'{m} {v:.3f}' for m, v in sorted(vals.items(), key=lambda x: x[1])))
    (HERE / 'results' / 'validation.txt').write_text('\n'.join(L) + '\n')
    json.dump(out, open(HERE / 'results' / 'validation.json', 'w'), indent=1, default=float)
    print('\n'.join(L))


if __name__ == '__main__':
    main()
