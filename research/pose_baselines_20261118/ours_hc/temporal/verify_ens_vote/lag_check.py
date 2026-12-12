"""Verifier-only (reads pseudo GT): lag, fold-B accuracy, arm count, occlusion recall on the pseudo-video.
usage: lag_check.py NAME=preds_pseudo.json ...   (h9 cache always included)"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
T = Path('$CAMPAIGN/ours_hc/temporal')
sys.path.insert(0, str(T / 'harness'))
from common import match_arms
lab = [json.loads(l) for l in open(T / 'harness' / 'pseudo' / 'labels.jsonl')]
L = {r['uid']: r for r in lab}
folds = json.load(open(T / 'cand_ens_vote' / 'folds.json'))['fold']
seqs = defaultdict(list)
for r in lab: seqs[r['seq']].append(r)
for s in seqs: seqs[s].sort(key=lambda r: r['t'])
def src(p, c): return np.asarray(p, float) * (c['side'] / 512.0) + np.array([c['left'], c['top']])
def res(p, n=40):
    p = np.asarray(p, float); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    s = np.linspace(0, d[-1], n); return np.c_[np.interp(s, d, p[:, 0]), np.interp(s, d, p[:, 1])]
def cham(a, b):
    D = np.linalg.norm(a[:, None] - b[None], axis=2); return 0.5 * (D.min(1).mean() + D.min(0).mean())
P = {'h9': json.load(open(T / 'harness' / 'cache' / 'h9' / 'pseudo_preds.json'))}
for a in sys.argv[1:]:
    k, v = a.split('='); P[k] = json.load(open(v))
def arms(x): return x['arms'] if isinstance(x, dict) else x
out = {}
for k, pred in P.items():
    acc = defaultdict(lambda: np.zeros(3)); lag = defaultdict(list); nar = defaultdict(list)
    for s, rs in seqs.items():
        f = folds[s]; reg = rs[0]['regime']
        for i, r in enumerate(rs):
            dec = [np.asarray(d, np.float32) for d in arms(pred[r['uid']])]
            gt = [np.asarray(g, np.float32) for g in r['arms_gt']]
            m = match_arms(dec, gt, 8.0)
            for key in (f'fold{f}', f'fold{f}_{reg}', 'all'):
                acc[key] += [m['tp'], m['fp'], m['fn']]
            nar[reg].append(len(dec) - len(gt))
            if i == 0 or reg != 'move':
                continue
            prev = rs[i - 1]
            for pi, gi, c in m['matches']:
                ps = res(src(dec[pi], r['crop'])); g_t = res(src(gt[gi], r['crop']))
                # same GT arm index at t-1 (GT arm order is fixed within a sequence)
                g_p = res(src(prev['arms_gt'][gi], prev['crop']))
                mv = cham(g_t, g_p)
                if mv < 2.0: continue   # need visible motion
                lag[f'fold{f}'].append((cham(ps, g_t), cham(ps, g_p), mv))
    o = {}
    for key, v in acc.items():
        tp, fp, fn = v; o[f'F1@8_{key}'] = round(2 * tp / (2 * tp + fp + fn), 4)
    for key, v in lag.items():
        v = np.array(v); o[f'lag_{key}'] = dict(n=len(v), d_to_gt_t=round(v[:, 0].mean(), 3), d_to_gt_tm1=round(v[:, 1].mean(), 3),
                                                 gt_motion=round(v[:, 2].mean(), 3), frac_closer_to_prev=round(float((v[:, 1] < v[:, 0]).mean()), 3))
    for reg, v in nar.items(): o[f'count_err_mean_{reg}'] = round(float(np.mean(v)), 3)
    out[k] = o
    print(k, json.dumps(o))
json.dump(out, open(T / 'verify_ens_vote' / 'lag_check.json', 'w'), indent=1)
