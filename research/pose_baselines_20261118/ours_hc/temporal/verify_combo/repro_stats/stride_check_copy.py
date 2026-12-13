#!/usr/bin/env python3
"""Fast-motion check for the combination (reads pseudo GT; scoring only, nothing is tuned).
Pseudo 'move' sequences are subsampled at temporal stride 1, 2, 3 (motion per step x1, x2, x3; dt scaled), the same
test the smooth_gap verifier used. Methods: raw H9, byte_hyst alone, byte_hyst + RTS (combo). Paper matcher
(common.match_arms), paired cluster bootstrap over split_group_id (2000 resamples). Writes results/stride_check.json.
"""
import json, os, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

os.environ.setdefault('OMP_NUM_THREADS', '1')
T = Path('$CAMPAIGN/ours_hc/temporal')
sys.path.insert(0, str(T / 'harness')); sys.path.insert(0, str(T / 'combo'))
import api  # noqa: E402
from common import match_arms  # noqa: E402
import combo  # noqa: E402

LAB = {}
for l in open(T / 'harness' / 'pseudo' / 'labels.jsonl'):
    r = json.loads(l); LAB[r['uid']] = r


def job(args):
    name, ctx, frames, stride = args
    fr = frames[::stride]
    c = dict(ctx, dt=ctx['dt'] * stride, name=f"{ctx['name']}_s{stride}")
    outs = {'h9': [f['polys'] for f in fr],
            'byte': [o['arms'] for o in combo.process(fr, c, smooth_off=True)],
            'combo': [o['arms'] for o in combo.process(fr, c)]}
    acc = {}
    for m, arms in outs.items():
        a = np.zeros((2, 3))
        for f, dec in zip(fr, arms):
            gt = [np.asarray(g, np.float32) for g in LAB[f['uid']]['arms_gt']]
            dec = [np.asarray(x, np.float32) for x in dec]
            m8 = match_arms(dec, gt, 8.0); m4 = match_arms(dec, gt, 4.0)
            a[0] += [m8['tp'], m8['fp'], m8['fn']]; a[1] += [m4['tp'], m4['fp'], m4['fn']]
        acc[m] = a
    return stride, LAB[fr[0]['uid']]['split_group_id'], acc


def main():
    units = [(n, ctx, fr) for n, ctx, fr in api.iter_units('h9', ('pseudo',), True, 'pseudo', None)
             if LAB[fr[0]['uid']]['regime'] == 'move']
    jobs = [(n, ctx, fr, s) for s in (1, 2, 3) for n, ctx, fr in units]
    with Pool(16) as p:
        res = p.map(job, jobs, chunksize=1)
    f1 = lambda a: 2 * a[0] / (2 * a[0] + a[1] + a[2])
    rng = np.random.default_rng(20261126); out = {}
    for s in (1, 2, 3):
        R = [r for r in res if r[0] == s]
        g = np.array([r[1] for r in R]); ug = np.unique(g); gi = {k: np.where(g == k)[0] for k in ug}
        boots = [np.concatenate([gi[k] for k in rng.choice(ug, len(ug))]) for _ in range(2000)]
        for ti, tol in ((0, 8), (1, 4)):
            A = {m: np.array([r[2][m][ti] for r in R]) for m in ('h9', 'byte', 'combo')}
            for m in A:
                out[f's{s}|F1@{tol}|{m}'] = round(float(f1(A[m].sum(0))), 4)
            for a, b in (('combo', 'h9'), ('byte', 'h9'), ('combo', 'byte')):
                d = [f1(A[a][bb].sum(0)) - f1(A[b][bb].sum(0)) for bb in boots]
                out[f's{s}|F1@{tol}|{a}-{b}'] = [round(float(f1(A[a].sum(0)) - f1(A[b].sum(0))), 4)] + \
                    [round(float(x), 4) for x in np.percentile(d, [2.5, 97.5])]
        out[f's{s}|n_seq'] = len(R)
    for k, v in out.items():
        print(k, v)
    json.dump(out, open('$CAMPAIGN/ours_hc/temporal/verify_combo/repro_stats/stride_check_rerun.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
