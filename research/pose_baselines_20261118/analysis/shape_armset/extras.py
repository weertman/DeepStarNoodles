#!/usr/bin/env python3
"""Extras: (1) counterfactual GT-free de-duplication of every method (analysis only, nothing saved over),
(2) radial offset of matched bases, (3) turning-angle quantiles, all with the same paired group bootstrap."""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import compute as C
from compute import match_arms, chamfer, _resample_polyline, dedupe, arclen, reps, turning

OUT = Path(__file__).resolve().parent
NDRAW, SEED = 2000, 20261119


def dedup(dec):
    """Drop the shorter of any two predictions within 8 px symmetric Chamfer (longest first)."""
    dec = [np.asarray(d, np.float32).reshape(-1, 2) for d in dec]
    dec = [d for d in dec if len(d) >= 2]
    order = sorted(range(len(dec)), key=lambda i: -arclen(dec[i]))
    P = [_resample_polyline(d, 2.0) for d in dec]
    keep = []
    for i in order:
        if all(chamfer(P[i], P[k]) > C.TOL for k in keep):
            keep.append(i)
    return [dec[i] for i in keep]


def per_crop(split, m):
    rows = [json.loads(l) for l in open(C.labels_path(split))]
    pred = json.load(open(C.pred_path(m, split)))
    out = []
    for r in rows:
        gt = [np.asarray(g, np.float32) for g in r['arms_gt']]
        dec = [np.asarray(d, np.float32).reshape(-1, 2) for d in pred[r['uid']]]
        dec = [d for d in dec if len(d) >= 2]
        dd = dedup(dec)
        m0 = match_arms(dec, gt, C.TOL); m1 = match_arms(dd, gt, C.TOL)
        c = np.mean([g[0] for g in gt], 0)
        rad = []
        for i, j, _ in m0['matches']:
            d = dedupe(dec[i]); g = gt[j]
            ok = np.linalg.norm(d[0] - g[0]) + np.linalg.norm(d[-1] - g[-1]) <= np.linalg.norm(d[0] - g[-1]) + np.linalg.norm(d[-1] - g[0])
            b = d[0] if ok else d[-1]
            rad.append(np.linalg.norm(b - c) - np.linalg.norm(g[0] - c))
        rad = np.array(rad)
        out.append([m0['tp'], m0['fp'], m0['fn'], m1['tp'], m1['fp'], m1['fn'], len(dd), len(gt), float(len(dd) == len(gt)),
                    abs(len(dd) - len(gt)), rad.sum(), np.abs(rad).sum(), float(len(rad)), float((rad > 4).sum()), float((rad < -4).sum())])
    return r['split_group_id'] if False else [r['split_group_id'] for r in rows], np.array(out, float)


def boot(groups, A):
    ug, gi = np.unique(groups, return_inverse=True)
    S = np.zeros((len(ug), A.shape[1])); np.add.at(S, gi, A)
    rng = np.random.default_rng(SEED); idx = rng.integers(0, len(ug), (NDRAW, len(ug)))
    W = np.vstack([np.ones(len(ug))] + [np.bincount(x, minlength=len(ug)) for x in idx])
    return W @ S


def f1(tp, fp, fn):
    return 2 * tp / np.maximum(2 * tp + fp + fn, 1)


def main():
    from multiprocessing import Pool
    res = {}
    for split in ('test', 'val'):
        with Pool(7) as pool:
            outs = pool.starmap(per_crop, [(split, m) for m in C.METHODS])
        T = {m: boot(g, A) for m, (g, A) in zip(C.METHODS, outs)}
        met = {}
        for m in C.METHODS:
            t = T[m]
            met[m] = {'f1': f1(t[:, 0], t[:, 1], t[:, 2]), 'f1_dedup': f1(t[:, 3], t[:, 4], t[:, 5]),
                      'gain_dedup': f1(t[:, 3], t[:, 4], t[:, 5]) - f1(t[:, 0], t[:, 1], t[:, 2]),
                      'count_exact_dedup': t[:, 8] / len(outs[0][1]), 'count_mae_dedup': t[:, 9] / len(outs[0][1]),
                      'base_radial_offset': t[:, 10] / t[:, 12], 'base_radial_absoffset': t[:, 11] / t[:, 12],
                      'base_outward_gt4px': t[:, 13] / t[:, 12], 'base_inward_gt4px': t[:, 14] / t[:, 12]}
        res[split] = {}
        for k in met['ours']:
            res[split][k] = {}
            for m in C.METHODS:
                v = met[m][k]; d = v - met['ours'][k]
                res[split][k][m] = {'value': float(v[0]), 'diff_vs_ours': float(d[0]),
                                    'ci95': [float(x) for x in np.percentile(d[1:], [2.5, 97.5])]}
    # turning-angle quantiles (R1 and R2), test, all arms
    rows = [json.loads(l) for l in open(C.labels_path('test'))]
    q = {}
    for R in ('R1', 'R2'):
        gt_a = np.concatenate([turning(reps(np.asarray(g))[R]) for r in rows for g in r['arms_gt']])
        q[R] = {'GT': np.percentile(gt_a, [50, 90, 99, 99.9]).round(2).tolist()}
        for m in C.METHODS:
            pred = json.load(open(C.pred_path(m, 'test')))
            a = np.concatenate([turning(reps(np.asarray(d))[R]) for r in rows for d in pred[r['uid']] if len(d) >= 2])
            q[R][m] = np.percentile(a, [50, 90, 99, 99.9]).round(2).tolist()
    res['turning_quantiles_test_p50_p90_p99_p999'] = q
    (OUT / 'extras.json').write_text(json.dumps(res, indent=1))
    for split in ('test', 'val'):
        for k, e in res[split].items():
            print(split, k, ' '.join(f"{m}:{e[m]['value']:.4f}({e[m]['diff_vs_ours']:+.4f}[{e[m]['ci95'][0]:+.4f},{e[m]['ci95'][1]:+.4f}])" for m in C.METHODS))
    print(json.dumps(q))


if __name__ == '__main__':
    main()
