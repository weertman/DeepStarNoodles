#!/usr/bin/env python3
"""Shape error on common arms (matched by both ours and the method) stratified by GT curl and length quartile
(val thresholds). Paired group bootstrap (2,000, seed 20261119), test and val."""
import json, sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import compute as C

OUT = Path(__file__).resolve().parent
KEYS = ['heading_err', 'bend_err', 'net_turn_err', 'base_err_free', 'tip_err', 'chamfer', 'R1_rate_err', 'R2_rate_err', 'len_logratio']


def thresholds():
    vrows = [json.loads(l) for l in open(C.labels_path('val'))]
    gs = [np.asarray(g) for r in vrows for g in r['arms_gt']]
    return (np.quantile([C.arclen(g) for g in gs], [.25, .5, .75]), np.quantile([C.gt_curl(g) for g in gs], [.25, .5, .75]))


def run(args):
    m, split, qthr, cthr = args
    rows = [json.loads(l) for l in open(C.labels_path(split))]
    pred = json.load(open(C.pred_path(m, split)))
    out = []
    for r in rows:
        _, _, pg = C.crop_features(r, pred[r['uid']], float(qthr[0]), qthr, cthr)
        out.append({j: [v[k] for k in KEYS] for j, v in pg.items()})
    return m, out


def main():
    qthr, cthr = thresholds()
    res = {}
    for split in ('test', 'val'):
        rows = [json.loads(l) for l in open(C.labels_path(split))]
        strat = []
        for r in rows:
            strat.append([(int(np.searchsorted(cthr, C.gt_curl(np.asarray(g)))), int(np.searchsorted(qthr, C.arclen(np.asarray(g))))) for g in r['arms_gt']])
        with Pool(7) as pool:
            R = dict(pool.map(run, [(m, split, qthr, cthr) for m in C.METHODS]))
        groups = np.array([r['split_group_id'] for r in rows]); ug, gi = np.unique(groups, return_inverse=True)
        rng = np.random.default_rng(C.__dict__.get('SEED', 20261119) if False else 20261119)
        idx = rng.integers(0, len(ug), (2000, len(ug)))
        W = np.vstack([np.ones(len(ug))] + [np.bincount(x, minlength=len(ug)) for x in idx])
        res[split] = {}
        for stratum in ('curlQ4', 'curlQ1', 'lenQ4', 'all'):
            res[split][stratum] = {}
            for m in C.METHODS[1:]:
                So = np.zeros((len(ug), len(KEYS) + 1)); Sm = np.zeros_like(So)
                for c in range(len(rows)):
                    for j in set(R['ours'][c]) & set(R[m][c]):
                        cq, lq = strat[c][j]
                        if (stratum == 'curlQ4' and cq != 3) or (stratum == 'curlQ1' and cq != 0) or (stratum == 'lenQ4' and lq != 3):
                            continue
                        So[gi[c]] += [1] + R['ours'][c][j]; Sm[gi[c]] += [1] + R[m][c][j]
                To, Tm = W @ So, W @ Sm
                e = {'n_common': float(To[0, 0])}
                for k, key in enumerate(KEYS):
                    vo = To[:, k + 1] / np.maximum(To[:, 0], 1); vm = Tm[:, k + 1] / np.maximum(Tm[:, 0], 1)
                    if key in ('R1_rate_err', 'R2_rate_err', 'len_logratio'):
                        vo, vm = np.abs(vo), np.abs(vm)
                    d = vm - vo
                    e[key] = {'ours': float(vo[0]), 'method': float(vm[0]), 'diff': float(d[0]),
                              'ci95': [float(x) for x in np.percentile(d[1:], [2.5, 97.5])]}
                res[split][stratum][m] = e
    (OUT / 'curl_strata.json').write_text(json.dumps(res, indent=1))
    for stratum in ('curlQ4', 'curlQ1', 'lenQ4'):
        for key in ('heading_err', 'bend_err', 'net_turn_err', 'base_err_free', 'R2_rate_err'):
            print(stratum, key, ' | '.join(
                f"{m[:6]} n{res['test'][stratum][m]['n_common']:.0f} ours {res['test'][stratum][m][key]['ours']:.2f} m {res['test'][stratum][m][key]['method']:.2f} "
                f"d {res['test'][stratum][m][key]['diff']:+.2f}[{res['test'][stratum][m][key]['ci95'][0]:+.2f},{res['test'][stratum][m][key]['ci95'][1]:+.2f}] v{res['val'][stratum][m][key]['diff']:+.2f}"
                for m in C.METHODS[1:]))


if __name__ == '__main__':
    main()
