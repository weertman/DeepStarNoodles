"""Diagnostic: per GT arm, Chamfer to its matched prediction (8 px matcher) raw H9 vs a smoothed config, by regime.
Shows whether smoothing helps most arms a little and hurts a few a lot (outliers / mislinks), or shifts all.
python diag_err.py 'CFG_JSON'"""
import json, pickle, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import runlib  # noqa: E402
from runlib import HERE  # noqa: E402
from common import match_arms, chamfer, resample  # noqa: E402


def job(args):
    rows, raw, sm = args
    out = []
    for r, a, b in zip(rows, raw, sm):
        G = [np.asarray(g) for g in r['arms_gt']]
        A = [np.asarray(p) for p in a['arms']]; B = [np.asarray(p) for p in b['arms']]
        ma = {j: d for i, j, d in match_arms(A, G, 8.0)['matches']}; mb = {j: d for i, j, d in match_arms(B, G, 8.0)['matches']}
        for j in range(len(G)):
            out.append((r['regime'], r['t'], ma.get(j, np.nan), mb.get(j, np.nan)))
    return out


def main():
    cfg = json.loads(sys.argv[1])
    idx = pickle.load(open(HERE / 'cache' / 'prep_index_bj1.pkl', 'rb'))
    with Pool(24) as pool:
        ps, _, _ = runlib.run_cfg(cfg, idx, pool, sets=('pseudo',))
        raw, _, _ = runlib.run_cfg(dict(mode='none', recon='delta'), idx, pool, sets=('pseudo',))
        L = runlib.labels()
        res = pool.map(job, [(L[s], [raw[r['uid']] for r in L[s]], [ps[r['uid']] for r in L[s]]) for s in sorted(L)])
    X = [x for r in res for x in r]
    for rg in ('rest', 'move'):
        a = np.array([x[2] for x in X if x[0] == rg]); b = np.array([x[3] for x in X if x[0] == rg])
        both = np.isfinite(a) & np.isfinite(b); d = b[both] - a[both]
        print(rg, 'matched raw', np.isfinite(a).mean().round(4), 'sm', np.isfinite(b).mean().round(4),
              '| <=4 raw', (a <= 4).mean().round(4), 'sm', (b <= 4).mean().round(4),
              '| dChamfer mean %.3f median %.3f p10 %.3f p90 %.3f frac improved %.3f' % (d.mean(), np.median(d), *np.percentile(d, [10, 90]), (d < 0).mean()),
              '| raw ch mean %.3f sm %.3f' % (a[both].mean(), b[both].mean()))
        # crossing the 4-px line
        print('   4px: raw in->sm out', int(((a <= 4) & ~(b <= 4)).sum()), ' raw out->sm in', int((~(a <= 4) & (b <= 4)).sum()))


if __name__ == '__main__':
    main()
