"""Verifier-only: paired cluster bootstrap (split_group_id) of pseudo-move F1@8/F1@4 differences vs H9 per stride."""
import json, pickle, sys
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, '.')
import score_lag as S
res = pickle.load(open('pseudo_move_regen.pkl', 'rb'))
with Pool(24) as p:
    sc = p.map(S.score_unit, res, chunksize=2)
grp = [S.LAB[u[2][0]]['split_group_id'] for u in res]
out = {}
rng = np.random.default_rng(0)
for stride in (1, 2, 3):
    ix = [i for i, u in enumerate(res) if u[1] == stride]
    g = np.array([grp[i] for i in ix]); ug = np.unique(g)
    gi = {k: np.where(g == k)[0] for k in ug}
    boots = [np.concatenate([gi[k] for k in rng.choice(ug, len(ug))]) for _ in range(2000)]
    for m in ('G2', 'W3', 'OE', 'spec'):
        for ti, tol in ((0, 8), (1, 4)):
            A = np.array([sc[i][2][m]['acc'][ti] for i in ix]); B = np.array([sc[i][2]['h9']['acc'][ti] for i in ix])
            f = lambda a: 2 * a[0] / (2 * a[0] + a[1] + a[2])
            d0 = f(A.sum(0)) - f(B.sum(0))
            ds = [f(A[b].sum(0)) - f(B[b].sum(0)) for b in boots]
            out[f'{m}|s{stride}|F1@{tol}'] = [round(d0, 4)] + [round(x, 4) for x in np.percentile(ds, [2.5, 97.5])]
for k, v in out.items(): print(k, v)
json.dump(out, open('boot_stride.json', 'w'), indent=1)
