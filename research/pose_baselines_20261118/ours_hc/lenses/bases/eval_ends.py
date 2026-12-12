import numpy as np, pickle, lib, hc, time, json, sys
import basefix as bf
from sklearn.ensemble import HistGradientBoostingRegressor as H
def fit(end, k, it=200, ml=50):
    Xt, Yt, _ = pickle.load(open(f'traces/{end}fix_data.pkl', 'rb'))['train1000']
    return H(loss='absolute_error', learning_rate=0.05, max_iter=it, min_samples_leaf=ml, l2_regularization=1.0, random_state=0).fit(Xt, np.clip(Yt[:, k], -20, 20))
M = {(e, k): fit(e, k) for e in ['base', 'tip'] for k in [0, 1]}
pickle.dump(M, open('endfix_models.pkl', 'wb'))
A = lib.load_trace('val', 'raw'); cache = hc.load_cache('val')
pr = {}; t0 = time.time()
for u, arms in A.items():
    raw = cache[u]['raw'][:10].numpy(); out = {}
    for e in ['base', 'tip']:
        X, F = bf.arm_features(raw, arms, e)
        for k in [0, 1]: out[(e, k)] = M[(e, k)].predict(X) if len(X) else np.zeros(0)
    pr[u] = out
print('ms/crop', round((time.time() - t0) / len(A) * 1000, 2))
def apply(a, o, idx, wb=(1, 0), wt=(1, 0)):
    d = bf.move_base(a['polyline'], wb[0] * o[('base', 0)][idx], wb[1] * o[('base', 1)][idx])
    d = bf.move_base(d[::-1], wt[0] * o[('tip', 0)][idx], wt[1] * o[('tip', 1)][idx])[::-1]
    return d
for nm, wb, wt in [('base_s', (1, 0), (0, 0)), ('tip_s', (0, 0), (1, 0)), ('tip_sn', (0, 0), (1, 1)), ('both_s', (1, 0), (1, 0)), ('both_sn', (1, 1), (1, 1)), ('both_s.7', (.7, 0), (.7, 0))]:
    P = {u: [apply(a, pr[u], i, wb, wt) for i, a in enumerate(A[u])] for u in A}
    r = lib.summarize(P); r['exp'] = 'gbr_' + nm; lib.log_result(r)
    print(nm, json.dumps({k: r[k] for k in ['p_8', 'r_8', 'f1_2', 'f1_4', 'p_4', 'r_4', 'f1_8', 'base_dist', 'len_ratio']}))
