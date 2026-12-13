import numpy as np, pickle, lib, hc, time, json
import basefix as bf
from sklearn.ensemble import HistGradientBoostingRegressor as H
D = pickle.load(open('traces/basefix_data.pkl', 'rb')); Xt, Yt, _ = D['train1000']
ms = H(loss='absolute_error', learning_rate=0.05, max_iter=200, min_samples_leaf=50, l2_regularization=1.0, random_state=0).fit(Xt, np.clip(Yt[:, 0], -20, 20))
mn = H(loss='absolute_error', learning_rate=0.05, max_iter=300, min_samples_leaf=20, l2_regularization=1.0, random_state=0).fit(Xt, np.clip(Yt[:, 1], -20, 20))
pickle.dump({'s': ms, 'n': mn}, open('basefix_models.pkl', 'wb'))
A = lib.load_trace('val', 'base'); cache = hc.load_cache('val')
pred_s, pred_n = {}, {}; t0 = time.time()
for u, arms in A.items():
    X, F = bf.arm_features(cache[u]['raw'][:9].numpy(), arms)
    pred_s[u] = ms.predict(X) if len(X) else []; pred_n[u] = mn.predict(X) if len(X) else []
dt = (time.time() - t0) / len(A) * 1000
print('ms/crop features+predict', round(dt, 2))
for nm, fs, fn in [('gbr_s', 1.0, 0), ('gbr_s0.7', 0.7, 0), ('gbr_s_n', 1.0, 1.0), ('gbr_s_n0.5', 1.0, 0.5)]:
    P = {u: [bf.move_base(a['polyline'], fs * s, fn * n) for a, s, n in zip(A[u], pred_s[u], pred_n[u])] for u in A}
    r = lib.summarize(P); print(nm, json.dumps({k: r[k] for k in ['f1_2', 'f1_4', 'f1_8', 'p_8', 'r_8', 'base_dist', 'len_ratio']}))
