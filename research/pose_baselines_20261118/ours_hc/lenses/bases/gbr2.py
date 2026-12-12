import numpy as np, pickle, sys
from sklearn.ensemble import HistGradientBoostingRegressor as H
end=sys.argv[1]
D = pickle.load(open(f'traces/{end}fix_data.pkl', 'rb'))
Xt, Yt, _ = D['train1000']; Xv, Yv, _ = D['val']
for k, nm in enumerate(['s', 'n']):
    print(nm, 'val |err| zero', np.abs(Yv[:, k]).mean().round(3), 'train-median const', np.abs(Yv[:, k] - np.median(Yt[:, k])).mean().round(3), 'median', np.median(Yt[:,k]).round(2))
    m = H(loss='absolute_error', learning_rate=0.05, max_iter=200, min_samples_leaf=50, l2_regularization=1.0, random_state=0).fit(Xt, np.clip(Yt[:, k], -20, 20))
    p = m.predict(Xv)
    for sh in [1.0, 0.5]: print(f'  shrink{sh}: |err| {np.abs(Yv[:, k] - sh * p).mean():.3f} med {np.median(np.abs(Yv[:, k] - sh * p)):.3f} corr {np.corrcoef(p, Yv[:, k])[0,1]:.3f}')
