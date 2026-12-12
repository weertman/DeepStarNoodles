import numpy as np, pickle
from sklearn.ensemble import HistGradientBoostingRegressor as H
D = pickle.load(open('traces/basefix_data.pkl', 'rb'))
Xt, Yt, _ = D['train1000']; Xv, Yv, _ = D['val']
for k, nm in enumerate(['s', 'n']):
    base = np.abs(Yv[:, k]).mean(); const = np.abs(Yv[:, k] - np.median(Yt[:, k])).mean()
    print(nm, 'val |err| zero', base.round(3), 'train-median const', const.round(3))
    for loss in ['absolute_error', 'squared_error']:
        for lr, it, ml in [(0.05, 300, 20), (0.05, 200, 50)]:
            m = H(loss=loss, learning_rate=lr, max_iter=it, min_samples_leaf=ml, l2_regularization=1.0, random_state=0).fit(Xt, np.clip(Yt[:, k], -20, 20))
            p = m.predict(Xv)
            for sh in [1.0, 0.5]:
                print(f'  {loss} lr{lr} it{it} ml{ml} shrink{sh}: |err| {np.abs(Yv[:, k] - sh * p).mean():.3f} med {np.median(np.abs(Yv[:, k] - sh * p)):.3f}  corr {np.corrcoef(p, Yv[:, k])[0,1]:.3f}')
