"""Fit the four end-corrector regressors on train1000 only (features from basefix/endfix layout) -> endfix_models.pkl.
Training rows = 8-px matched (pred, GT) pairs of the published tracer on train1000 (traces/{base,tip}fix_data.pkl,
built by fit_basefix.py {base,tip} from traces/train1000_base.pkl)."""
import numpy as np, pickle, sys, json
from sklearn.ensemble import HistGradientBoostingRegressor as H
CFG = dict(loss='squared_error', learning_rate=0.05, max_iter=200, min_samples_leaf=50, l2_regularization=1.0, random_state=0)
CLIP = 20.0
if __name__ == '__main__':
    cfg = {**CFG, **(json.loads(sys.argv[1]) if len(sys.argv) > 1 else {})}
    M = {}
    for e in ['base', 'tip']:
        Xt, Yt, _ = pickle.load(open(f'traces/{e}fix_data.pkl', 'rb'))['train1000']
        for k in [0, 1]:
            M[(e, k)] = H(**cfg).fit(Xt, np.clip(Yt[:, k], -CLIP, CLIP))
    pickle.dump(M, open('endfix_models.pkl', 'wb')); print('saved endfix_models.pkl', cfg)
