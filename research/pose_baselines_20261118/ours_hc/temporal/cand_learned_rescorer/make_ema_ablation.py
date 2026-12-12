"""Hand-set (non-learned) ablation models: p = causal EMA of the H9 score along LINK (features.ema_b), theta 0.31 (H9's
own tau), optional hysteresis. Shows how much of the rescorer's effect needs learning."""
import pickle, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import features as FE
cols_all = pickle.load(open(HERE / 'feats' / 'pseudo.pkl', 'rb'))['cols']
for th, hd in [(0.31, None), (0.31, 0.1), (0.31, 0.2)]:
    M = dict(kind='single', fset='ema_only', cols=['ema_b'], cols_all=cols_all, model=FE.ColumnModel(0), theta=th, hyst_delta=hd)
    tag = f'EMA_th{th:g}' + (f'_hyst{hd:g}' if hd else '')
    pickle.dump(M, open(HERE / 'models' / f'{tag}.pkl', 'wb')); print(tag)
